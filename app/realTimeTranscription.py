# realTimeTranscription.py
# Near-real-time microphone transcription using faster-whisper + CTranslate2.
#
# Requirements (inside your venv):
#   pip install faster-whisper sounddevice numpy
#
# Optional (but recommended for GPU via wheels):
#   pip install nvidia-cuda-runtime-cu12 nvidia-cublas-cu12 nvidia-cudnn-cu12
#
# Optional (stronger noise suppression on Windows/Python 3.12):
#   pip install pyrnnoise
#
# Run:
#   $ python realTimeTranscription.py
# Press Ctrl+C to stop.

import os
import sys
import time
import queue
import signal
import threading
from collections import deque
import numpy as np
import re
import ctypes
import pathlib, site
from difflib import SequenceMatcher

# Low-latency mic capture
try:
    import sounddevice as sd
except Exception as e:
    print("Missing dependency 'sounddevice'. Install it with: pip install sounddevice")
    raise

# ---------- Windows CUDA/cuDNN wheel DLL setup (process-local, shell-agnostic) ----------
def _register_and_preload_cuda_bins_windows():
    if os.name != "nt":
        return
    needed = ("cublas64_12.dll", "cudart64_12.dll", "cudnn_ops64_9.dll")
    dlls = {}   # name -> path
    bins = []   # distinct bin folders

    def _find(name: str):
        for sp in site.getsitepackages() + [site.getusersitepackages()]:
            p = pathlib.Path(sp)
            if not p.exists():
                continue
            for dll in p.rglob(name):
                return pathlib.Path(dll)
        return None

    for n in needed:
        path = _find(n)
        if path:
            dlls[n] = str(path)
            b = str(path.parent)
            if b not in bins:
                bins.append(b)

    # Register + PATH-prepend
    for d in bins:
        os.add_dll_directory(d)
    if bins:
        os.environ["PATH"] = ";".join(bins) + ";" + os.environ.get("PATH", "")
        print("[dll] registered:", " | ".join(bins))

    # Preload the exact DLLs to avoid lazy-load surprises
    for name, fullpath in dlls.items():
        try:
            ctypes.WinDLL(fullpath)
        except OSError as e:
            print(f"[dll] preload failed for {name}: {e}")

_register_and_preload_cuda_bins_windows()

# ---------- NEW (Windows only): Log which CUDA/cuBLAS/cuDNN DLLs are actually loaded ----------
def _log_cuda_dll_versions_windows():
    """
    Loads common CUDA-related DLLs and prints their resolved paths + file versions.
    Uses Win32 version APIs: GetFileVersionInfoSizeW, GetFileVersionInfoW, VerQueryValueW.
    """
    if os.name != "nt":
        return

    from ctypes import wintypes

    # Win32 API bindings
    GetModuleFileNameW = ctypes.windll.kernel32.GetModuleFileNameW
    GetModuleFileNameW.argtypes = [wintypes.HMODULE, wintypes.LPWSTR, wintypes.DWORD]
    GetModuleFileNameW.restype  = wintypes.DWORD

    GetFileVersionInfoSizeW = ctypes.windll.version.GetFileVersionInfoSizeW
    GetFileVersionInfoSizeW.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(wintypes.DWORD)]
    GetFileVersionInfoSizeW.restype  = wintypes.DWORD

    GetFileVersionInfoW = ctypes.windll.version.GetFileVersionInfoW
    GetFileVersionInfoW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID]
    GetFileVersionInfoW.restype  = wintypes.BOOL

    VerQueryValueW = ctypes.windll.version.VerQueryValueW
    VerQueryValueW.argtypes = [wintypes.LPCVOID, wintypes.LPCWSTR,
                               ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(wintypes.UINT)]
    VerQueryValueW.restype  = wintypes.BOOL

    def _get_module_path_from_handle(hmod) -> str | None:
        buf = ctypes.create_unicode_buffer(32768)
        n = GetModuleFileNameW(hmod, buf, len(buf))
        return buf.value if n > 0 else None

    def _get_file_version(path: str) -> str | None:
        dummy = wintypes.DWORD(0)
        size = GetFileVersionInfoSizeW(path, ctypes.byref(dummy))
        if size == 0:
            return None
        data = (ctypes.c_char * size)()
        ok = GetFileVersionInfoW(path, 0, size, data)
        if not ok:
            return None

        # VS_FIXEDFILEINFO lives under root "\\"
        lptr = ctypes.c_void_p()
        lsize = wintypes.UINT(0)
        if not VerQueryValueW(data, "\\", ctypes.byref(lptr), ctypes.byref(lsize)):
            return None

        class VS_FIXEDFILEINFO(ctypes.Structure):
            _fields_ = [
                ("dwSignature", wintypes.DWORD),
                ("dwStrucVersion", wintypes.DWORD),
                ("dwFileVersionMS", wintypes.DWORD),
                ("dwFileVersionLS", wintypes.DWORD),
                ("dwProductVersionMS", wintypes.DWORD),
                ("dwProductVersionLS", wintypes.DWORD),
                ("dwFileFlagsMask", wintypes.DWORD),
                ("dwFileFlags", wintypes.DWORD),
                ("dwFileOS", wintypes.DWORD),
                ("dwFileType", wintypes.DWORD),
                ("dwFileSubtype", wintypes.DWORD),
                ("dwFileDateMS", wintypes.DWORD),
                ("dwFileDateLS", wintypes.DWORD),
            ]

        ffi = VS_FIXEDFILEINFO.from_address(lptr.value)
        def _hi(d): return d >> 16
        def _lo(d): return d & 0xFFFF
        ver = f"{_hi(ffi.dwFileVersionMS)}.{_lo(ffi.dwFileVersionMS)}." \
              f"{_hi(ffi.dwFileVersionLS)}.{_lo(ffi.dwFileVersionLS)}"
        return ver

    targets = [
        "cudart64_12.dll",   # CUDA 12 runtime
        "cublas64_12.dll",   # cuBLAS 12
        "cudnn_ops64_9.dll", # cuDNN 9 (ops component)
    ]

    print("[dllver] probing CUDA-related DLLs...")
    for name in targets:
        try:
            lib = ctypes.WinDLL(name)
            path = _get_module_path_from_handle(lib._handle) or name
            ver = _get_file_version(path) or "unknown"
            print(f"[dllver] {name}  version={ver}  path={path}")
        except OSError as e:
            print(f"[dllver] {name}  not loaded ({e})")
# ---------------------------------------------------------------------------------------

# Make CTranslate2 talk about device selection (cuda / cpu)
os.environ.setdefault("CT2_VERBOSE", "1")

from faster_whisper import WhisperModel

# --------- Config (tweak if you like) ----------
# Accuracy-first default; override with FW_MODEL if you want
# MODEL_SIZE = os.environ.get("FW_MODEL", "large-v3-turbo")  # good speed/accuracy balance
MODEL_SIZE = os.environ.get("FW_MODEL", "large-v3")  # was: "large-v3-turbo"
SAMPLE_RATE = 16000  # Whisper expects 16 kHz
CHANNELS = 1
FRAME_MS = 20        # target frame length for RNNoise pipeline (20 ms @ 16 kHz = 320 samples)
STEP_SEC = 0.6       # how often we run a transcription (slightly slower for stability)
WINDOW_SEC = 6.0     # rolling window length analyzed each step (longer helps context)
VAD_FILTER = True    # use built-in Silero VAD to drop silence
BEAM_SIZE = 3        # light beam search for stability; try 5 for maximum accuracy
TEMPERATURE = 0.0    # deterministic & fast
LANG = os.environ.get("FW_LANG", "en")  # lock language; set to None for auto
VAD_PARAMS = dict(
    threshold=0.6,               # default ~0.5; higher => more strict, fewer false positives
    min_silence_duration_ms=500, # gentler than default 2000 ms
    min_speech_duration_ms=250,  # ignore super-short blips
    speech_pad_ms=100,           # keep a bit of context around speech
)
MIN_EMIT_CHARS = 4   # avoid printing tiny stutters like "uh", "mm"

# NEW: Noise suppression selection
#   "spectral" -> built-in spectral gate (no extra deps)
#   "rnnoise"  -> requires pyrnnoise (optional, stronger)
#   "off"      -> disable suppression
NOISE_SUPPRESSOR = os.environ.get("FW_NS", "rnnoise")
# -----------------------------------------------

# --------- Noise suppression helpers (minimal, self-contained) ---------
# State for spectral gate (learns a noise floor over early frames)
_spectral_state = {
    "noise_mag": None,   # running average magnitude spectrum
    "init_frames": 50,   # learn noise for first ~1s (50 * 20ms)
    "count": 0,
    "alpha": 0.95,       # EMA for noise update (slowly adapting)
    "over_sub": 1.0,     # subtraction factor (1.0 = classic spectral subtraction)
    "floor": 0.1,        # floor gain to avoid musical noise (0.05-0.2 typical)
}

def _spectral_gate_20ms(frame_16k: np.ndarray) -> np.ndarray:
    """Very light spectral subtraction on a 20ms, 16kHz frame (320 samples)."""
    x = frame_16k
    if x.size == 0:
        return x
    # Hann window
    win = np.hanning(x.size)
    X = np.fft.rfft(x * win)
    mag = np.abs(X)
    phase = np.angle(X)

    st = _spectral_state
    if st["noise_mag"] is None:
        st["noise_mag"] = mag.copy()
    if st["count"] < st["init_frames"]:
        # Bootstrap noise profile from early frames (assume initial low-speech period)
        st["noise_mag"] = st["alpha"] * st["noise_mag"] + (1.0 - st["alpha"]) * mag
        st["count"] += 1

    # Subtract noise magnitude with flooring
    cleaned_mag = np.maximum(mag - st["over_sub"] * st["noise_mag"], st["floor"] * st["noise_mag"])
    # keep identical semantics as before (no functional change intended here)
    y = np.fft.irfft(cleaned_mag * np.exp(1j * phase))
    # Undo window approximately
    y = y / (win.mean() + 1e-8)
    # Keep length and prevent clipping
    y = np.clip(y[:x.size], -1.0, 1.0).astype(np.float32, copy=False)
    return y

# ---------- RNNoise integration (robust across wrappers) ----------
_rn = None
_rn_backend = None

def _init_rnnoise_if_requested():
    global _rn, _rn_backend
    if NOISE_SUPPRESSOR != "rnnoise":
        return

    # Try import order: pyrnnoise (top-level), pyrnnoise.rnnoise, rnnoise
    RN = None
    try:
        from pyrnnoise import RNNoise as _RN  # type: ignore
        RN = _RN
        _rn_backend = "pyrnnoise"
    except Exception:
        try:
            from pyrnnoise.rnnoise import RNNoise as _RN  # type: ignore
            RN = _RN
            _rn_backend = "pyrnnoise.rnnoise"
        except Exception:
            try:
                from rnnoise import RNNoise as _RN  # type: ignore
                RN = _RN
                _rn_backend = "rnnoise"
            except Exception:
                RN = None
                _rn_backend = None

    if RN is None:
        print("[ns] RNNoise requested but not available. Falling back to spectral gate.")
        return

    # Try constructor with/without sample_rate kw
    inst = None
    try:
        inst = RN(sample_rate=48000)  # preferred for pyrnnoise
    except TypeError:
        try:
            inst = RN()               # some wrappers ignore sample_rate
        except Exception as e:
            print(f"[ns] RNNoise ctor failed: {e}. Falling back to spectral gate.")
            inst = None

    if inst is not None:
        _rn = inst
        print(f"[ns] RNNoise backend: {_rn_backend}")
    else:
        _rn_backend = None
        print("[ns] RNNoise requested but initialization failed. Using spectral gate.")

_init_rnnoise_if_requested()

def _upsample3_float_to_int16(x16: np.ndarray) -> np.ndarray:
    """16k float32 -> 48k int16 (linear upsample * 3, then scale to PCM16)."""
    if x16.size == 0:
        return np.zeros(0, dtype=np.int16)
    n = x16.size
    i = np.arange(n * 3, dtype=np.float32) / 3.0
    i0 = np.floor(i).astype(np.int32)
    i1 = np.clip(i0 + 1, 0, n - 1)
    frac = i - i0
    x48 = ((1.0 - frac) * x16[i0] + frac * x16[i1]).astype(np.float32, copy=False)
    x48 = np.clip(x48, -1.0, 1.0)
    return (x48 * 32767.0).astype(np.int16, copy=False)

def _downsample3_int16_to_float(x48_i16: np.ndarray) -> np.ndarray:
    """48k int16 -> 16k float32 (decimate by 3, then scale to [-1,1])."""
    if x48_i16.size == 0:
        return np.zeros(0, dtype=np.float32)
    y16 = x48_i16[::3].astype(np.float32, copy=False) / 32767.0
    return np.clip(y16, -1.0, 1.0).astype(np.float32, copy=False)

# RNNoise call policy: use denoise_chunk to handle frames safely (480 samples @ 48 kHz).
_RNNOISE_MAX_ERRORS = 5
_rnnoise_error_count = 0

def _rnnoise_20ms(frame_16k: np.ndarray) -> np.ndarray:
    """Process a 20ms @16k frame using RNNoise via pyrnnoise.denoise_chunk."""
    global _rnnoise_error_count, NOISE_SUPPRESSOR
    if _rn is None:
        return frame_16k
    try:
        # 20 ms @16k -> 960 samples @48k INT16
        x48_i16 = _upsample3_float_to_int16(frame_16k)
        # denoise_chunk expects shape [channels, samples], int16
        chunk = np.ascontiguousarray(x48_i16[np.newaxis, :], dtype=np.int16)
        outs = list(_rn.denoise_chunk(chunk))  # yields (speech_prob, denoised_frame) per 480-sample step
        if not outs:
            raise RuntimeError("RNNoise returned no frames")
        # stitch two 480-sample outputs — normalize each to 1-D to avoid dim mismatches
        frames_1d = [np.asarray(o[1], dtype=np.int16).reshape(-1) for o in outs]
        y48_cat = np.concatenate(frames_1d, axis=0)
        y16 = _downsample3_int16_to_float(y48_cat)
        _rnnoise_error_count = 0
        return y16
    except Exception as e:
        _rnnoise_error_count += 1
        print(f"[ns] error: RNNoise call failed for all payload formats: {e}", file=sys.stderr)
        if _rnnoise_error_count >= _RNNOISE_MAX_ERRORS:
            print("[ns] RNNoise disabled after repeated errors; falling back to spectral.", file=sys.stderr)
            NOISE_SUPPRESSOR = "spectral"
        return frame_16k  # fail-open: pass raw

def denoise_block(frame_16k: np.ndarray) -> np.ndarray:
    """Select noise suppression method based on config."""
    if NOISE_SUPPRESSOR == "off":
        return frame_16k
    if NOISE_SUPPRESSOR == "rnnoise" and _rn is not None:
        return _rnnoise_20ms(frame_16k)
    # default: spectral gate
    return _spectral_gate_20ms(frame_16k)
# ----------------------------------------------------------------------

def _build_model():
    """Prefer CUDA FP16; fall back to CUDA int8_float16; then CPU INT8."""
    try:
        m = WhisperModel(MODEL_SIZE, device="cuda", compute_type="float16")
        print(f"[dev] using: CUDA FP16 ({MODEL_SIZE})")
        return m, "cuda-fp16"
    except Exception as e:
        print("[warn] CUDA FP16 failed; retrying with CUDA int8_float16.\n       ", e)
        try:
            m = WhisperModel(MODEL_SIZE, device="cuda", compute_type="int8_float16")
            print(f"[dev] using: CUDA int8_float16 ({MODEL_SIZE})")
            return m, "cuda-int8fp16"
        except Exception as e2:
            print("[warn] CUDA not available; falling back to CPU INT8.\n       ", e2)
            m = WhisperModel(MODEL_SIZE, device="cpu", compute_type="int8")
            print(f"[dev] using: CPU INT8 ({MODEL_SIZE})")
            return m, "cpu-int8"

def _as_float32(mono):
    # Ensure float32 in [-1, 1]
    if mono.dtype != np.float32:
        mono = mono.astype(np.float32, copy=False)
    return mono

def _normalize_space(s: str) -> str:
    # collapse weird spacing; keep punctuation
    s = re.sub(r"\s+", " ", s).strip()
    return s

def _longest_common_prefix_len(a: str, b: str) -> int:
    i, n = 0, min(len(a), len(b))
    while i < n and a[i] == b[i]:
        i += 1
    return i

def _similar_ratio(a: str, b: str) -> float:
    """Similarity ratio in [0,1]; higher means more similar."""
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()

# ------------ Device picker (interactive, de-duplicated) ------------
def _hostapi_name_map():
    """Map hostapi index -> name (e.g., WASAPI/MME/DirectSound/ASIO)."""
    try:
        has = sd.query_hostapis()  # docs: sounddevice.query_hostapis()
        return {i: ha.get("name", f"hostapi_{i}") for i, ha in enumerate(has)}
    except Exception:
        return {}

def _is_wrapper_alias(name: str) -> bool:
    """Hide 'mapper/primary' pseudo-devices that just alias defaults."""
    s = name.lower()
    return ("sound mapper" in s) or ("primary sound capture driver" in s)

def pick_input_device() -> int | None:
    """
    List input-capable devices, prefer WASAPI entries on Windows,
    collapse duplicates by (normalized name), and ask user to pick.
    Returns an index or None for default.
    """
    devices = sd.query_devices()  # docs: sounddevice.query_devices()
    hostnames = _hostapi_name_map()

    # Build candidates grouped by normalized name
    groups = {}
    for idx, d in enumerate(devices):
        max_in = d.get("max_input_channels", 0) or 0
        if max_in <= 0:
            continue
        name = d.get("name", f"Device {idx}")
        if _is_wrapper_alias(name):
            continue  # hide mapper/primary wrappers
        key = re.sub(r"\s+", " ", name.strip().lower())
        item = {
            "idx": idx,
            "name": name,
            "hostapi": d.get("hostapi", None),
            "hostname": hostnames.get(d.get("hostapi", -1), "unknown"),
            "sr": int(d.get("default_samplerate", 0) or 0),
            "ch": int(max_in),
        }
        groups.setdefault(key, []).append(item)

    # Pick one representative per name:
    # prefer WASAPI > others, then higher default SR, then more channels.
    def _rank(it):
        ha = (it["hostname"] or "").lower()
        wasapi_bias = 2 if "wasapi" in ha else (1 if "asio" in ha else 0)
        return (wasapi_bias, it["sr"], it["ch"])

    reps = []
    for g in groups.values():
        g.sort(key=_rank, reverse=True)
        reps.append(g[0])

    # Sort for display by host API then name
    reps.sort(key=lambda x: (x["hostname"], x["name"]))

    # Determine current default input index (for marker)
    default_idx = None
    try:
        d = sd.default.device
        if isinstance(d, (list, tuple)) and len(d) >= 1:
            default_idx = d[0]
        elif isinstance(d, int):
            default_idx = d
    except Exception:
        default_idx = None

    print("\nAvailable input devices:")
    for it in reps:
        marker = " (default)" if it["idx"] == default_idx else ""
        print(f"  [{it['idx']}] {it['name']}  ch={it['ch']}  sr={it['sr']}  {it['hostname']}{marker}")

    choice = input("\nEnter input device index (or press Enter for default): ").strip()
    if choice == "":
        return None
    try:
        idx = int(choice)
        if any(it["idx"] == idx for it in reps):
            return idx
        print("Invalid index from condensed list; using default device.")
        return None
    except ValueError:
        print("Invalid input; using default device.")
        return None
# -------------------------------------------------------------------

# ---------- NEW: lightweight linear resampler to 16 kHz ----------
def _resample_linear(block: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """
    Stateless linear interpolation resampler. Good enough for speech to Whisper.
    Assumes mono float32 in [-1, 1].
    """
    if block.size == 0 or src_sr == dst_sr:
        return block.astype(np.float32, copy=False)
    # target length
    L_in = block.size
    L_out = int(round(L_in * (dst_sr / float(src_sr))))
    if L_out <= 1:
        return np.zeros(0, dtype=np.float32)
    # sample positions in input space
    pos = np.linspace(0, L_in - 1, L_out, dtype=np.float32)
    i0 = np.floor(pos).astype(np.int32)
    i1 = np.clip(i0 + 1, 0, L_in - 1)
    frac = pos - i0.astype(np.float32)
    out = (1.0 - frac) * block[i0] + frac * block[i1]
    return np.clip(out, -1.0, 1.0).astype(np.float32, copy=False)
# -------------------------------------------------------------------

def main():
    # Log which CUDA/cuBLAS/cuDNN DLLs we actually load (Windows only)
    _log_cuda_dll_versions_windows()

    model, backend = _build_model()

    # Audio capture pipeline (processing domain is 16k)
    frame_samples = int(SAMPLE_RATE * (FRAME_MS / 1000.0))  # 320 @ 16k, 20ms
    step_samples  = int(SAMPLE_RATE * STEP_SEC)
    win_samples   = int(SAMPLE_RATE * WINDOW_SEC)

    ring = deque(maxlen=win_samples)  # sample-wise ring buffer

    # Bounded queue to avoid back-pressure; drop-oldest policy when full
    q_frames: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=50)
    stop_flag = threading.Event()

    # choose device interactively (de-duplicated view)
    dev_index = pick_input_device()

    # Determine a workable capture sample rate:
    # Try 16 kHz; if unsupported, fall back to the device's default samplerate and resample to 16k.
    capture_sr = SAMPLE_RATE  # try desired
    try:
        sd.check_input_settings(device=dev_index, samplerate=capture_sr,
                                channels=CHANNELS, dtype="float32")
        using_resampler = False
    except Exception as e16:
        # fallback: device default samplerate (PortAudio defaultSampleRate)
        try:
            dev_info = sd.query_devices(dev_index or sd.default.device[0])
        except Exception:
            dev_info = sd.query_devices(None)  # default device info
        fallback_sr = int(dev_info.get("default_samplerate", 0) or 0) or 48000
        try:
            sd.check_input_settings(device=dev_index, samplerate=fallback_sr,
                                    channels=CHANNELS, dtype="float32")
            capture_sr = fallback_sr
            using_resampler = True
            print(f"[audio] 16 kHz not supported; capturing at {capture_sr} Hz and resampling to 16 kHz.")
        except Exception as efb:
            print(f"[audio] Device doesn't support {SAMPLE_RATE} Hz / {CHANNELS} ch float32 and fallback {fallback_sr} Hz also failed: {efb}")
            print("       Try another device from the list.")
            return

    def audio_cb(indata, frames, time_info, status):
        if status:
            # Non-fatal capture warnings (e.g., input overflow)
            print(f"[audio] {status}", file=sys.stderr)
        # Mixdown to mono if needed; keep callback lean
        if indata.ndim == 2 and indata.shape[1] > 1:
            mono = np.mean(indata, axis=1)
        else:
            mono = indata[:, 0] if indata.ndim == 2 else indata
        mono = _as_float32(mono)
        # Enqueue raw audio, non-blocking
        try:
            q_frames.put_nowait(mono.copy())
        except queue.Full:
            try:
                _ = q_frames.get_nowait()
            except queue.Empty:
                pass
            try:
                q_frames.put_nowait(mono.copy())
            except queue.Full:
                pass

    # frame to exact 320-sample slices for RNNoise
    frame_accum = np.zeros(0, dtype=np.float32)

    def reader_thread():
        nonlocal frame_accum
        last_put = time.monotonic()
        while not stop_flag.is_set():
            try:
                block = q_frames.get(timeout=0.1)
                last_put = time.monotonic()
            except queue.Empty:
                # watchdog: if nothing came in for 3s, warn user (likely wrong device)
                if time.monotonic() - last_put > 3.0:
                    print("[audio] No samples received. If this persists, pick another input device.")
                    last_put = time.monotonic()  # avoid spamming
                continue

            # If capture_sr != 16k, resample here to processing domain (16k)
            if capture_sr != SAMPLE_RATE:
                block = _resample_linear(block, capture_sr, SAMPLE_RATE)

            # accumulate and emit exact 20ms slices
            if frame_accum.size == 0:
                frame_accum = block
            else:
                frame_accum = np.concatenate((frame_accum, block), axis=0)

            while frame_accum.size >= frame_samples:
                slice_16k = frame_accum[:frame_samples]
                frame_accum = frame_accum[frame_samples:]
                try:
                    # denoise (kept quiet by default)
                    slice_16k = denoise_block(slice_16k)
                except Exception as e:
                    print(f"[ns] error: {e}", file=sys.stderr)
                ring.extend(slice_16k)

    def transcribe_thread():
        # We now do "endpoint then ASR" behavior:
        # - While speech is ongoing: do not emit partial text.
        # - When we observe >=500ms of silence after speech: run ASR once on the window,
        #   print the result, clear ring + reset context.
        next_time = time.monotonic()

        # --- endpointing parameters ---
        ENERGY_WIN_SEC = 0.25          # window for RMS energy check
        ENDPOINT_SILENCE_SEC = 0.2     # <<< requested: treat >=500 ms as end-of-utterance
        SILENCE_RMS_THRESH = 4e-4      # normalized [-1,1]; tweak to your mic floor
        # ------------------------------

        was_speech = False
        silence_start = None

        while not stop_flag.is_set():
            now = time.monotonic()
            if now < next_time:
                time.sleep(0.01)
                continue
            next_time = now + STEP_SEC

            # Snapshot current window
            buf = np.array(ring, dtype=np.float32)
            if buf.size < int(SAMPLE_RATE * ENERGY_WIN_SEC):
                continue  # not enough for a reliable energy estimate

            # Energy-based speech/silence decision over the last ENERGY_WIN_SEC
            recent_len = int(SAMPLE_RATE * ENERGY_WIN_SEC)
            recent = buf[-recent_len:]
            rms = float(np.sqrt(np.mean(recent * recent) + 1e-12))
            is_silent = rms < SILENCE_RMS_THRESH

            if not is_silent:
                # Speech observed
                was_speech = True
                silence_start = None
                continue  # keep accumulating; don't transcribe mid-utterance

            # Silent at this step
            if was_speech and silence_start is None:
                silence_start = now

            # If we've been silent long enough after speech, finalize the utterance
            if was_speech and silence_start is not None and (now - silence_start) >= ENDPOINT_SILENCE_SEC:
                # Finalize: run one ASR pass on the whole window for best context
                try:
                    segments, _info = model.transcribe(
                        buf,
                        language=LANG,
                        vad_filter=VAD_FILTER,
                        vad_parameters=VAD_PARAMS,
                        beam_size=BEAM_SIZE,
                        temperature=TEMPERATURE,
                        condition_on_previous_text=False,  # ensure clean start
                        no_speech_threshold=0.6,
                        word_timestamps=False,
                    )
                    text = _normalize_space("".join(seg.text for seg in segments))
                    if len(text) >= MIN_EMIT_CHARS:
                        print(text, flush=True)
                except KeyboardInterrupt:
                    break
                except Exception as e:
                    print(f"[asr] error: {e}", file=sys.stderr)

                # Reset state + audio so next utterance starts clean (prevents repeats)
                ring.clear()
                was_speech = False
                silence_start = None
                # loop continues

    # Open audio stream
    sd.default.samplerate = capture_sr
    sd.default.channels = CHANNELS

    # Give input ~60ms buffer to prevent overflows, host-optimized blocksize.
    stream = sd.InputStream(
        device=dev_index,
        callback=audio_cb,
        dtype="float32",
        samplerate=capture_sr,      # **important**: open at supported rate
        blocksize=0,                # host chooses optimal
        latency=(0.06, None),       # ~60 ms input buffer; output None (input-only stream)
    )

    # Threads
    t_reader = threading.Thread(target=reader_thread, daemon=True)
    t_asr    = threading.Thread(target=transcribe_thread, daemon=True)

    def handle_sigint(sig, frame):
        stop_flag.set()
    signal.signal(signal.SIGINT, handle_sigint)

    print(f"[mic] {capture_sr} Hz capture → 16 kHz process, {CHANNELS} ch — window={WINDOW_SEC:.1f}s, step={STEP_SEC:.1f}s, beam={BEAM_SIZE}, lang={LANG}, ns={NOISE_SUPPRESSOR}")
    with stream:
        print("Mic is listening...")
        t_reader.start()
        t_asr.start()
        try:
            while not stop_flag.is_set():
                time.sleep(0.2)
        finally:
            stop_flag.set()
            t_reader.join(timeout=1.0)
            t_asr.join(timeout=1.0)

if __name__ == "__main__":
    main()
