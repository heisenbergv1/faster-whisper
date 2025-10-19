# test.py

import os, site, pathlib, ctypes

# Make CTranslate2 print which device it selects (cuda vs cpu)
os.environ.setdefault("CT2_VERBOSE", "1")

def _register_and_preload_cuda_bins_windows():
    """
    Windows (Python 3.8+): Ensure CUDA/cuBLAS/cuDNN wheel DLL dirs are discoverable
    and pre-load the critical DLLs before any GPU libs import.
    """
    if os.name != "nt":
        return

    # Look for actual DLL filenames inside this interpreter's site-packages
    needed = ("cublas64_12.dll", "cudart64_12.dll", "cudnn_ops64_9.dll")
    dlls = {}   # name -> full path
    bins = []   # parent bin directories

    def _find(name: str):
        for sp in site.getsitepackages() + [site.getusersitepackages()]:
            p = pathlib.Path(sp)
            if not p.exists():
                continue
            for dll in p.rglob(name):
                return pathlib.Path(dll)
        return None

    for dll_name in needed:
        path = _find(dll_name)
        if path:
            dlls[dll_name] = str(path)
            bin_dir = str(path.parent)
            if bin_dir not in bins:
                bins.append(bin_dir)

    # 1) Add each bin directory to the process DLL search path
    for d in bins:
        os.add_dll_directory(d)  # Windows 3.8+ API
    if bins:
        print("[dll] registered:", " | ".join(bins))

    # 2) Prepend bins to PATH for this process (helps in odd shells)
    if bins:
        os.environ["PATH"] = ";".join(bins) + ";" + os.environ.get("PATH", "")

    # 3) Explicitly preload each critical DLL so downstream imports never fail
    for name, fullpath in dlls.items():
        try:
            ctypes.WinDLL(fullpath)
            # print(f"[dll] preloaded {name} from {fullpath}")  # uncomment for extra verbosity
        except OSError as e:
            print(f"[dll] preload failed for {name}: {e}")

_register_and_preload_cuda_bins_windows()

# --- Optional, safe device probe (won't break anything if API differs) ---
try:
    import ctranslate2 as ct2
    try:
        cuda_count = getattr(ct2, "get_cuda_device_count", lambda: "unknown")()
    except Exception:
        cuda_count = "unknown"
    ver = getattr(ct2, "__version__", "unknown")
    print(f"[ct2] version={ver}  cuda_devices={cuda_count}")
except Exception:
    pass
# -------------------------------------------------------------------------

from faster_whisper import WhisperModel

# ----------------------------------------------------

# Prefer fast/accurate local model
# model_size = "large-v3"
model_size = "large-v3-turbo"

def build_model_prefer_cuda():
    """
    Try CUDA FP16 first (best perf/quality on RTX).
    If CUDA libs (cuBLAS/cuDNN) are missing/unloadable, fall back to CPU INT8.
    """
    try:
        # Fast path: GPU with FP16
        m = WhisperModel(model_size, device="cuda", compute_type="float16")
        print("[dev] using: CUDA FP16")
        return m, "cuda-fp16"
    except Exception as e:
        # Common cause: missing or undiscoverable CUDA 12 / cuDNN 9 runtime
        warn = (
            "[warn] CUDA initialization failed, falling back to CPU INT8.\n"
            "       Ensure NVIDIA driver supports CUDA 12.x and the venv CUDA/cuDNN wheels are present.\n"
            "       Error: " + str(e)
        )
        print(warn)
        m = WhisperModel(model_size, device="cpu", compute_type="int8")
        print("[dev] using: CPU INT8")
        return m, "cpu-int8"

# Build the model with graceful fallback
model, backend = build_model_prefer_cuda()

# Keep your behavior; beam=1 on CPU for speed
beam = 5 if backend == "cuda-fp16" else 1

segments, info = model.transcribe(
    "./tests/data/hotwords.mp3",
    beam_size=beam
)

print("Detected language '%s' with probability %f" % (info.language, info.language_probability))

for segment in segments:
    print("[%.2fs -> %.2fs] %s" % (segment.start, segment.end, segment.text))
