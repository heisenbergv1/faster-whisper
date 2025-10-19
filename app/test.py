import sounddevice as sd
import numpy as np
import queue
import threading
from faster_whisper import WhisperModel

# Settings
samplerate = 16000
block_duration = 0.5  # seconds
chunk_duration = 2.0  # seconds
channels = 1

frames_per_block = int(samplerate * block_duration)
frames_per_chunk = int(samplerate * chunk_duration)

audio_queue = queue.Queue()
audio_buffer = []

# Model setup
# NOTE: device should be "cuda" (not "cude"); compute_type can be "float32" or "float16" on supported GPUs
model = WhisperModel("large-v3", device="cuda", compute_type="float32")


def audio_callback(indata, frames, time_info, status):
    if status:
        print(status)
    # indata shape: (frames, channels); enqueue a copy
    audio_queue.put(indata.copy())


def recorder():
    # Open the mic stream at 16 kHz, mono, float32
    with sd.InputStream(
        samplerate=samplerate,
        channels=channels,
        dtype="float32",
        callback=audio_callback,
        blocksize=frames_per_block,
    ):
        print("Listening... Press Ctrl+C to stop.")
        while True:
            sd.sleep(100)


def transcriber():
    global audio_buffer
    while True:
        block = audio_queue.get()  # (frames, channels)
        audio_buffer.append(block)

        # Total frames currently buffered (sum of first-dim lengths)
        total_frames = sum(b.shape[0] for b in audio_buffer)

        if total_frames >= frames_per_chunk:
            # Concatenate along time axis, trim to exact chunk size
            audio_data = np.concatenate(audio_buffer, axis=0)[:frames_per_chunk]
            audio_buffer = []  # Clear buffer

            # Ensure 1-D float32 mono PCM in [-1, 1]
            if audio_data.ndim == 2 and audio_data.shape[1] > 1:
                audio_data = np.mean(audio_data, axis=1)  # mixdown
            else:
                audio_data = audio_data.reshape(-1)
            audio_data = audio_data.astype(np.float32, copy=False)

            # Transcription without timestamps
            segments, _ = model.transcribe(
                audio_data,
                language="en",
                beam_size=1,  # Max speed
            )
            for segment in segments:
                print(f"{segment.text}")


if __name__ == "__main__":
    # Start recorder in background, then run the transcriber loop
    threading.Thread(target=recorder, daemon=True).start()
    transcriber()
