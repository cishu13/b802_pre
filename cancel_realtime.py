import numpy as np
import sounddevice as sd
from scipy.fft import fft, ifft

# Settings
SAMPLE_RATE = 44100
BLOCK_SIZE = 1024

def process_block(indata):
    # Mono signal
    signal = indata[:, 0]

    freq_domain = fft(signal)
    inverted_freq_domain = -freq_domain
    time_domain = np.real(ifft(inverted_freq_domain))

    return time_domain.astype(np.float32).reshape(-1, 1)


def audio_callback(indata, outdata, frames, time, status):
    if status:
        print(status)

    outdata[:] = process_block(indata)

print("Starting real-time phase-inverted playback (Press Ctrl+C to stop)...")

try:
    with sd.Stream(channels=1,
                   callback=audio_callback,
                   samplerate=SAMPLE_RATE,
                   blocksize=BLOCK_SIZE):
        sd.sleep(60_000)  # Run for 60 seconds
except KeyboardInterrupt:
    print("\nStopped by user.")
