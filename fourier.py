import numpy as np
import soundfile as sf
from scipy.fft import fft, ifft

def noise_cancel_audio_fft(input_file, output_file):
    data, samplerate = sf.read(input_file)

    if data.ndim == 2:
        channels = data.shape[1]
        inverted = np.zeros_like(data)
        cancelled = np.zeros_like(data)
        for ch in range(channels):
            inverted[:, ch] = invert_signal_fft(data[:, ch])
            cancelled[:, ch] = data[:, ch] + inverted[:, ch]
    else:
        inverted = invert_signal_fft(data)
        cancelled = data + inverted

    max_val = np.max(np.abs(cancelled))
    if max_val > 1.0:
        cancelled = cancelled / max_val

    sf.write(output_file, cancelled, samplerate)
    print(f"Noise-cancelled audio saved to {output_file}")


def invert_signal_fft(signal):
    freq_domain = fft(signal)

    inverted_freq_domain = -freq_domain

    time_domain = np.real(ifft(inverted_freq_domain))

    return time_domain.astype(np.float32)

noise_cancel_audio_fft("hello_hello.wav", "output_cancelled.wav")
