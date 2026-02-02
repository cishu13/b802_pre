"""
Real-time noise cancellation with predictive filtering.

This script implements predictive noise cancellation using:
1. LPC (Linear Predictive Coding) for signal prediction
2. LMS (Least Mean Squares) adaptive filtering for noise cancellation
3. Spectral prediction for frequency domain extrapolation

The idea is to predict 30ms (about 1-2 blocks) into the future and use
LMS filtering to cancel the predicted noise, compensating for system latency.

Based on methods from cancel_realtime.cpp and predictive_filter.cpp.
"""

import numpy as np
import sounddevice as sd
from scipy.fft import fft, ifft
from scipy.signal import lfilter
from collections import deque

# Settings
SAMPLE_RATE = 44100
BLOCK_SIZE = 1024
PREDICTION_MS = 30  # Predict 30ms ahead
PREDICTION_SAMPLES = int(SAMPLE_RATE * PREDICTION_MS / 1000)  # ~1323 samples
LPC_ORDER = 16  # Linear prediction filter order
LMS_FILTER_LENGTH = 64  # LMS adaptive filter length
LMS_MU = 0.01  # LMS learning rate


class LMSAdaptiveFilter:
    """
    LMS (Least Mean Squares) adaptive filter.
    Mirrors the C++ LMSAdaptiveFilter implementation.
    """
    
    def __init__(self, filter_length: int, mu: float = 0.01):
        self.filter_length = filter_length
        self.mu = mu  # Learning rate
        self.weights = np.zeros(filter_length)
        self.input_buffer = np.zeros(filter_length)
        self.buffer_index = 0
    
    def process(self, input_sample: float, desired: float) -> float:
        """
        Process one sample through the adaptive filter.
        
        Args:
            input_sample: Current input sample
            desired: Desired output signal
            
        Returns:
            Filter output
        """
        # Update circular input buffer
        self.input_buffer[self.buffer_index] = input_sample
        
        # Calculate filter output (convolution)
        output = 0.0
        for i in range(self.filter_length):
            idx = (self.buffer_index - i + self.filter_length) % self.filter_length
            output += self.weights[i] * self.input_buffer[idx]
        
        # Calculate error
        error = desired - output
        
        # LMS weight update: w[n+1] = w[n] + mu * error * x[n]
        for i in range(self.filter_length):
            idx = (self.buffer_index - i + self.filter_length) % self.filter_length
            self.weights[i] += self.mu * error * self.input_buffer[idx]
        
        # Update buffer index
        self.buffer_index = (self.buffer_index + 1) % self.filter_length
        
        return output
    
    def process_block(self, input_signal: np.ndarray, desired: np.ndarray) -> np.ndarray:
        """Process a block of samples."""
        output = np.zeros(len(input_signal))
        for i in range(len(input_signal)):
            output[i] = self.process(input_signal[i], desired[i])
        return output
    
    def reset(self):
        """Reset filter state."""
        self.weights.fill(0)
        self.input_buffer.fill(0)
        self.buffer_index = 0


class PredictiveFilter:
    """
    Predictive filter using LPC and spectral extrapolation.
    Mirrors the C++ PredictiveFilter implementation.
    """
    
    def __init__(self, sample_rate: int, prediction_samples: int, filter_order: int = 16):
        self.sample_rate = sample_rate
        self.prediction_samples = prediction_samples
        self.filter_order = filter_order
        
        # LPC coefficients
        self.lpc_coeffs = np.zeros(filter_order)
        
        # Input history for prediction
        self.input_history = deque(maxlen=filter_order * 4)
        for _ in range(filter_order * 4):
            self.input_history.append(0.0)
        
        # Spectral prediction
        self.fft_size = 1024
        self.spectrum_history = deque(maxlen=8)
        
        # Frequency bins for phase prediction
        self.frequency_bins = np.fft.rfftfreq(self.fft_size, 1.0 / sample_rate)
        
        # Prediction confidence
        self.confidence = 1.0
    
    def levinson_durbin(self, autocorr: np.ndarray) -> np.ndarray:
        """
        Levinson-Durbin algorithm for computing LPC coefficients.
        """
        order = self.filter_order
        lpc = np.zeros(order)
        
        if autocorr[0] < 1e-10:
            return lpc
        
        error = autocorr[0]
        a = np.zeros(order + 1)
        
        for i in range(1, order + 1):
            # Calculate reflection coefficient
            sum_val = autocorr[i]
            for j in range(1, i):
                sum_val -= a[j] * autocorr[i - j]
            
            k = sum_val / error
            a[i] = k
            
            # Update coefficients
            a_prev = a.copy()
            for j in range(1, i):
                a[j] = a_prev[j] - k * a_prev[i - j]
            
            error *= (1.0 - k * k)
            if error < 1e-10:
                break
        
        lpc[:] = a[1:order + 1]
        return lpc
    
    def update_lpc_coefficients(self, input_signal: np.ndarray):
        """Update LPC coefficients based on recent input."""
        # Calculate autocorrelation
        history = np.array(self.input_history)
        autocorr = np.zeros(self.filter_order + 1)
        
        n = len(history)
        for lag in range(self.filter_order + 1):
            for i in range(lag, n):
                autocorr[lag] += history[i] * history[i - lag]
            if n - lag > 0:
                autocorr[lag] /= (n - lag)
        
        # Compute LPC coefficients using Levinson-Durbin
        self.lpc_coeffs = self.levinson_durbin(autocorr)
    
    def predict_linear(self, frames: int) -> np.ndarray:
        """
        Linear prediction using LPC coefficients.
        Predicts 'frames' samples into the future.
        """
        history = list(self.input_history)
        predicted = np.zeros(frames)
        
        for i in range(frames):
            pred = 0.0
            for j in range(self.filter_order):
                if len(history) - 1 - j >= 0:
                    pred += self.lpc_coeffs[j] * history[len(history) - 1 - j]
            
            predicted[i] = pred
            history.append(pred)  # Use prediction for next step
        
        return predicted
    
    def predict_spectral(self, input_signal: np.ndarray, frames: int) -> np.ndarray:
        """
        Spectral prediction using phase extrapolation.
        """
        # Zero-pad input to FFT size
        padded = np.zeros(self.fft_size)
        copy_size = min(len(input_signal), self.fft_size)
        padded[:copy_size] = input_signal[:copy_size]
        
        # Forward FFT
        spectrum = np.fft.rfft(padded)
        
        # Store in history
        self.spectrum_history.append(spectrum.copy())
        
        if len(self.spectrum_history) < 3:
            # Not enough history, return zeros
            return np.zeros(frames)
        
        # Calculate magnitude and phase
        magnitude = np.abs(spectrum)
        phase = np.angle(spectrum)
        
        # Predict magnitude using linear trend
        prev_spectrum = self.spectrum_history[-2]
        prev_magnitude = np.abs(prev_spectrum)
        mag_trend = magnitude - prev_magnitude
        predicted_magnitude = np.maximum(magnitude + mag_trend, 0)
        
        # Predict phase based on frequency
        phase_advance = 2 * np.pi * self.frequency_bins * self.prediction_samples / self.sample_rate
        predicted_phase = phase + phase_advance
        
        # Reconstruct spectrum
        predicted_spectrum = predicted_magnitude * np.exp(1j * predicted_phase)
        
        # Inverse FFT
        predicted_signal = np.fft.irfft(predicted_spectrum, self.fft_size)
        
        return predicted_signal[:frames]
    
    def process(self, input_signal: np.ndarray) -> np.ndarray:
        """
        Process input and generate predicted output.
        
        Args:
            input_signal: Input audio block
            
        Returns:
            Predicted output for PREDICTION_SAMPLES ahead
        """
        frames = len(input_signal)
        
        # Update LPC coefficients
        self.update_lpc_coefficients(input_signal)
        
        # Get predictions from both methods
        linear_pred = self.predict_linear(frames)
        spectral_pred = self.predict_spectral(input_signal, frames)
        
        # Update input history
        for sample in input_signal:
            self.input_history.append(sample)
        
        # Adaptive blending based on signal variance
        history = np.array(self.input_history)
        variance = np.var(history[-16:]) if len(history) >= 16 else 0.0
        
        # Higher variance favors spectral, lower favors linear
        spectral_weight = np.tanh(variance * 10.0)
        linear_weight = 1.0 - spectral_weight
        
        # Blend predictions
        predicted = linear_weight * linear_pred + spectral_weight * spectral_pred
        
        # Update confidence
        consistency = np.mean(np.abs(linear_pred - spectral_pred))
        self.confidence = np.exp(-consistency * 5.0)
        
        return predicted
    
    def reset(self):
        """Reset filter state."""
        self.lpc_coeffs.fill(0)
        self.input_history.clear()
        for _ in range(self.filter_order * 4):
            self.input_history.append(0.0)
        self.spectrum_history.clear()
        self.confidence = 1.0


class LatencyCompensator:
    """
    Latency compensation using predictive filtering.
    Mirrors the C++ LatencyCompensator implementation.
    """
    
    def __init__(self, sample_rate: int, block_size: int, latency_ms: float = 30.0):
        self.sample_rate = sample_rate
        self.block_size = block_size
        self.latency_ms = latency_ms
        self.prediction_samples = int(latency_ms * sample_rate / 1000)
        
        # Predictive filter
        self.predictor = PredictiveFilter(sample_rate, self.prediction_samples, LPC_ORDER)
        
        # Delay buffer for comparing predictions
        self.delay_length = self.prediction_samples * 2
        self.delay_buffer = np.zeros(self.delay_length)
        self.delay_write_pos = self.prediction_samples
        self.delay_read_pos = 0
        
        # Performance metrics
        self.prediction_accuracy = 0.0
        self.aggressiveness = 1.0
        
        # Error tracking for adaptive control
        self.recent_errors = deque(maxlen=100)
    
    def process(self, input_signal: np.ndarray) -> np.ndarray:
        """
        Process input with latency compensation.
        
        Args:
            input_signal: Input audio block
            
        Returns:
            Latency-compensated output
        """
        frames = len(input_signal)
        
        # Store input in delay buffer
        for i in range(frames):
            self.delay_buffer[self.delay_write_pos] = input_signal[i]
            self.delay_write_pos = (self.delay_write_pos + 1) % self.delay_length
        
        # Generate prediction
        predicted = self.predictor.process(input_signal)
        
        # Get delayed actual signal for comparison
        delayed_actual = np.zeros(frames)
        for i in range(frames):
            delayed_actual[i] = self.delay_buffer[self.delay_read_pos]
            self.delay_read_pos = (self.delay_read_pos + 1) % self.delay_length
        
        # Quality check
        rmse = np.sqrt(np.mean((predicted - delayed_actual) ** 2))
        self.recent_errors.append(rmse)
        mean_error = np.mean(self.recent_errors)
        self.prediction_accuracy = np.exp(-mean_error * 10.0)
        
        # Blend predicted with delayed actual based on confidence
        confidence = self.predictor.confidence * self.aggressiveness
        output = confidence * predicted + (1.0 - confidence) * delayed_actual
        
        return output
    
    def reset(self):
        """Reset compensator state."""
        self.predictor.reset()
        self.delay_buffer.fill(0)
        self.delay_write_pos = self.prediction_samples
        self.delay_read_pos = 0
        self.recent_errors.clear()
        self.prediction_accuracy = 0.0


class RealtimeNoiseCanceller:
    """
    Real-time noise cancellation combining:
    - Predictive filtering (30ms lookahead)
    - LMS adaptive filtering
    - Phase inversion
    
    Mirrors the C++ RealtimeNoiseCanceller implementation.
    """
    
    def __init__(self, sample_rate: int = SAMPLE_RATE, block_size: int = BLOCK_SIZE, 
                 enable_prediction: bool = True):
        self.sample_rate = sample_rate
        self.block_size = block_size
        self.prediction_enabled = enable_prediction
        
        # LMS adaptive filter for noise cancellation
        self.lms_filter = LMSAdaptiveFilter(LMS_FILTER_LENGTH, LMS_MU)
        
        # Latency compensator with predictive filtering
        self.latency_compensator = LatencyCompensator(
            sample_rate, block_size, PREDICTION_MS
        )
        
        # Statistics
        self.total_callbacks = 0
    
    def process_block(self, indata: np.ndarray) -> np.ndarray:
        """
        Process a block of audio with predictive noise cancellation.
        
        Algorithm:
        1. Use predictive filter to estimate signal 30ms ahead
        2. Generate phase-inverted cancellation signal
        3. Apply LMS filtering to adapt cancellation
        """
        # Get mono signal
        signal = indata[:, 0] if len(indata.shape) > 1 else indata
        
        if self.prediction_enabled:
            # Step 1: Get predicted signal (30ms ahead)
            predicted_signal = self.latency_compensator.process(signal)
            
            # Step 2: Generate phase-inverted cancellation
            # Use FFT for frequency domain processing
            freq_domain = fft(predicted_signal)
            inverted_freq = -freq_domain
            cancellation = np.real(ifft(inverted_freq))
            
            # Step 3: Apply LMS filtering to refine cancellation
            # The desired signal is the predicted signal inverted
            desired = -predicted_signal
            lms_output = self.lms_filter.process_block(signal, desired)
            
            # Blend FFT cancellation with LMS adaptive output
            # LMS helps adapt to changing noise characteristics
            output = 0.7 * cancellation + 0.3 * lms_output
            
        else:
            # Fallback: Simple phase inversion without prediction
            freq_domain = fft(signal)
            inverted_freq = -freq_domain
            output = np.real(ifft(inverted_freq))
        
        # Apply soft limiting to prevent clipping
        output = np.tanh(output * 0.8)
        
        self.total_callbacks += 1
        
        return output.astype(np.float32).reshape(-1, 1)


# Global canceller instance
canceller = RealtimeNoiseCanceller(
    sample_rate=SAMPLE_RATE,
    block_size=BLOCK_SIZE,
    enable_prediction=True
)


def audio_callback(indata, outdata, frames, time, status):
    """Audio stream callback function."""
    if status:
        print(status)
    
    outdata[:] = canceller.process_block(indata)


def main():
    """Main entry point."""
    print("=" * 60)
    print("Real-time Predictive Noise Cancellation")
    print("=" * 60)
    print(f"Sample rate: {SAMPLE_RATE} Hz")
    print(f"Block size: {BLOCK_SIZE} samples")
    print(f"Prediction lookahead: {PREDICTION_MS} ms ({PREDICTION_SAMPLES} samples)")
    print(f"LPC filter order: {LPC_ORDER}")
    print(f"LMS filter length: {LMS_FILTER_LENGTH}")
    print(f"LMS learning rate: {LMS_MU}")
    print("=" * 60)
    print("\nStarting real-time predictive noise cancellation...")
    print("Press Ctrl+C to stop.\n")
    
    try:
        with sd.Stream(
            channels=1,
            callback=audio_callback,
            samplerate=SAMPLE_RATE,
            blocksize=BLOCK_SIZE
        ):
            sd.sleep(60_000)  # Run for 60 seconds
    except KeyboardInterrupt:
        print(f"\nStopped by user.")
        print(f"Total blocks processed: {canceller.total_callbacks}")
        print(f"Prediction accuracy: {canceller.latency_compensator.prediction_accuracy:.2%}")


if __name__ == "__main__":
    main()
