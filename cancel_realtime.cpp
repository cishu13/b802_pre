#define _USE_MATH_DEFINES
#include "cancel_realtime.h"
#include <iostream>
#include <chrono>
#include <cstring>
#include <cmath>



// HannWindow implementation
HannWindow::HannWindow(int size) : size_(size) {
    window_.resize(size);
    for (int i = 0; i < size; ++i) {
        window_[i] = 0.5f * (1.0f - std::cos(2.0f * M_PI * i / (size - 1)));
    }
}

HannWindow::~HannWindow() = default;

void HannWindow::apply(float* data) {
    for (int i = 0; i < size_; ++i) {
        data[i] *= window_[i];
    }
}

// LMSAdaptiveFilter implementation
LMSAdaptiveFilter::LMSAdaptiveFilter(int filter_length, float mu)
    : filter_length_(filter_length), mu_(mu), buffer_index_(0) {
    weights_.resize(filter_length, 0.0f);
    input_buffer_.resize(filter_length, 0.0f);
}

LMSAdaptiveFilter::~LMSAdaptiveFilter() = default;

float LMSAdaptiveFilter::process(float input, float desired) {
    // Update input buffer (circular buffer)
    input_buffer_[buffer_index_] = input;
    
    // Calculate filter output
    float output = 0.0f;
    for (int i = 0; i < filter_length_; ++i) {
        int idx = (buffer_index_ - i + filter_length_) % filter_length_;
        output += weights_[i] * input_buffer_[idx];
    }
    
    // Calculate error
    float error = desired - output;
    
    // Update weights using LMS algorithm
    for (int i = 0; i < filter_length_; ++i) {
        int idx = (buffer_index_ - i + filter_length_) % filter_length_;
        weights_[i] += mu_ * error * input_buffer_[idx];
    }
    
    // Update buffer index
    buffer_index_ = (buffer_index_ + 1) % filter_length_;
    
    return output;
}

void LMSAdaptiveFilter::reset() {
    std::fill(weights_.begin(), weights_.end(), 0.0f);
    std::fill(input_buffer_.begin(), input_buffer_.end(), 0.0f);
    buffer_index_ = 0;
}



SpectralNoiseEstimator::SpectralNoiseEstimator(int fft_size, float alpha, float beta)
    : fft_size_(fft_size), alpha_(alpha), beta_(beta), frame_count_(0) {
    
    num_bins_ = fft_size / 2 + 1;
    noise_power_.resize(num_bins_, 0.0f);
    signal_power_.resize(num_bins_, 0.0f);
    smoothed_power_.resize(num_bins_, 0.0f);
    voice_activity_.resize(num_bins_, false);
}

SpectralNoiseEstimator::~SpectralNoiseEstimator() = default;

void SpectralNoiseEstimator::update(const fftwf_complex* spectrum) {
    frame_count_++;
    
    for (int i = 0; i < num_bins_; ++i) {
        // Calculate power spectrum
        float power = spectrum[i][0] * spectrum[i][0] + spectrum[i][1] * spectrum[i][1];
        
        // Smooth the power estimate
        if (frame_count_ == 1) {
            smoothed_power_[i] = power;
        } else {
            smoothed_power_[i] = alpha_ * smoothed_power_[i] + (1.0f - alpha_) * power;
        }
        
        // Voice activity detection based on power ratio
        bool is_voice = false;
        if (frame_count_ > MIN_FRAMES_FOR_ESTIMATION && noise_power_[i] > 0.0f) {
            float snr = smoothed_power_[i] / noise_power_[i];
            is_voice = snr > (1.0f + beta_);
        }
        voice_activity_[i] = is_voice;
        
        // Update noise estimate only during non-voice periods
        if (!is_voice || frame_count_ <= MIN_FRAMES_FOR_ESTIMATION) {
            if (frame_count_ == 1) {
                noise_power_[i] = power;
            } else {
                float noise_alpha = is_voice ? 0.99f : 0.9f;  // Slower update during voice
                noise_power_[i] = noise_alpha * noise_power_[i] + (1.0f - noise_alpha) * power;
            }
        }
        
        // Update signal power estimate
        signal_power_[i] = std::max(smoothed_power_[i], noise_power_[i]);
    }
}

void SpectralNoiseEstimator::getNoiseSpectrum(fftwf_complex* noise_spectrum) const {
    for (int i = 0; i < num_bins_; ++i) {
        float magnitude = std::sqrt(noise_power_[i]);
        noise_spectrum[i][0] = magnitude;  // Real part
        noise_spectrum[i][1] = 0.0f;      // Imaginary part (phase = 0)
    }
}

void SpectralNoiseEstimator::getWienerGain(const fftwf_complex* input_spectrum, float* gain) const {
    for (int i = 0; i < num_bins_; ++i) {
        float signal_power = input_spectrum[i][0] * input_spectrum[i][0] + 
                           input_spectrum[i][1] * input_spectrum[i][1];
        
        if (noise_power_[i] > 0.0f && signal_power > 0.0f) {
            float snr = signal_power / noise_power_[i];
            gain[i] = snr / (1.0f + snr);
            
            // Apply minimum gain to avoid over-suppression
            gain[i] = std::max(gain[i], 0.1f);
        } else {
            gain[i] = 1.0f;
        }
    }
}

// FDAFFilter implementation
FDAFFilter::FDAFFilter(int fft_size, int filter_length, float mu)
    : fft_size_(fft_size), filter_length_(filter_length), mu_(mu), power_alpha_(0.9f) {
    
    num_bins_ = fft_size / 2 + 1;
    
    // Initialize frequency domain weights
    freq_weights_.resize(num_bins_);
    input_history_.resize(num_bins_);
    buffer_indices_.resize(num_bins_, 0);
    power_estimates_.resize(num_bins_, 1e-6f);
    
    for (int i = 0; i < num_bins_; ++i) {
        freq_weights_[i].resize(filter_length_);
        input_history_[i].resize(filter_length_);
        
        // Initialize weights to zero
        for (int j = 0; j < filter_length_; ++j) {
            freq_weights_[i][j] = ComplexFloat(0.0f, 0.0f);
            input_history_[i][j] = ComplexFloat(0.0f, 0.0f);
        }
    }
}

FDAFFilter::~FDAFFilter() = default;

void FDAFFilter::process(const fftwf_complex* input_spectrum,
                        const fftwf_complex* desired_spectrum,
                        fftwf_complex* output_spectrum) {
    
    for (int bin = 0; bin < num_bins_; ++bin) {
        // Update input history (circular buffer)
        int idx = buffer_indices_[bin];
        input_history_[bin][idx].real = input_spectrum[bin][0];
        input_history_[bin][idx].imag = input_spectrum[bin][1];
        
        // Calculate filter output for this frequency bin
        float output_real = 0.0f, output_imag = 0.0f;
        
        for (int tap = 0; tap < filter_length_; ++tap) {
            int hist_idx = (idx - tap + filter_length_) % filter_length_;
            
            // Complex multiplication: (a + bi) * (c + di) = (ac - bd) + (ad + bc)i
            float input_real = input_history_[bin][hist_idx].real;
            float input_imag = input_history_[bin][hist_idx].imag;
            float weight_real = freq_weights_[bin][tap].real;
            float weight_imag = freq_weights_[bin][tap].imag;
            
            output_real += input_real * weight_real - input_imag * weight_imag;
            output_imag += input_real * weight_imag + input_imag * weight_real;
        }
        
        output_spectrum[bin][0] = output_real;
        output_spectrum[bin][1] = output_imag;
        
        // Calculate error
        float error_real = desired_spectrum[bin][0] - output_real;
        float error_imag = desired_spectrum[bin][1] - output_imag;
        
        // Update power estimate for normalization
        float input_power = input_spectrum[bin][0] * input_spectrum[bin][0] + 
                           input_spectrum[bin][1] * input_spectrum[bin][1];
        power_estimates_[bin] = power_alpha_ * power_estimates_[bin] + 
                               (1.0f - power_alpha_) * input_power;
        
        // Normalized LMS update
        float norm_factor = mu_ / (power_estimates_[bin] + 1e-6f);
        
        // Update weights using frequency domain LMS
        for (int tap = 0; tap < filter_length_; ++tap) {
            int hist_idx = (idx - tap + filter_length_) % filter_length_;
            
            float input_real = input_history_[bin][hist_idx].real;
            float input_imag = input_history_[bin][hist_idx].imag;
            
            // Complex conjugate multiplication for weight update
            freq_weights_[bin][tap].real += norm_factor * (error_real * input_real + error_imag * input_imag);
            freq_weights_[bin][tap].imag += norm_factor * (error_imag * input_real - error_real * input_imag);
        }
        
        // Update buffer index
        buffer_indices_[bin] = (buffer_indices_[bin] + 1) % filter_length_;
    }
}

void FDAFFilter::reset() {
    for (int i = 0; i < num_bins_; ++i) {
        buffer_indices_[i] = 0;
        power_estimates_[i] = 1e-6f;
        
        for (int j = 0; j < filter_length_; ++j) {
            freq_weights_[i][j] = ComplexFloat(0.0f, 0.0f);
            input_history_[i][j] = ComplexFloat(0.0f, 0.0f);
        }
    }
}


// OverlapAddProcessor implementation
OverlapAddProcessor::OverlapAddProcessor(int fft_size, int hop_size)
    : fft_size_(fft_size), hop_size_(hop_size), window_(fft_size), 
      buffer_pos_(0), first_block_(true) {
    
    overlap_size_ = fft_size - hop_size;
    
    input_buffer_.resize(fft_size, 0.0f);
    output_buffer_.resize(fft_size, 0.0f);
    overlap_buffer_.resize(overlap_size_, 0.0f);
    
    // Allocate FFTW buffers
    fft_input_ = fftwf_alloc_real(fft_size);
    fft_output_ = fftwf_alloc_complex(fft_size / 2 + 1);
    ifft_input_ = fftwf_alloc_complex(fft_size / 2 + 1);
    ifft_output_ = fftwf_alloc_real(fft_size);
    
    // Create FFTW plans
    forward_plan_ = fftwf_plan_dft_r2c_1d(fft_size, fft_input_, fft_output_, FFTW_MEASURE);
    inverse_plan_ = fftwf_plan_dft_c2r_1d(fft_size, ifft_input_, ifft_output_, FFTW_MEASURE);
}

OverlapAddProcessor::~OverlapAddProcessor() {
    fftwf_destroy_plan(forward_plan_);
    fftwf_destroy_plan(inverse_plan_);
    fftwf_free(fft_input_);
    fftwf_free(fft_output_);
    fftwf_free(ifft_input_);
    fftwf_free(ifft_output_);
}

void OverlapAddProcessor::process(const float* input, float* output) {
    // Copy input to buffer
    std::memcpy(input_buffer_.data(), input, hop_size_ * sizeof(float));
    
    // Apply Hann window
    window_.apply(input_buffer_.data());
    
    // Copy to FFTW input buffer
    std::memcpy(fft_input_, input_buffer_.data(), fft_size_ * sizeof(float));
    
    // Forward FFT
    fftwf_execute(forward_plan_);
    
    // Phase inversion (multiply by -1 in frequency domain)
    for (int i = 0; i < fft_size_ / 2 + 1; ++i) {
        ifft_input_[i][0] = -fft_output_[i][0];  // Real part
        ifft_input_[i][1] = -fft_output_[i][1];  // Imaginary part
    }
    
    // Inverse FFT
    fftwf_execute(inverse_plan_);
    
    // Normalize (FFTW doesn't normalize inverse transform)
    float norm_factor = 1.0f / fft_size_;
    for (int i = 0; i < fft_size_; ++i) {
        output_buffer_[i] = ifft_output_[i] * norm_factor;
    }
    
    // Apply window again for perfect reconstruction
    window_.apply(output_buffer_.data());
    
    // Overlap-add
    if (!first_block_) {
        for (int i = 0; i < overlap_size_; ++i) {
            output_buffer_[i] += overlap_buffer_[i];
        }
    }
    
    // Copy output
    std::memcpy(output, output_buffer_.data(), hop_size_ * sizeof(float));
    
    // Save overlap for next block
    std::memcpy(overlap_buffer_.data(), 
                output_buffer_.data() + hop_size_, 
                overlap_size_ * sizeof(float));
    
    first_block_ = false;
}

// RealtimeNoiseCanceller implementation
RealtimeNoiseCanceller::RealtimeNoiseCanceller(int sample_rate, int block_size, bool enable_prediction)
    : sample_rate_(sample_rate), block_size_(block_size), stream_(nullptr), 
      is_running_(false), total_callbacks_(0), total_processing_time_(0.0),
      prediction_enabled_(enable_prediction), target_latency_ms_(30.0f) {
    
    // Use larger FFT size for better frequency resolution
    fft_size_ = block_size * 4;  // 4x zero padding
    hop_size_ = block_size;
    
    processor_ = std::make_unique<OverlapAddProcessor>(fft_size_, hop_size_);
    adaptive_filter_ = std::make_unique<LMSAdaptiveFilter>(64, 0.001f);  // 64-tap filter
    fdaf_filter_ = std::make_unique<FDAFFilter>(fft_size_, 32, 0.01f);   // 32-tap FDAF
    noise_estimator_ = std::make_unique<SpectralNoiseEstimator>(fft_size_, 0.95f, 0.8f);
    
    // Initialize predictive latency compensation if enabled
    if (prediction_enabled_) {
        latency_compensator_ = std::make_unique<LatencyCompensator>(sample_rate_, block_size_, target_latency_ms_);
        latency_compensator_->initialize();
    }
    
    // Initialize FDAF FFT plans and buffers
    fdaf_input_ = fftwf_alloc_real(fft_size_);
    fdaf_spectrum_ = fftwf_alloc_complex(fft_size_ / 2 + 1);
    fdaf_output_spectrum_ = fftwf_alloc_complex(fft_size_ / 2 + 1);
    fdaf_output_ = fftwf_alloc_real(fft_size_);
    
    forward_plan_fdaf_ = fftwf_plan_dft_r2c_1d(fft_size_, fdaf_input_, fdaf_spectrum_, FFTW_MEASURE);
    inverse_plan_fdaf_ = fftwf_plan_dft_c2r_1d(fft_size_, fdaf_output_spectrum_, fdaf_output_, FFTW_MEASURE);
    
    wiener_gains_.resize(fft_size_ / 2 + 1);
}

RealtimeNoiseCanceller::~RealtimeNoiseCanceller() {
    stop();
    
    // Clean up FDAF resources
    if (forward_plan_fdaf_) fftwf_destroy_plan(forward_plan_fdaf_);
    if (inverse_plan_fdaf_) fftwf_destroy_plan(inverse_plan_fdaf_);
    if (fdaf_input_) fftwf_free(fdaf_input_);
    if (fdaf_spectrum_) fftwf_free(fdaf_spectrum_);
    if (fdaf_output_spectrum_) fftwf_free(fdaf_output_spectrum_);
    if (fdaf_output_) fftwf_free(fdaf_output_);
}


bool RealtimeNoiseCanceller::initialize() {
    PaError err = Pa_Initialize();
    if (err != paNoError) {
        std::cerr << "Failed to initialize PortAudio: " << Pa_GetErrorText(err) << std::endl;
        return false;
    }
    
    PaStreamParameters inputParameters, outputParameters;
    
    // Input parameters
    inputParameters.device = Pa_GetDefaultInputDevice();
    if (inputParameters.device == paNoDevice) {
        std::cerr << "No default input device found" << std::endl;
        Pa_Terminate();
        return false;
    }
    inputParameters.channelCount = 1;
    inputParameters.sampleFormat = paFloat32;
    inputParameters.suggestedLatency = Pa_GetDeviceInfo(inputParameters.device)->defaultLowInputLatency;
    inputParameters.hostApiSpecificStreamInfo = nullptr;
    
    // Output parameters
    outputParameters.device = Pa_GetDefaultOutputDevice();
    if (outputParameters.device == paNoDevice) {
        std::cerr << "No default output device found" << std::endl;
        Pa_Terminate();
        return false;
    }
    outputParameters.channelCount = 1;
    outputParameters.sampleFormat = paFloat32;
    outputParameters.suggestedLatency = Pa_GetDeviceInfo(outputParameters.device)->defaultLowOutputLatency;
    outputParameters.hostApiSpecificStreamInfo = nullptr;
    
    // Open stream
    err = Pa_OpenStream(&stream_,
                        &inputParameters,
                        &outputParameters,
                        sample_rate_,
                        block_size_,
                        paClipOff,
                        audioCallback,
                        this);
    
    if (err != paNoError) {
        std::cerr << "Failed to open stream: " << Pa_GetErrorText(err) << std::endl;
        Pa_Terminate();
        return false;
    }
    
    std::cout << "Audio system initialized successfully" << std::endl;
    std::cout << "Sample rate: " << sample_rate_ << " Hz" << std::endl;
    std::cout << "Block size: " << block_size_ << " samples" << std::endl;
    std::cout << "FFT size: " << fft_size_ << " samples" << std::endl;
    std::cout << "Expected latency: " << (double)block_size_ / sample_rate_ * 1000.0 << " ms" << std::endl;
    
    return true;
}

bool RealtimeNoiseCanceller::start() {
    if (!stream_) {
        std::cerr << "Stream not initialized" << std::endl;
        return false;
    }
    
    PaError err = Pa_StartStream(stream_);
    if (err != paNoError) {
        std::cerr << "Failed to start stream: " << Pa_GetErrorText(err) << std::endl;
        return false;
    }
    
    is_running_ = true;
    std::cout << "Real-time noise cancellation started. Press Ctrl+C to stop." << std::endl;
    return true;
}

void RealtimeNoiseCanceller::stop() {
    if (stream_) {
        if (is_running_) {
            Pa_StopStream(stream_);
            is_running_ = false;
        }
        Pa_CloseStream(stream_);
        stream_ = nullptr;
    }
    Pa_Terminate();
    
    // Print performance statistics
    if (total_callbacks_ > 0) {
        double avg_processing_time = total_processing_time_ / total_callbacks_;
        double real_time_factor = avg_processing_time / ((double)block_size_ / sample_rate_);
        
        std::cout << "\nPerformance Statistics:" << std::endl;
        std::cout << "Total callbacks: " << total_callbacks_ << std::endl;
        std::cout << "Average processing time: " << avg_processing_time * 1000.0 << " ms" << std::endl;
        std::cout << "Real-time factor: " << real_time_factor << std::endl;
        std::cout << "CPU usage: " << real_time_factor * 100.0 << "%" << std::endl;
    }
}

int RealtimeNoiseCanceller::audioCallback(const void* inputBuffer, void* outputBuffer,
                                        unsigned long framesPerBuffer,
                                        const PaStreamCallbackTimeInfo* timeInfo,
                                        PaStreamCallbackFlags statusFlags,
                                        void* userData) {
    
    RealtimeNoiseCanceller* canceller = static_cast<RealtimeNoiseCanceller*>(userData);
    
    auto start_time = std::chrono::high_resolution_clock::now();
    
    const float* input = static_cast<const float*>(inputBuffer);
    float* output = static_cast<float*>(outputBuffer);
    
    if (input && output) {
        canceller->processAudio(input, output, framesPerBuffer);
    } else {
        // Fill with silence if no input/output
        std::memset(output, 0, framesPerBuffer * sizeof(float));
    }
    
    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time);
    
    canceller->total_processing_time_ += duration.count() / 1000000.0;
    canceller->total_callbacks_++;
    
    return paContinue;
}

void RealtimeNoiseCanceller::processAudio(const float* input, float* output, int frames) {
    // Copy input to FDAF buffer with zero padding
    std::memset(fdaf_input_, 0, fft_size_ * sizeof(float));
    std::memcpy(fdaf_input_, input, frames * sizeof(float));
    
    // Forward FFT for FDAF processing
    fftwf_execute(forward_plan_fdaf_);
    
    // Update noise estimator
    noise_estimator_->update(fdaf_spectrum_);
    
    // Get Wiener gains for spectral subtraction
    noise_estimator_->getWienerGain(fdaf_spectrum_, wiener_gains_.data());
    
    // Apply spectral subtraction using Wiener gains
    fftwf_complex* desired_spectrum = new fftwf_complex[fft_size_ / 2 + 1];
    for (int i = 0; i < fft_size_ / 2 + 1; ++i) {
        desired_spectrum[i][0] = fdaf_spectrum_[i][0] * wiener_gains_[i];
        desired_spectrum[i][1] = fdaf_spectrum_[i][1] * wiener_gains_[i];
    }
    
    // Process through FDAF
    fdaf_filter_->process(fdaf_spectrum_, desired_spectrum, fdaf_output_spectrum_);
    
    // Inverse FFT
    fftwf_execute(inverse_plan_fdaf_);
    
    // Normalize and extract initial output
    float norm_factor = 1.0f / fft_size_;
    std::vector<float> processed_output(frames);
    for (int i = 0; i < frames; ++i) {
        processed_output[i] = fdaf_output_[i] * norm_factor;
    }
    
    // Apply additional time-domain adaptive filtering
    for (int i = 0; i < frames; ++i) {
        float filtered = adaptive_filter_->process(input[i], processed_output[i]);
        
        // Blend FDAF output with time-domain adaptive filter
        processed_output[i] = 0.8f * processed_output[i] + 0.2f * filtered;
        
        // Apply soft limiting to prevent clipping
        processed_output[i] = std::tanh(processed_output[i] * 0.8f);
    }
    
    // Apply predictive latency compensation if enabled
    if (prediction_enabled_ && latency_compensator_) {
        latency_compensator_->process(processed_output.data(), output, frames);
    } else {
        // Copy processed output directly
        std::memcpy(output, processed_output.data(), frames * sizeof(float));
    }
    
    // Clean up
    delete[] desired_spectrum;
}

// Latency compensation control methods
void RealtimeNoiseCanceller::setLatencyCompensation(float latency_ms) {
    target_latency_ms_ = latency_ms;
    if (latency_compensator_) {
        // Recreate compensator with new latency target
        latency_compensator_ = std::make_unique<LatencyCompensator>(sample_rate_, block_size_, target_latency_ms_);
        latency_compensator_->initialize();
    }
}

void RealtimeNoiseCanceller::setAggressiveness(float factor) {
    if (latency_compensator_) {
        latency_compensator_->setAggressiveness(factor);
    }
}

float RealtimeNoiseCanceller::getLatencyReduction() const {
    if (latency_compensator_) {
        return latency_compensator_->getLatencyReduction();
    }
    return 0.0f;
}

float RealtimeNoiseCanceller::getPredictionAccuracy() const {
    if (latency_compensator_) {
        return latency_compensator_->getPredictionAccuracy();
    }
    return 0.0f;
}

float RealtimeNoiseCanceller::getRealTimeFactor() const {
    if (latency_compensator_) {
        return latency_compensator_->getRealTimeFactor();
    }
    return (float)(total_processing_time_ / total_callbacks_) / ((float)block_size_ / sample_rate_);
}
