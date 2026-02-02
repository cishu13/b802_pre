// cancel_realtime_and_predictive.cpp
#define _USE_MATH_DEFINES
#include "cancel_realtime_and_predictive.h"
#include <iostream>
#include <chrono>
#include <cstring>
#include <cmath>
#include <numeric>

// Utility function for Levinson-Durbin algorithm (optimized)
static void levinsonDurbinFast(const std::vector<float>& autocorr, std::vector<float>& lpc_coeffs) {
    int order = lpc_coeffs.size();
    std::vector<float> k(order);
    std::vector<float> a(order + 1, 0.0f);
    std::vector<float> a_prev(order + 1, 0.0f);
    
    float error = autocorr[0];
    if (error < 1e-10f) return;  // Avoid division by zero
    
    for (int i = 1; i <= order; ++i) {
        float sum = 0.0f;
        for (int j = 1; j < i; ++j) {
            sum += a[j] * autocorr[i - j];
        }
        
        k[i-1] = (autocorr[i] - sum) / error;
        a[i] = k[i-1];
        
        for (int j = 1; j < i; ++j) {
            a[j] = a_prev[j] - k[i-1] * a_prev[i - j];
        }
        
        error *= (1.0f - k[i-1] * k[i-1]);
        if (error < 1e-10f) break;
        
        a_prev = a;
    }
    
    for (int i = 0; i < order; ++i) {
        lpc_coeffs[i] = a[i + 1];
    }
}

RealtimePredictiveNoiseCanceller::RealtimePredictiveNoiseCanceller(int sample_rate, int block_size)
    : sample_rate_(sample_rate), block_size_(block_size), target_latency_ms_(20.0f),
      learning_rate_(0.001f), buffer_index_(0), delay_write_pos_(0), delay_read_pos_(0),
      noise_alpha_(0.95f), latency_reduction_(0.0f), prediction_accuracy_(0.0f),
      real_time_factor_(1.0f), aggressiveness_(1.0f), stream_(nullptr), is_running_(false),
      total_callbacks_(0), total_processing_time_(0.0) {
    
    // Calculate prediction samples for target latency
    prediction_samples_ = static_cast<int>(target_latency_ms_ * sample_rate / 1000.0f);
    
    // Initialize LPC components
    lpc_coeffs_.resize(LPC_ORDER, 0.0f);
    autocorr_.resize(LPC_ORDER + 1, 0.0f);
    input_history_.resize(LPC_ORDER * 3, 0.0f);  // Extra history for stability
    
    // Initialize adaptive filter
    adaptive_weights_.resize(FILTER_LENGTH, 0.0f);
    filter_buffer_.resize(FILTER_LENGTH, 0.0f);
    
    // Initialize delay buffer
    delay_length_ = prediction_samples_ + block_size_;
    delay_buffer_.resize(delay_length_, 0.0f);
    delay_write_pos_ = prediction_samples_;  // Start with initial delay
    
    // Initialize noise estimation
    noise_estimate_.resize(block_size_, 0.0f);
    
    // Initialize error tracking
    recent_errors_.resize(ERROR_WINDOW_SIZE, 0.0f);
}

RealtimePredictiveNoiseCanceller::~RealtimePredictiveNoiseCanceller() {
    stop();
}

bool RealtimePredictiveNoiseCanceller::initialize() {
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
    
    // Open stream with minimal latency settings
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
    
    std::cout << "Predictive Noise Canceller initialized successfully" << std::endl;
    std::cout << "Sample rate: " << sample_rate_ << " Hz" << std::endl;
    std::cout << "Block size: " << block_size_ << " samples" << std::endl;
    std::cout << "Target latency compensation: " << target_latency_ms_ << " ms" << std::endl;
    std::cout << "Prediction samples: " << prediction_samples_ << std::endl;
    std::cout << "Expected latency: " << (double)block_size_ / sample_rate_ * 1000.0 << " ms" << std::endl;
    
    return true;
}

bool RealtimePredictiveNoiseCanceller::start() {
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
    std::cout << "Predictive noise cancellation started." << std::endl;
    return true;
}

void RealtimePredictiveNoiseCanceller::stop() {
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
        std::cout << "Final latency reduction: " << (latency_reduction_ * 100.0f) << "%" << std::endl;
        std::cout << "Final prediction accuracy: " << (prediction_accuracy_ * 100.0f) << "%" << std::endl;
    }
}

int RealtimePredictiveNoiseCanceller::audioCallback(const void* inputBuffer, void* outputBuffer,
                                                  unsigned long framesPerBuffer,
                                                  const PaStreamCallbackTimeInfo* timeInfo,
                                                  PaStreamCallbackFlags statusFlags,
                                                  void* userData) {
    
    RealtimePredictiveNoiseCanceller* canceller = static_cast<RealtimePredictiveNoiseCanceller*>(userData);
    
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

void RealtimePredictiveNoiseCanceller::processAudio(const float* input, float* output, int frames) {
    // Store input in delay buffer for comparison
    for (int i = 0; i < frames; ++i) {
        delay_buffer_[delay_write_pos_] = input[i];
        delay_write_pos_ = (delay_write_pos_ + 1) % delay_length_;
    }
    
    // Update LPC coefficients
    updateLPCCoefficients(input, frames);
    
    // Generate prediction
    std::vector<float> predicted(frames);
    predictAhead(input, predicted.data(), frames);
    
    // Apply adaptive filtering
    adaptiveFilter(input, predicted.data(), output, frames);
    
    // Get delayed actual signal for performance measurement
    std::vector<float> delayed_actual(frames);
    for (int i = 0; i < frames; ++i) {
        delayed_actual[i] = delay_buffer_[delay_read_pos_];
        delay_read_pos_ = (delay_read_pos_ + 1) % delay_length_;
    }
    
    // Update performance metrics
    updateMetrics(predicted.data(), delayed_actual.data(), frames);
    
    // Apply final noise reduction and limiting
    for (int i = 0; i < frames; ++i) {
        // Simple noise gate
        float signal_level = std::abs(output[i]);
        if (signal_level < noise_estimate_[i % block_size_] * 0.5f) {
            output[i] *= 0.1f;  // Reduce low-level noise
        }
        
        // Soft limiting to prevent clipping
        output[i] = std::tanh(output[i] * 0.9f);
    }
}

void RealtimePredictiveNoiseCanceller::updateLPCCoefficients(const float* input, int frames) {
    // Update input history
    int history_size = input_history_.size();
    if (frames >= history_size) {
        std::memcpy(input_history_.data(), input + frames - history_size, 
                   history_size * sizeof(float));
    } else {
        std::memmove(input_history_.data(), input_history_.data() + frames,
                    (history_size - frames) * sizeof(float));
        std::memcpy(input_history_.data() + history_size - frames, input,
                   frames * sizeof(float));
    }
    
    // Calculate autocorrelation (optimized)
    std::fill(autocorr_.begin(), autocorr_.end(), 0.0f);
    
    for (int lag = 0; lag <= LPC_ORDER; ++lag) {
        for (int i = lag; i < history_size; ++i) {
            autocorr_[lag] += input_history_[i] * input_history_[i - lag];
        }
        autocorr_[lag] /= (history_size - lag);
    }
    
    // Apply Levinson-Durbin algorithm
    if (autocorr_[0] > 1e-10f) {
        levinsonDurbinFast(autocorr_, lpc_coeffs_);
    }
}

void RealtimePredictiveNoiseCanceller::predictAhead(const float* input, float* predicted, int frames) {
    for (int i = 0; i < frames; ++i) {
        float prediction = 0.0f;
        
        // Use LPC coefficients to predict
        for (int j = 0; j < LPC_ORDER; ++j) {
            int idx = input_history_.size() - 1 - j + i;
            if (idx >= 0 && idx < (int)input_history_.size()) {
                prediction += lpc_coeffs_[j] * input_history_[idx];
            }
        }
        
        predicted[i] = prediction;
        
        // Update history for next prediction
        if (i < frames - 1) {
            input_history_.push_back(input[i]);
            input_history_.erase(input_history_.begin());
        }
    }
}

void RealtimePredictiveNoiseCanceller::adaptiveFilter(const float* input, const float* predicted, 
                                                    float* output, int frames) {
    for (int i = 0; i < frames; ++i) {
        // Update filter buffer
        filter_buffer_[buffer_index_] = input[i];
        
        // Calculate filter output
        float filter_output = 0.0f;
        for (int j = 0; j < FILTER_LENGTH; ++j) {
            int idx = (buffer_index_ - j + FILTER_LENGTH) % FILTER_LENGTH;
            filter_output += adaptive_weights_[j] * filter_buffer_[idx];
        }
        
        // Calculate error (desired - actual)
        float error = predicted[i] - filter_output;
        
        // Update weights using LMS algorithm
        for (int j = 0; j < FILTER_LENGTH; ++j) {
            int idx = (buffer_index_ - j + FILTER_LENGTH) % FILTER_LENGTH;
            adaptive_weights_[j] += learning_rate_ * error * filter_buffer_[idx];
        }
        
        // Blend prediction with filtered input based on confidence
        float blend_factor = aggressiveness_ * prediction_accuracy_;
        output[i] = blend_factor * predicted[i] + (1.0f - blend_factor) * (input[i] - filter_output);
        
        // Update noise estimate
        float signal_power = input[i] * input[i];
        noise_estimate_[i % block_size_] = noise_alpha_ * noise_estimate_[i % block_size_] + 
                                          (1.0f - noise_alpha_) * signal_power;
        
        buffer_index_ = (buffer_index_ + 1) % FILTER_LENGTH;
    }
}

void RealtimePredictiveNoiseCanceller::updateMetrics(const float* predicted, const float* actual, int frames) {
    // Calculate prediction error
    float total_error = 0.0f;
    for (int i = 0; i < frames; ++i) {
        float error = std::abs(predicted[i] - actual[i]);
        total_error += error;
    }
    float mean_error = total_error / frames;
    
    // Update recent errors
    recent_errors_.push_back(mean_error);
    if (recent_errors_.size() > ERROR_WINDOW_SIZE) {
        recent_errors_.pop_front();
    }
    
    // Calculate prediction accuracy
    float avg_error = std::accumulate(recent_errors_.begin(), recent_errors_.end(), 0.0f) / recent_errors_.size();
    prediction_accuracy_ = std::exp(-avg_error * 20.0f);  // Exponential decay with error
    
    // Calculate latency reduction
    latency_reduction_ = prediction_accuracy_ * (target_latency_ms_ / 
        ((float)block_size_ / sample_rate_ * 1000.0f));
    latency_reduction_ = std::min(latency_reduction_, 1.0f);
    
    // Update real-time factor
    real_time_factor_ = (float)(total_processing_time_ / total_callbacks_) / 
                       ((float)block_size_ / sample_rate_);
}

void RealtimePredictiveNoiseCanceller::setLatencyCompensation(float latency_ms) {
    target_latency_ms_ = std::clamp(latency_ms, 5.0f, 50.0f);
    prediction_samples_ = static_cast<int>(target_latency_ms_ * sample_rate_ / 1000.0f);
    
    // Resize delay buffer if needed
    int new_delay_length = prediction_samples_ + block_size_;
    if (new_delay_length != delay_length_) {
        delay_length_ = new_delay_length;
        delay_buffer_.resize(delay_length_, 0.0f);
        delay_write_pos_ = prediction_samples_;
        delay_read_pos_ = 0;
    }
}

void RealtimePredictiveNoiseCanceller::setAggressiveness(float factor) {
    aggressiveness_ = std::clamp(factor, 0.1f, 2.0f);
    
    // Adjust learning rate based on aggressiveness
    learning_rate_ = 0.001f * aggressiveness_;
}