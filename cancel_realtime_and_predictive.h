// cancel_realtime_and_predictive.h
#pragma once

#include <vector>
#include <memory>
#include <fftw3.h>
#include <portaudio.h>
#include <cmath>
#include <algorithm>
#include <deque>

/**
 * Optimized real-time noise canceller with predictive latency compensation
 * Focuses on lowest latency using LPC prediction and simple adaptive filtering
 */
class RealtimePredictiveNoiseCanceller {
public:
    RealtimePredictiveNoiseCanceller(int sample_rate = 44100, int block_size = 256);
    ~RealtimePredictiveNoiseCanceller();
    
    bool initialize();
    bool start();
    void stop();
    bool isRunning() const { return is_running_; }
    
    // Latency compensation controls
    void setLatencyCompensation(float latency_ms);
    void setAggressiveness(float factor);
    
    // Performance metrics
    float getLatencyReduction() const { return latency_reduction_; }
    float getPredictionAccuracy() const { return prediction_accuracy_; }
    float getRealTimeFactor() const { return real_time_factor_; }
    
    // Audio callback function
    static int audioCallback(const void* inputBuffer, void* outputBuffer,
                           unsigned long framesPerBuffer,
                           const PaStreamCallbackTimeInfo* timeInfo,
                           PaStreamCallbackFlags statusFlags,
                           void* userData);
    
private:
    void processAudio(const float* input, float* output, int frames);
    void updateLPCCoefficients(const float* input, int frames);
    void predictAhead(const float* input, float* predicted, int frames);
    void adaptiveFilter(const float* input, const float* predicted, float* output, int frames);
    void updateMetrics(const float* predicted, const float* actual, int frames);
    
    // Core parameters
    int sample_rate_;
    int block_size_;
    float target_latency_ms_;
    int prediction_samples_;
    
    // LPC prediction
    static const int LPC_ORDER = 12;
    std::vector<float> lpc_coeffs_;
    std::vector<float> autocorr_;
    std::vector<float> input_history_;
    
    // Simple adaptive filter
    static const int FILTER_LENGTH = 32;
    std::vector<float> adaptive_weights_;
    std::vector<float> filter_buffer_;
    float learning_rate_;
    int buffer_index_;
    
    // Delay compensation
    std::vector<float> delay_buffer_;
    int delay_write_pos_;
    int delay_read_pos_;
    int delay_length_;
    
    // Noise estimation (simplified)
    std::vector<float> noise_estimate_;
    float noise_alpha_;
    
    // Performance tracking
    float latency_reduction_;
    float prediction_accuracy_;
    float real_time_factor_;
    float aggressiveness_;
    
    std::deque<float> recent_errors_;
    static const int ERROR_WINDOW_SIZE = 50;
    
    // PortAudio
    PaStream* stream_;
    bool is_running_;
    
    // Performance monitoring
    long long total_callbacks_;
    double total_processing_time_;
};