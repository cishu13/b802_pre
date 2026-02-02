#pragma once

#include <vector>
#include <memory>
#include <fftw3.h>
#include <portaudio.h>
#include <cmath>
#include <algorithm>
#include "predictive_filter.h"


struct ComplexFloat {
    float real, imag;
    
    ComplexFloat() : real(0.0f), imag(0.0f) {}
    ComplexFloat(float r, float i) : real(r), imag(i) {}
    
    operator fftwf_complex*() { return reinterpret_cast<fftwf_complex*>(this); }
    operator const fftwf_complex*() const { return reinterpret_cast<const fftwf_complex*>(this); }
    
    float& operator[](int index) { return (&real)[index]; }
    const float& operator[](int index) const { return (&real)[index]; }
};

class HannWindow {
public:
    HannWindow(int size);
    ~HannWindow();
    void apply(float* data);
    
private:
    std::vector<float> window_;
    int size_;
};

class LMSAdaptiveFilter {
public:
    LMSAdaptiveFilter(int filter_length, float mu = 0.01f);
    ~LMSAdaptiveFilter();
    
    float process(float input, float desired);
    void reset();
    
private:
    std::vector<float> weights_;
    std::vector<float> input_buffer_;
    int filter_length_;
    float mu_;  // Learning rate
    int buffer_index_;
};


class SpectralNoiseEstimator {
public:
    SpectralNoiseEstimator(int fft_size, float alpha = 0.95f, float beta = 0.8f);
    ~SpectralNoiseEstimator();
    
    void update(const fftwf_complex* spectrum);
    void getNoiseSpectrum(fftwf_complex* noise_spectrum) const;
    void getWienerGain(const fftwf_complex* input_spectrum, float* gain) const;
    
private:
    int fft_size_;
    int num_bins_;
    float alpha_;  // Smoothing factor for noise estimation
    float beta_;   // Voice activity detection threshold
    
    std::vector<float> noise_power_;
    std::vector<float> signal_power_;
    std::vector<float> smoothed_power_;
    std::vector<bool> voice_activity_;
    
    int frame_count_;
    static const int MIN_FRAMES_FOR_ESTIMATION = 10;
};

class FDAFFilter {
public:
    FDAFFilter(int fft_size, int filter_length, float mu = 0.01f);
    ~FDAFFilter();
    
    void process(const fftwf_complex* input_spectrum, 
                 const fftwf_complex* desired_spectrum,
                 fftwf_complex* output_spectrum);
    void reset();
    
private:
    int fft_size_;
    int filter_length_;
    int num_bins_;
    float mu_;  // Learning rate
    
    // Frequency domain filter coefficients for each bin
    std::vector<std::vector<ComplexFloat>> freq_weights_;
    std::vector<std::vector<ComplexFloat>> input_history_;
    
    // Circular buffer indices
    std::vector<int> buffer_indices_;
    
    // Power normalization factors
    std::vector<float> power_estimates_;
    float power_alpha_;
};


class OverlapAddProcessor {
public:
    OverlapAddProcessor(int fft_size, int hop_size);
    ~OverlapAddProcessor();
    
    void process(const float* input, float* output);
    
private:
    int fft_size_;
    int hop_size_;
    int overlap_size_;
    
    std::vector<float> input_buffer_;
    std::vector<float> output_buffer_;
    std::vector<float> overlap_buffer_;
    
    // FFTW plans and buffers
    fftwf_plan forward_plan_;
    fftwf_plan inverse_plan_;
    float* fft_input_;
    fftwf_complex* fft_output_;
    fftwf_complex* ifft_input_;
    float* ifft_output_;
    
    HannWindow window_;
    int buffer_pos_;
    bool first_block_;
};

class RealtimeNoiseCanceller {
public:
    RealtimeNoiseCanceller(int sample_rate = 44100, int block_size = 512, bool enable_prediction = true);
    ~RealtimeNoiseCanceller();
    
    bool initialize();
    bool start();
    void stop();
    bool isRunning() const { return is_running_; }
    
    // Latency compensation controls
    void enablePrediction(bool enable) { prediction_enabled_ = enable; }
    void setLatencyCompensation(float latency_ms);
    void setAggressiveness(float factor);
    
    // Performance metrics
    float getLatencyReduction() const;
    float getPredictionAccuracy() const;
    float getRealTimeFactor() const;
    
    // Audio callback function
    static int audioCallback(const void* inputBuffer, void* outputBuffer,
                           unsigned long framesPerBuffer,
                           const PaStreamCallbackTimeInfo* timeInfo,
                           PaStreamCallbackFlags statusFlags,
                           void* userData);
    
private:
    void processAudio(const float* input, float* output, int frames);
    
    int sample_rate_;
    int block_size_;
    int fft_size_;
    int hop_size_;
    
    std::unique_ptr<OverlapAddProcessor> processor_;
    std::unique_ptr<LMSAdaptiveFilter> adaptive_filter_;
    std::unique_ptr<FDAFFilter> fdaf_filter_;
    std::unique_ptr<SpectralNoiseEstimator> noise_estimator_;
    
    // Predictive latency compensation
    std::unique_ptr<LatencyCompensator> latency_compensator_;
    bool prediction_enabled_;
    float target_latency_ms_;
    
    // Additional FFT processing for FDAF
    fftwf_plan forward_plan_fdaf_;
    fftwf_plan inverse_plan_fdaf_;
    float* fdaf_input_;
    fftwf_complex* fdaf_spectrum_;
    fftwf_complex* fdaf_output_spectrum_;
    float* fdaf_output_;
    
    std::vector<float> wiener_gains_;
    
    PaStream* stream_;
    bool is_running_;
    
    // Performance monitoring
    long long total_callbacks_;
    double total_processing_time_;
};
