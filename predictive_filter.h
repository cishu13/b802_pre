#pragma once

#include <vector>
#include <memory>
#include <fftw3.h>
#include <cmath>
#include <algorithm>
#include <deque>

// Forward declaration
struct ComplexFloat;

/**
 * Non-causal predictive filter for compensating system latency
 * Uses linear prediction and frequency domain extrapolation
 */
class PredictiveFilter {
public:
    PredictiveFilter(int sample_rate, int prediction_samples, int filter_order = 16);
    ~PredictiveFilter();
    
    // Process input and return predicted output
    void process(const float* input, float* predicted_output, int frames);
    
    // Reset filter state
    void reset();
    
    // Get prediction accuracy metrics
    float getPredictionError() const { return prediction_error_; }
    float getConfidence() const { return confidence_; }
    
private:
    void updateLPCCoefficients(const float* input, int frames);
    void predictLinear(const float* input, float* output, int frames);
    void predictSpectral(const float* input, float* output, int frames);
    void adaptiveBlend(const float* linear_pred, const float* spectral_pred, 
                      float* output, int frames);
    
    int sample_rate_;
    int prediction_samples_;  // Number of samples to predict ahead (30ms worth)
    int filter_order_;        // LPC filter order
    
    // Linear Prediction Coefficients
    std::vector<float> lpc_coeffs_;
    std::vector<float> autocorr_;
    std::vector<float> input_history_;
    
    // Spectral prediction
    int fft_size_;
    fftwf_plan forward_plan_;
    fftwf_plan inverse_plan_;
    float* fft_input_;
    fftwf_complex* fft_output_;
    fftwf_complex* predicted_spectrum_;
    float* ifft_output_;
    
    // Phase tracking for spectral prediction
    std::vector<float> phase_history_;
    std::vector<float> magnitude_history_;
    std::vector<float> frequency_bins_;
    
    // Adaptive blending
    std::vector<float> blend_weights_;
    float prediction_error_;
    float confidence_;
    
    // Circular buffers
    std::deque<std::vector<float>> spectrum_history_;
    int history_length_;
    
    // Performance tracking
    std::vector<float> error_history_;
    int error_history_size_;
};

/**
 * Kalman filter for signal prediction with noise estimation
 */
class KalmanPredictor {
public:
    KalmanPredictor(int state_size = 4, float process_noise = 0.01f, float measurement_noise = 0.1f);
    ~KalmanPredictor();
    
    void predict(float measurement, float& prediction, float& confidence);
    void reset();
    
private:
    int state_size_;
    std::vector<float> state_;          // [position, velocity, acceleration, jerk]
    std::vector<std::vector<float>> P_; // Error covariance matrix
    std::vector<std::vector<float>> F_; // State transition matrix
    std::vector<std::vector<float>> Q_; // Process noise covariance
    std::vector<std::vector<float>> H_; // Measurement matrix
    float R_;                           // Measurement noise variance
    
    void matrixMultiply(const std::vector<std::vector<float>>& A,
                       const std::vector<std::vector<float>>& B,
                       std::vector<std::vector<float>>& result);
    void matrixAdd(const std::vector<std::vector<float>>& A,
                   const std::vector<std::vector<float>>& B,
                   std::vector<std::vector<float>>& result);
    bool matrixInvert(const std::vector<std::vector<float>>& A,
                     std::vector<std::vector<float>>& result);
};

/**
 * Multi-step ahead predictor using ensemble methods
 */
class EnsemblePredictor {
public:
    EnsemblePredictor(int sample_rate, int prediction_samples);
    ~EnsemblePredictor();
    
    void process(const float* input, float* predicted_output, int frames);
    void reset();
    
    float getAccuracy() const { return ensemble_accuracy_; }
    
private:
    std::unique_ptr<PredictiveFilter> lpc_predictor_;
    std::unique_ptr<KalmanPredictor> kalman_predictor_;
    
    // Neural network predictor (simplified)
    struct SimpleNN {
        std::vector<std::vector<float>> weights1_;
        std::vector<std::vector<float>> weights2_;
        std::vector<float> bias1_;
        std::vector<float> bias2_;
        int input_size_;
        int hidden_size_;
        int output_size_;
        
        SimpleNN(int input_size, int hidden_size, int output_size);
        void forward(const std::vector<float>& input, std::vector<float>& output);
        void train(const std::vector<float>& input, const std::vector<float>& target);
    };
    
    std::unique_ptr<SimpleNN> nn_predictor_;
    
    // Ensemble weighting
    std::vector<float> predictor_weights_;
    std::vector<float> predictor_errors_;
    
    // Adaptive weight adjustment
    void updateWeights(const float* actual, const float* lpc_pred, 
                      const float* kalman_pred, const float* nn_pred, int frames);
    
    float ensemble_accuracy_;
    int sample_rate_;
    int prediction_samples_;
    
    // Input history for neural network
    std::deque<float> input_buffer_;
    int nn_input_size_;
};

/**
 * Latency compensation system that integrates predictive filtering
 * with the existing noise cancellation pipeline
 */
class LatencyCompensator {
public:
    LatencyCompensator(int sample_rate, int block_size, float latency_ms = 30.0f);
    ~LatencyCompensator();
    
    // Process audio with latency compensation
    void process(const float* input, float* output, int frames);
    
    // Initialize the compensator
    bool initialize();
    
    // Reset all internal states
    void reset();
    
    // Performance metrics
    float getLatencyReduction() const { return latency_reduction_; }
    float getPredictionAccuracy() const { return prediction_accuracy_; }
    float getRealTimeFactor() const { return real_time_factor_; }
    
    // Adaptive parameters
    void setAdaptiveMode(bool enabled) { adaptive_mode_ = enabled; }
    void setAggressiveness(float factor) { aggressiveness_ = std::clamp(factor, 0.1f, 2.0f); }
    
private:
    int sample_rate_;
    int block_size_;
    int prediction_samples_;  // Samples to predict ahead
    float latency_ms_;
    
    // Predictive components
    std::unique_ptr<EnsemblePredictor> ensemble_predictor_;
    std::unique_ptr<PredictiveFilter> backup_predictor_;
    
    // Delay line for non-causal processing
    std::vector<float> delay_buffer_;
    int delay_write_pos_;
    int delay_read_pos_;
    int delay_length_;
    
    // Crossfading for smooth transitions
    std::vector<float> crossfade_buffer_;
    int crossfade_length_;
    bool crossfading_;
    int crossfade_pos_;
    
    // Performance tracking
    float latency_reduction_;
    float prediction_accuracy_;
    float real_time_factor_;
    
    // Adaptive control
    bool adaptive_mode_;
    float aggressiveness_;
    std::vector<float> recent_errors_;
    int error_window_size_;
    
    // Quality control
    void qualityCheck(const float* predicted, const float* actual, int frames);
    void adaptParameters();
    
    // Utility functions
    void applyCrossfade(const float* input1, const float* input2, 
                       float* output, int frames, float fade_factor);
    float calculateRMSE(const float* predicted, const float* actual, int frames);
};
