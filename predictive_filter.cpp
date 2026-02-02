#define _USE_MATH_DEFINES
#include "predictive_filter.h"
#include <iostream>
#include <cstring>
#include <cmath>
#include <numeric>
#include <random>
#include <chrono>

// Utility function for Levinson-Durbin algorithm
static void levinsonDurbin(const std::vector<float>& autocorr, std::vector<float>& lpc_coeffs) {
    int order = lpc_coeffs.size();
    std::vector<float> k(order);
    std::vector<float> a(order + 1);
    std::vector<float> a_prev(order + 1);
    
    float error = autocorr[0];
    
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
        a_prev = a;
    }
    
    for (int i = 0; i < order; ++i) {
        lpc_coeffs[i] = a[i + 1];
    }
}

// PredictiveFilter implementation
PredictiveFilter::PredictiveFilter(int sample_rate, int prediction_samples, int filter_order)
    : sample_rate_(sample_rate), prediction_samples_(prediction_samples), 
      filter_order_(filter_order), prediction_error_(0.0f), confidence_(1.0f),
      history_length_(8), error_history_size_(100) {
    
    lpc_coeffs_.resize(filter_order_, 0.0f);
    autocorr_.resize(filter_order_ + 1, 0.0f);
    input_history_.resize(filter_order_ * 4, 0.0f);  // Extra history for better prediction
    
    // FFT setup for spectral prediction
    fft_size_ = 1024;  // Fixed size for spectral analysis
    fft_input_ = fftwf_alloc_real(fft_size_);
    fft_output_ = fftwf_alloc_complex(fft_size_ / 2 + 1);
    predicted_spectrum_ = fftwf_alloc_complex(fft_size_ / 2 + 1);
    ifft_output_ = fftwf_alloc_real(fft_size_);
    
    forward_plan_ = fftwf_plan_dft_r2c_1d(fft_size_, fft_input_, fft_output_, FFTW_MEASURE);
    inverse_plan_ = fftwf_plan_dft_c2r_1d(fft_size_, predicted_spectrum_, ifft_output_, FFTW_MEASURE);
    
    // Initialize phase and magnitude tracking
    int num_bins = fft_size_ / 2 + 1;
    phase_history_.resize(num_bins * history_length_, 0.0f);
    magnitude_history_.resize(num_bins * history_length_, 0.0f);
    frequency_bins_.resize(num_bins);
    
    for (int i = 0; i < num_bins; ++i) {
        frequency_bins_[i] = (float)i * sample_rate_ / fft_size_;
    }
    
    blend_weights_.resize(num_bins, 0.5f);  // Start with equal weighting
    error_history_.resize(error_history_size_, 0.0f);
    
    // Initialize spectrum history
    spectrum_history_.resize(history_length_);
    for (auto& spectrum : spectrum_history_) {
        spectrum.resize(num_bins * 2);  // Real and imaginary parts
    }
}

PredictiveFilter::~PredictiveFilter() {
    if (forward_plan_) fftwf_destroy_plan(forward_plan_);
    if (inverse_plan_) fftwf_destroy_plan(inverse_plan_);
    if (fft_input_) fftwf_free(fft_input_);
    if (fft_output_) fftwf_free(fft_output_);
    if (predicted_spectrum_) fftwf_free(predicted_spectrum_);
    if (ifft_output_) fftwf_free(ifft_output_);
}

void PredictiveFilter::process(const float* input, float* predicted_output, int frames) {
    // Update LPC coefficients based on recent input
    updateLPCCoefficients(input, frames);
    
    // Create temporary buffers for different prediction methods
    std::vector<float> linear_pred(frames);
    std::vector<float> spectral_pred(frames);
    
    // Linear prediction
    predictLinear(input, linear_pred.data(), frames);
    
    // Spectral prediction
    predictSpectral(input, spectral_pred.data(), frames);
    
    // Adaptive blending of predictions
    adaptiveBlend(linear_pred.data(), spectral_pred.data(), predicted_output, frames);
    
    // Update input history
    int history_size = input_history_.size();
    if (frames >= history_size) {
        std::memcpy(input_history_.data(), input + frames - history_size, 
                   history_size * sizeof(float));
    } else {
        // Shift existing history
        std::memmove(input_history_.data(), input_history_.data() + frames,
                    (history_size - frames) * sizeof(float));
        // Add new input
        std::memcpy(input_history_.data() + history_size - frames, input,
                   frames * sizeof(float));
    }
}

void PredictiveFilter::updateLPCCoefficients(const float* input, int frames) {
    // Calculate autocorrelation
    std::fill(autocorr_.begin(), autocorr_.end(), 0.0f);
    
    int total_samples = input_history_.size();
    for (int lag = 0; lag <= filter_order_; ++lag) {
        for (int i = lag; i < total_samples; ++i) {
            autocorr_[lag] += input_history_[i] * input_history_[i - lag];
        }
        autocorr_[lag] /= (total_samples - lag);
    }
    
    // Apply Levinson-Durbin algorithm
    if (autocorr_[0] > 1e-10f) {  // Avoid division by zero
        levinsonDurbin(autocorr_, lpc_coeffs_);
    }
}

void PredictiveFilter::predictLinear(const float* input, float* output, int frames) {
    for (int i = 0; i < frames; ++i) {
        float prediction = 0.0f;
        
        // Use LPC coefficients to predict next sample
        for (int j = 0; j < filter_order_; ++j) {
            int idx = input_history_.size() - 1 - j + i;
            if (idx >= 0 && idx < (int)input_history_.size()) {
                prediction += lpc_coeffs_[j] * input_history_[idx];
            }
        }
        
        output[i] = prediction;
        
        // Update history with current input for next prediction
        if (i < frames - 1) {
            input_history_.push_back(input[i]);
            input_history_.erase(input_history_.begin());
        }
    }
}

void PredictiveFilter::predictSpectral(const float* input, float* output, int frames) {
    // Prepare FFT input with zero padding
    std::memset(fft_input_, 0, fft_size_ * sizeof(float));
    int copy_size = std::min(frames, fft_size_);
    std::memcpy(fft_input_, input, copy_size * sizeof(float));
    
    // Forward FFT
    fftwf_execute(forward_plan_);
    
    int num_bins = fft_size_ / 2 + 1;
    
    // Extract magnitude and phase
    std::vector<float> current_magnitude(num_bins);
    std::vector<float> current_phase(num_bins);
    
    for (int i = 0; i < num_bins; ++i) {
        float real = fft_output_[i][0];
        float imag = fft_output_[i][1];
        current_magnitude[i] = std::sqrt(real * real + imag * imag);
        current_phase[i] = std::atan2(imag, real);
    }
    
    // Store current spectrum in history
    spectrum_history_.push_back(std::vector<float>(num_bins * 2));
    auto& current_spectrum = spectrum_history_.back();
    for (int i = 0; i < num_bins; ++i) {
        current_spectrum[i * 2] = fft_output_[i][0];
        current_spectrum[i * 2 + 1] = fft_output_[i][1];
    }
    
    if (spectrum_history_.size() > history_length_) {
        spectrum_history_.pop_front();
    }
    
    // Predict future spectrum based on trends
    if (spectrum_history_.size() >= 3) {
        for (int i = 0; i < num_bins; ++i) {
            // Linear extrapolation of magnitude
            float mag_trend = 0.0f;
            if (spectrum_history_.size() >= 2) {
                auto& prev = spectrum_history_[spectrum_history_.size() - 2];
                auto& curr = spectrum_history_[spectrum_history_.size() - 1];
                
                float prev_mag = std::sqrt(prev[i*2] * prev[i*2] + prev[i*2+1] * prev[i*2+1]);
                float curr_mag = std::sqrt(curr[i*2] * curr[i*2] + curr[i*2+1] * curr[i*2+1]);
                mag_trend = curr_mag - prev_mag;
            }
            
            float predicted_magnitude = current_magnitude[i] + mag_trend;
            predicted_magnitude = std::max(predicted_magnitude, 0.0f);
            
            // Phase prediction based on frequency
            float predicted_phase = current_phase[i] + 
                2.0f * M_PI * frequency_bins_[i] * prediction_samples_ / sample_rate_;
            
            // Convert back to complex form
            predicted_spectrum_[i][0] = predicted_magnitude * std::cos(predicted_phase);
            predicted_spectrum_[i][1] = predicted_magnitude * std::sin(predicted_phase);
        }
        
        // Inverse FFT
        fftwf_execute(inverse_plan_);
        
        // Normalize and extract output
        float norm_factor = 1.0f / fft_size_;
        for (int i = 0; i < frames; ++i) {
            output[i] = ifft_output_[i] * norm_factor;
        }
    } else {
        // Not enough history, fall back to simple extrapolation
        for (int i = 0; i < frames; ++i) {
            output[i] = input[std::max(0, frames - 1 - i)];
        }
    }
}

void PredictiveFilter::adaptiveBlend(const float* linear_pred, const float* spectral_pred,
                                   float* output, int frames) {
    // Calculate recent prediction errors to adjust blending
    float linear_error = 0.0f, spectral_error = 0.0f;
    
    // Simple blending based on signal characteristics
    for (int i = 0; i < frames; ++i) {
        // Adaptive weight based on signal stability
        float signal_variance = 0.0f;
        int window = std::min(16, (int)input_history_.size());
        
        if (window > 1) {
            float mean = 0.0f;
            for (int j = 0; j < window; ++j) {
                mean += input_history_[input_history_.size() - 1 - j];
            }
            mean /= window;
            
            for (int j = 0; j < window; ++j) {
                float diff = input_history_[input_history_.size() - 1 - j] - mean;
                signal_variance += diff * diff;
            }
            signal_variance /= window;
        }
        
        // Higher variance favors spectral prediction, lower variance favors linear
        float spectral_weight = std::tanh(signal_variance * 10.0f);
        float linear_weight = 1.0f - spectral_weight;
        
        output[i] = linear_weight * linear_pred[i] + spectral_weight * spectral_pred[i];
    }
    
    // Update confidence based on prediction consistency
    float consistency = 0.0f;
    for (int i = 0; i < frames; ++i) {
        float diff = std::abs(linear_pred[i] - spectral_pred[i]);
        consistency += diff;
    }
    consistency /= frames;
    
    confidence_ = std::exp(-consistency * 5.0f);  // Exponential decay with difference
}

void PredictiveFilter::reset() {
    std::fill(lpc_coeffs_.begin(), lpc_coeffs_.end(), 0.0f);
    std::fill(autocorr_.begin(), autocorr_.end(), 0.0f);
    std::fill(input_history_.begin(), input_history_.end(), 0.0f);
    std::fill(phase_history_.begin(), phase_history_.end(), 0.0f);
    std::fill(magnitude_history_.begin(), magnitude_history_.end(), 0.0f);
    std::fill(blend_weights_.begin(), blend_weights_.end(), 0.5f);
    std::fill(error_history_.begin(), error_history_.end(), 0.0f);
    
    spectrum_history_.clear();
    prediction_error_ = 0.0f;
    confidence_ = 1.0f;
}

// KalmanPredictor implementation
KalmanPredictor::KalmanPredictor(int state_size, float process_noise, float measurement_noise)
    : state_size_(state_size), R_(measurement_noise) {
    
    state_.resize(state_size_, 0.0f);
    P_.resize(state_size_, std::vector<float>(state_size_, 0.0f));
    F_.resize(state_size_, std::vector<float>(state_size_, 0.0f));
    Q_.resize(state_size_, std::vector<float>(state_size_, 0.0f));
    H_.resize(1, std::vector<float>(state_size_, 0.0f));
    
    // Initialize state transition matrix (constant velocity model)
    for (int i = 0; i < state_size_; ++i) {
        F_[i][i] = 1.0f;
        if (i < state_size_ - 1) {
            F_[i][i + 1] = 1.0f;  // dt = 1 sample
        }
    }
    
    // Initialize process noise covariance
    for (int i = 0; i < state_size_; ++i) {
        Q_[i][i] = process_noise * (i + 1);  // Higher order derivatives have more noise
    }
    
    // Initialize measurement matrix (observe position only)
    H_[0][0] = 1.0f;
    
    // Initialize error covariance
    for (int i = 0; i < state_size_; ++i) {
        P_[i][i] = 1.0f;
    }
}

KalmanPredictor::~KalmanPredictor() = default;

void KalmanPredictor::predict(float measurement, float& prediction, float& confidence) {
    // Prediction step
    std::vector<float> predicted_state(state_size_);
    std::vector<std::vector<float>> predicted_P(state_size_, std::vector<float>(state_size_));
    
    // x_k|k-1 = F * x_k-1|k-1
    for (int i = 0; i < state_size_; ++i) {
        predicted_state[i] = 0.0f;
        for (int j = 0; j < state_size_; ++j) {
            predicted_state[i] += F_[i][j] * state_[j];
        }
    }
    
    // P_k|k-1 = F * P_k-1|k-1 * F^T + Q
    std::vector<std::vector<float>> FP(state_size_, std::vector<float>(state_size_));
    matrixMultiply(F_, P_, FP);
    
    std::vector<std::vector<float>> F_transpose(state_size_, std::vector<float>(state_size_));
    for (int i = 0; i < state_size_; ++i) {
        for (int j = 0; j < state_size_; ++j) {
            F_transpose[i][j] = F_[j][i];
        }
    }
    
    std::vector<std::vector<float>> FPFT(state_size_, std::vector<float>(state_size_));
    matrixMultiply(FP, F_transpose, FPFT);
    matrixAdd(FPFT, Q_, predicted_P);
    
    // Update step
    // Innovation: y = z - H * x_k|k-1
    float innovation = measurement - predicted_state[0];  // H * x is just x[0]
    
    // Innovation covariance: S = H * P_k|k-1 * H^T + R
    float S = predicted_P[0][0] + R_;
    
    // Kalman gain: K = P_k|k-1 * H^T * S^-1
    std::vector<float> K(state_size_);
    for (int i = 0; i < state_size_; ++i) {
        K[i] = predicted_P[i][0] / S;
    }
    
    // Updated state: x_k|k = x_k|k-1 + K * y
    for (int i = 0; i < state_size_; ++i) {
        state_[i] = predicted_state[i] + K[i] * innovation;
    }
    
    // Updated covariance: P_k|k = (I - K * H) * P_k|k-1
    for (int i = 0; i < state_size_; ++i) {
        for (int j = 0; j < state_size_; ++j) {
            float delta = (i == 0) ? K[i] : 0.0f;  // K * H
            P_[i][j] = predicted_P[i][j] - delta * predicted_P[0][j];
        }
    }
    
    // Output prediction (current state estimate)
    prediction = state_[0];
    confidence = 1.0f / (1.0f + P_[0][0]);  // Higher confidence with lower uncertainty
}

void KalmanPredictor::reset() {
    std::fill(state_.begin(), state_.end(), 0.0f);
    for (int i = 0; i < state_size_; ++i) {
        for (int j = 0; j < state_size_; ++j) {
            P_[i][j] = (i == j) ? 1.0f : 0.0f;
        }
    }
}

void KalmanPredictor::matrixMultiply(const std::vector<std::vector<float>>& A,
                                   const std::vector<std::vector<float>>& B,
                                   std::vector<std::vector<float>>& result) {
    int rows_A = A.size();
    int cols_A = A[0].size();
    int cols_B = B[0].size();
    
    for (int i = 0; i < rows_A; ++i) {
        for (int j = 0; j < cols_B; ++j) {
            result[i][j] = 0.0f;
            for (int k = 0; k < cols_A; ++k) {
                result[i][j] += A[i][k] * B[k][j];
            }
        }
    }
}

void KalmanPredictor::matrixAdd(const std::vector<std::vector<float>>& A,
                               const std::vector<std::vector<float>>& B,
                               std::vector<std::vector<float>>& result) {
    int rows = A.size();
    int cols = A[0].size();
    
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            result[i][j] = A[i][j] + B[i][j];
        }
    }
}

bool KalmanPredictor::matrixInvert(const std::vector<std::vector<float>>& A,
                                 std::vector<std::vector<float>>& result) {
    // Simple 1x1 matrix inversion for this use case
    if (A.size() == 1 && A[0].size() == 1) {
        if (std::abs(A[0][0]) < 1e-10f) return false;
        result[0][0] = 1.0f / A[0][0];
        return true;
    }
    
    // For larger matrices, would need more sophisticated inversion
    return false;
}

// SimpleNN implementation
EnsemblePredictor::SimpleNN::SimpleNN(int input_size, int hidden_size, int output_size)
    : input_size_(input_size), hidden_size_(hidden_size), output_size_(output_size) {
    
    // Initialize weights with small random values
    std::random_device rd;
    std::mt19937 gen(rd());
    std::normal_distribution<float> dist(0.0f, 0.1f);
    
    weights1_.resize(hidden_size_, std::vector<float>(input_size_));
    weights2_.resize(output_size_, std::vector<float>(hidden_size_));
    bias1_.resize(hidden_size_);
    bias2_.resize(output_size_);
    
    for (int i = 0; i < hidden_size_; ++i) {
        bias1_[i] = dist(gen);
        for (int j = 0; j < input_size_; ++j) {
            weights1_[i][j] = dist(gen);
        }
    }
    
    for (int i = 0; i < output_size_; ++i) {
        bias2_[i] = dist(gen);
        for (int j = 0; j < hidden_size_; ++j) {
            weights2_[i][j] = dist(gen);
        }
    }
}

void EnsemblePredictor::SimpleNN::forward(const std::vector<float>& input, std::vector<float>& output) {
    // Hidden layer
    std::vector<float> hidden(hidden_size_);
    for (int i = 0; i < hidden_size_; ++i) {
        hidden[i] = bias1_[i];
        for (int j = 0; j < input_size_; ++j) {
            hidden[i] += weights1_[i][j] * input[j];
        }
        hidden[i] = std::tanh(hidden[i]);  // Activation function
    }
    
    // Output layer
    output.resize(output_size_);
    for (int i = 0; i < output_size_; ++i) {
        output[i] = bias2_[i];
        for (int j = 0; j < hidden_size_; ++j) {
            output[i] += weights2_[i][j] * hidden[j];
        }
    }
}

void EnsemblePredictor::SimpleNN::train(const std::vector<float>& input, const std::vector<float>& target) {
    // Simple gradient descent (very basic implementation)
    std::vector<float> output;
    forward(input, output);
    
    float learning_rate = 0.001f;
    
    // Calculate output error
    std::vector<float> output_error(output_size_);
    for (int i = 0; i < output_size_; ++i) {
        output_error[i] = target[i] - output[i];
    }
    
    // Update output layer weights (simplified)
    for (int i = 0; i < output_size_; ++i) {
        bias2_[i] += learning_rate * output_error[i];
        for (int j = 0; j < hidden_size_; ++j) {
            weights2_[i][j] += learning_rate * output_error[i] * std::tanh(bias1_[j]);
        }
    }
}

// EnsemblePredictor implementation
EnsemblePredictor::EnsemblePredictor(int sample_rate, int prediction_samples)
    : sample_rate_(sample_rate), prediction_samples_(prediction_samples),
      ensemble_accuracy_(0.0f), nn_input_size_(32) {
    
    lpc_predictor_ = std::make_unique<PredictiveFilter>(sample_rate, prediction_samples, 16);
    kalman_predictor_ = std::make_unique<KalmanPredictor>(4, 0.01f, 0.1f);
    nn_predictor_ = std::make_unique<SimpleNN>(nn_input_size_, 16, 1);
    
    predictor_weights_ = {0.4f, 0.3f, 0.3f};  // LPC, Kalman, NN
    predictor_errors_.resize(3, 0.0f);
    
    input_buffer_.resize(nn_input_size_, 0.0f);
}

EnsemblePredictor::~EnsemblePredictor() = default;

void EnsemblePredictor::process(const float* input, float* predicted_output, int frames) {
    std::vector<float> lpc_pred(frames);
    std::vector<float> kalman_pred(frames);
    std::vector<float> nn_pred(frames);
    
    // LPC prediction
    lpc_predictor_->process(input, lpc_pred.data(), frames);
    
    // Kalman prediction (sample by sample)
    for (int i = 0; i < frames; ++i) {
        float pred, conf;
        kalman_predictor_->predict(input[i], pred, conf);
        kalman_pred[i] = pred;
    }
    
    // Neural network prediction
    for (int i = 0; i < frames; ++i) {
        // Update input buffer
        input_buffer_.push_back(input[i]);
        if (input_buffer_.size() > nn_input_size_) {
            input_buffer_.pop_front();
        }
        
        if (input_buffer_.size() == nn_input_size_) {
            std::vector<float> nn_input(input_buffer_.begin(), input_buffer_.end());
            std::vector<float> nn_output;
            nn_predictor_->forward(nn_input, nn_output);
            nn_pred[i] = nn_output.empty() ? 0.0f : nn_output[0];
        } else {
            nn_pred[i] = 0.0f;
        }
    }
    
    // Ensemble combination
    for (int i = 0; i < frames; ++i) {
        predicted_output[i] = predictor_weights_[0] * lpc_pred[i] +
                             predictor_weights_[1] * kalman_pred[i] +
                             predictor_weights_[2] * nn_pred[i];
    }
}

void EnsemblePredictor::updateWeights(const float* actual, const float* lpc_pred,
                                    const float* kalman_pred, const float* nn_pred, int frames) {
    // Calculate individual predictor errors
    std::vector<float> errors(3, 0.0f);
    
    for (int i = 0; i < frames; ++i) {
        errors[0] += std::abs(actual[i] - lpc_pred[i]);
        errors[1] += std::abs(actual[i] - kalman_pred[i]);
        errors[2] += std::abs(actual[i] - nn_pred[i]);
    }
    
    for (int i = 0; i < 3; ++i) {
        errors[i] /= frames;
        predictor_errors_[i] = 0.9f * predictor_errors_[i] + 0.1f * errors[i];
    }
    
    // Update weights based on inverse error (better predictors get higher weight)
    float total_inv_error = 0.0f;
    for (int i = 0; i < 3; ++i) {
        float inv_error = 1.0f / (predictor_errors_[i] + 1e-6f);
        predictor_weights_[i] = inv_error;
        total_inv_error += inv_error;
    }
    
    // Normalize weights
    for (int i = 0; i < 3; ++i) {
        predictor_weights_[i] /= total_inv_error;
    }
    
    // Calculate ensemble accuracy
    float ensemble_error = 0.0f;
    for (int i = 0; i < frames; ++i) {
        float ensemble_pred = predictor_weights_[0] * lpc_pred[i] +
                             predictor_weights_[1] * kalman_pred[i] +
                             predictor_weights_[2] * nn_pred[i];
        ensemble_error += std::abs(actual[i] - ensemble_pred);
    }
    ensemble_accuracy_ = 1.0f / (1.0f + ensemble_error / frames);
}

void EnsemblePredictor::reset() {
    lpc_predictor_->reset();
    kalman_predictor_->reset();
    
    predictor_weights_ = {0.4f, 0.3f, 0.3f};
    std::fill(predictor_errors_.begin(), predictor_errors_.end(), 0.0f);
    input_buffer_.clear();
    ensemble_accuracy_ = 0.0f;
}

// LatencyCompensator implementation
LatencyCompensator::LatencyCompensator(int sample_rate, int block_size, float latency_ms)
    : sample_rate_(sample_rate), block_size_(block_size), latency_ms_(latency_ms),
      latency_reduction_(0.0f), prediction_accuracy_(0.0f), real_time_factor_(1.0f),
      adaptive_mode_(true), aggressiveness_(1.0f), error_window_size_(100),
      delay_write_pos_(0), delay_read_pos_(0), crossfading_(false), crossfade_pos_(0) {
    
    prediction_samples_ = static_cast<int>(latency_ms * sample_rate / 1000.0f);
    
    ensemble_predictor_ = std::make_unique<EnsemblePredictor>(sample_rate, prediction_samples_);
    backup_predictor_ = std::make_unique<PredictiveFilter>(sample_rate, prediction_samples_, 12);
    
    // Initialize delay buffer for non-causal processing
    delay_length_ = prediction_samples_ * 2;  // Double buffer for safety
    delay_buffer_.resize(delay_length_, 0.0f);
    
    // Initialize crossfading
    crossfade_length_ = block_size / 4;  // 25% of block size for smooth transitions
    crossfade_buffer_.resize(crossfade_length_, 0.0f);
    
    // Initialize performance tracking
    recent_errors_.resize(error_window_size_, 0.0f);
}

LatencyCompensator::~LatencyCompensator() = default;

bool LatencyCompensator::initialize() {
    // Reset all internal states
    reset();
    
    std::cout << "Latency Compensator initialized:" << std::endl;
    std::cout << "  Target latency compensation: " << latency_ms_ << " ms" << std::endl;
    std::cout << "  Prediction samples: " << prediction_samples_ << std::endl;
    std::cout << "  Delay buffer length: " << delay_length_ << " samples" << std::endl;
    
    return true;
}

void LatencyCompensator::process(const float* input, float* output, int frames) {
    auto start_time = std::chrono::high_resolution_clock::now();
    
    // Store input in delay buffer
    for (int i = 0; i < frames; ++i) {
        delay_buffer_[delay_write_pos_] = input[i];
        delay_write_pos_ = (delay_write_pos_ + 1) % delay_length_;
    }
    
    // Generate prediction
    std::vector<float> predicted_output(frames);
    ensemble_predictor_->process(input, predicted_output.data(), frames);
    
    // Get delayed actual signal for comparison and quality control
    std::vector<float> delayed_actual(frames);
    for (int i = 0; i < frames; ++i) {
        delayed_actual[i] = delay_buffer_[delay_read_pos_];
        delay_read_pos_ = (delay_read_pos_ + 1) % delay_length_;
    }
    
    // Quality check and adaptive control
    qualityCheck(predicted_output.data(), delayed_actual.data(), frames);
    
    // Apply crossfading if needed for smooth transitions
    if (crossfading_) {
        applyCrossfade(predicted_output.data(), delayed_actual.data(), 
                      output, frames, (float)crossfade_pos_ / crossfade_length_);
        crossfade_pos_++;
        if (crossfade_pos_ >= crossfade_length_) {
            crossfading_ = false;
            crossfade_pos_ = 0;
        }
    } else {
        // Use predicted output with confidence-based blending
        float confidence = ensemble_predictor_->getAccuracy();
        float blend_factor = confidence * aggressiveness_;
        
        for (int i = 0; i < frames; ++i) {
            output[i] = blend_factor * predicted_output[i] + 
                       (1.0f - blend_factor) * delayed_actual[i];
        }
    }
    
    // Update performance metrics
    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time);
    float processing_time = duration.count() / 1000000.0f;
    float expected_time = (float)frames / sample_rate_;
    real_time_factor_ = processing_time / expected_time;
    
    // Adaptive parameter adjustment
    if (adaptive_mode_) {
        adaptParameters();
    }
}

void LatencyCompensator::reset() {
    ensemble_predictor_->reset();
    backup_predictor_->reset();
    
    std::fill(delay_buffer_.begin(), delay_buffer_.end(), 0.0f);
    std::fill(crossfade_buffer_.begin(), crossfade_buffer_.end(), 0.0f);
    std::fill(recent_errors_.begin(), recent_errors_.end(), 0.0f);
    
    delay_write_pos_ = prediction_samples_;  // Start with some delay
    delay_read_pos_ = 0;
    crossfading_ = false;
    crossfade_pos_ = 0;
    
    latency_reduction_ = 0.0f;
    prediction_accuracy_ = 0.0f;
    real_time_factor_ = 1.0f;
}

void LatencyCompensator::qualityCheck(const float* predicted, const float* actual, int frames) {
    float rmse = calculateRMSE(predicted, actual, frames);
    
    // Update recent errors
    recent_errors_.push_back(rmse);
    if (recent_errors_.size() > error_window_size_) {
        recent_errors_.erase(recent_errors_.begin());
    }
    
    // Calculate prediction accuracy
    float mean_error = std::accumulate(recent_errors_.begin(), recent_errors_.end(), 0.0f) / recent_errors_.size();
    prediction_accuracy_ = std::exp(-mean_error * 10.0f);  // Exponential decay with error
    
    // Calculate latency reduction (how much we're ahead)
    float effective_latency = latency_ms_ * prediction_accuracy_;
    latency_reduction_ = effective_latency / latency_ms_;
    
    // Trigger crossfading if prediction quality drops significantly
    if (prediction_accuracy_ < 0.3f && !crossfading_) {
        crossfading_ = true;
        crossfade_pos_ = 0;
    }
}

void LatencyCompensator::adaptParameters() {
    // Adjust aggressiveness based on recent performance
    float mean_error = std::accumulate(recent_errors_.begin(), recent_errors_.end(), 0.0f) / recent_errors_.size();
    
    if (mean_error < 0.1f) {
        // Good performance, can be more aggressive
        aggressiveness_ = std::min(2.0f, aggressiveness_ * 1.01f);
    } else if (mean_error > 0.3f) {
        // Poor performance, be more conservative
        aggressiveness_ = std::max(0.1f, aggressiveness_ * 0.99f);
    }
    
    // Adjust prediction parameters based on signal characteristics
    // This could include adjusting filter orders, learning rates, etc.
}

void LatencyCompensator::applyCrossfade(const float* input1, const float* input2,
                                      float* output, int frames, float fade_factor) {
    fade_factor = std::clamp(fade_factor, 0.0f, 1.0f);
    
    for (int i = 0; i < frames; ++i) {
        // Smooth crossfade using cosine interpolation
        float smooth_factor = 0.5f * (1.0f - std::cos(M_PI * fade_factor));
        output[i] = (1.0f - smooth_factor) * input1[i] + smooth_factor * input2[i];
    }
}

float LatencyCompensator::calculateRMSE(const float* predicted, const float* actual, int frames) {
    float sum_squared_error = 0.0f;
    
    for (int i = 0; i < frames; ++i) {
        float error = predicted[i] - actual[i];
        sum_squared_error += error * error;
    }
    
    return std::sqrt(sum_squared_error / frames);
}
