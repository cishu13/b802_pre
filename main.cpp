// main.cpp
#include <iostream>
#include <csignal>
#include <thread>
#include <chrono>
#include "cancel_realtime_and_predictive.h"

/*
Compile using "cmake --build build"
Run using "build/Debug/audio_fft_demo.exe"

Optimized Real-time Predictive Noise Cancellation System
Features:
- LPC-based predictive filtering for latency compensation
- Simple adaptive filtering for real-time noise reduction
- Optimized for ultra-low latency operation
- Performance monitoring and statistics
*/

// Global pointer for signal handler
RealtimePredictiveNoiseCanceller* g_canceller = nullptr;

void signalHandler(int signal) {
    std::cout << "\nReceived interrupt signal. Stopping..." << std::endl;
    if (g_canceller) {
        g_canceller->stop();
    }
    exit(0);
}

int main() {
    std::cout << "=== Optimized Real-time Predictive Noise Cancellation ===" << std::endl;
    std::cout << "Features: LPC prediction, adaptive filtering, ultra-low latency" << std::endl;
    std::cout << "Optimized for minimal processing delay" << std::endl;
    std::cout << "=========================================" << std::endl;

    // Set up signal handler for graceful shutdown
    std::signal(SIGINT, signalHandler);

    // Create optimized noise canceller with smaller block size for lower latency
    RealtimePredictiveNoiseCanceller canceller(44100, 256);  // Smaller block size
    g_canceller = &canceller;

    // Configure latency compensation
    canceller.setLatencyCompensation(20.0f);  // 20ms prediction
    canceller.setAggressiveness(1.0f);        // Balanced aggressiveness

    // Initialize the system
    if (!canceller.initialize()) {
        std::cerr << "Failed to initialize predictive noise cancellation system" << std::endl;
        return 1;
    }

    // Start real-time processing
    if (!canceller.start()) {
        std::cerr << "Failed to start real-time processing" << std::endl;
        return 1;
    }

    // Keep the program running and display performance metrics
    std::cout << "\nPress Ctrl+C to stop the noise cancellation..." << std::endl;
    std::cout << "Performance metrics will be displayed every 5 seconds..." << std::endl;
    
    auto last_metrics_time = std::chrono::steady_clock::now();
    
    while (canceller.isRunning()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        
        // Display performance metrics every 5 seconds
        auto current_time = std::chrono::steady_clock::now();
        auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(current_time - last_metrics_time);
        
        if (elapsed.count() >= 5) {
            float latency_reduction = canceller.getLatencyReduction();
            float prediction_accuracy = canceller.getPredictionAccuracy();
            float real_time_factor = canceller.getRealTimeFactor();
            
            std::cout << "\n--- Performance Metrics ---" << std::endl;
            std::cout << "Latency Reduction: " << (latency_reduction * 100.0f) << "%" << std::endl;
            std::cout << "Prediction Accuracy: " << (prediction_accuracy * 100.0f) << "%" << std::endl;
            std::cout << "Real-time Factor: " << real_time_factor << std::endl;
            std::cout << "CPU Usage: " << (real_time_factor * 100.0f) << "%" << std::endl;
            
            if (latency_reduction > 0.6f) {
                std::cout << "✓ Excellent latency compensation!" << std::endl;
            } else if (latency_reduction > 0.3f) {
                std::cout << "○ Good latency compensation" << std::endl;
            } else {
                std::cout << "△ Prediction adapting to signal..." << std::endl;
            }
            
            if (real_time_factor < 0.5f) {
                std::cout << "✓ Excellent real-time performance!" << std::endl;
            } else if (real_time_factor < 0.8f) {
                std::cout << "○ Good real-time performance" << std::endl;
            } else {
                std::cout << "△ High CPU usage detected" << std::endl;
            }
            
            last_metrics_time = current_time;
        }
    }

    // Clean shutdown
    canceller.stop();
    std::cout << "Predictive noise cancellation stopped." << std::endl;
    
    return 0;
}