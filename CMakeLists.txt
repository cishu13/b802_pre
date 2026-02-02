cmake_minimum_required(VERSION 3.14)
project(audio_fft_demo)

set(CMAKE_CXX_STANDARD 17)

find_package(FFTW3 REQUIRED)
find_package(FFTW3f REQUIRED)
find_package(portaudio REQUIRED)

add_executable(audio_fft_demo main.cpp cancel_realtime_and_predictive.h cancel_realtime_and_predictive.cpp cancel_realtime.h cancel_realtime.cpp predictive_filter.h predictive_filter.cpp)

target_link_libraries(audio_fft_demo PRIVATE FFTW3::fftw3f portaudio)
