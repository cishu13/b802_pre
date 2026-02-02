# Active Noise Cancellation Project

## Repo简介

**Active Noise Cancellation** 是一个基于 C++ 和 Python 开发的主动降噪项目，用于实现音频信号的实时噪声消除。

**目标**：将 Python 原型代码转换为高性能 C++ 实现，并添加实时音频处理功能。

**主要功能**：
- **IFFT 波形生成**：基于傅里叶逆变换生成抵消波
- **文件降噪**：对 WAV 音频文件进行噪声消除处理
- **实时降噪**：通过麦克风采集音频并尝试实时消除噪声
- **预测滤波器**：使用预测算法减少处理延迟

**技术栈**：
- **语言**：C++17, Python 3
- **C++ 依赖**：PortAudio（音频I/O）、FFTW3（快速傅里叶变换）
- **Python 依赖**：NumPy, SciPy, PyAudio
- **构建工具**：CMake + vcpkg
- **部署**：支持 Docker 容器化

**项目结构**：
- `main.cpp` - C++ 主程序入口
- `cancel_realtime.cpp/h` - 实时降噪实现
- `cancel_realtime_and_predictive.cpp/h` - 带预测滤波器的实时降噪
- `predictive_filter.cpp/h` - 预测滤波算法
- `fourier.py` - Python 傅里叶变换处理脚本
- `cancel_realtime.py` - Python 实时降噪脚本

## 题目Prompt

Update cancel_realtime.py to use predictive and realtime methods from cancel_realtime.cpp and predictive_filter.cpp. Remember, the idea is to use the predictive filter to predict 30 ms (a block or two) in the future, and then use filtering algorithms like LMS to cancel for that predicted value.

## PR链接

待创建
