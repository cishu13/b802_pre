# Active Noise Cancelation Project

This is a project in active noise canceling. This currently includes a script for generating IFFT waves, but is quite slow, as it runs in python. The goal for this is to generate the code in C++ instead (convert from Python and add features).

## Setup for Python

Create virtual env (called venv) using 
python -m venv venv

Then activate using 
venv/Scripts/activate 
(for windows)

Then run 
pip install -r requirements.txt

Finall, the script of fourier.py will output a canceled version of an audio file (of hello_hello.wav), while cancel_realtime.py will access your microphone and attempt to cancel during real time. This has high latency, and really you just hear waves to cancel somewhat later. Run these using:
python fourier.py
and
python cancel_realtime.py

(the latter requires microphone access)

## Setup for CPP
This requires some dependencies, and I installed portaudio and fftw3 using vcpkg. If you do not have portaudio, you can download it using this: https://learn.microsoft.com/en-us/vcpkg/get_started/get-started?pivots=shell-powershell

Once vcpkg is in your path, cd to the project directory and run 
vcpkg new --application

Then, run 
vcpkg add port fttw3
and
vcpkg add port portaudio
(this will make the vcpkg.json file attached within the zip)

Next, run
vcpkg install


This will install the necessary dependencies (and may take some time if you have slow wifi like me).

I've included the CMakeLists.txt in the zip file, as this contains the necessary information for compilation. 

Update the CmakePresets.json for the path to your vcpkg location. 

Then, use 
cmake --preset vcpkg
Or change vcpkg here to reflect the "name" specified in your .json file. I added the following to my settings.json in the .vscode folder:
"cmake.configureSettings": {
    "cmake.configurePreset": "vcpkg"
}

Then run cmake --build build

To run the resulting executable, use build\Debug\audio_fft_demo.exe

To start, this just has a basic main.cpp that ensures that portaudio and fftw3 are installed.


