FROM python:3.11-slim

# Prevent interactive prompts during installation
ENV DEBIAN_FRONTEND=noninteractive

# Install base dependencies
RUN apt-get update && apt-get install -y \
    # Build tools
    build-essential \
    cmake \
    git \
    curl \
    zip \
    unzip \
    tar \
    pkg-config \
    # Audio dependencies
    libasound2-dev \
    portaudio19-dev \
    libfftw3-dev \
    # Additional tools
    nano \
    vim \
    && rm -rf /var/lib/apt/lists/*

# Install vcpkg
RUN git clone https://github.com/Microsoft/vcpkg.git /opt/vcpkg && \
    cd /opt/vcpkg && \
    ./bootstrap-vcpkg.sh && \
    ln -s /opt/vcpkg/vcpkg /usr/local/bin/vcpkg

# Set vcpkg environment
ENV VCPKG_ROOT=/opt/vcpkg

# Set working directory
WORKDIR /workspace

# Copy project files
COPY . .

# Fix requirements.txt encoding if needed
RUN if file requirements.txt | grep -q "UTF-16"; then \
        iconv -f UTF-16LE -t UTF-8 requirements.txt > requirements_utf8.txt && \
        mv requirements_utf8.txt requirements.txt; \
    fi

# Install Python dependencies (no venv needed in container)
RUN pip install --upgrade pip && \
    pip install -r requirements.txt

# Default to bash shell
CMD ["/bin/bash"]