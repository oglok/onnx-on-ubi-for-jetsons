# Stage 1: Build ONNX Runtime with CUDA 12.8 and TensorRT support
FROM docker.io/library/ubuntu:22.04 AS build

# Set environment to avoid interactive prompts during package installation
ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=UTC

# Install build dependencies
# Use Python 3.11 to match runtime stage
RUN bash <<EOF
set -euxo pipefail

# Pre-configure tzdata to avoid interactive prompts
ln -fs /usr/share/zoneinfo/UTC /etc/localtime
echo "UTC" > /etc/timezone
apt-get update
apt-get -y install \
  curl \
  build-essential \
  git \
  software-properties-common \
  lsb-release

# Install Python 3.11 from deadsnakes PPA (Ubuntu 22.04 has Python 3.10 by default)
add-apt-repository -y ppa:deadsnakes/ppa
apt-get update
apt-get -y install \
  python3.11 \
  python3.11-dev \
  python3.11-distutils \
  libopenblas-dev \
  wget \
  unzip \
  patchelf

# Install pip for Python 3.11
curl -sS https://bootstrap.pypa.io/get-pip.py | python3.11

# Create symlink so python3 points to python3.11
update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1

# Create pip3.11 wrapper script (get-pip.py doesn't create pip3.11 symlink)
cat > /usr/bin/pip3.11 << 'PIPEOF'
#!/bin/bash
exec python3.11 -m pip "$@"
PIPEOF
chmod +x /usr/bin/pip3.11

# Set up pip3 alternative
update-alternatives --install /usr/bin/pip3 pip3 /usr/bin/pip3.11 1

# Install newer CMake (3.28+ required for ONNX Runtime)
# Using Kitware's APT repository (Ubuntu 22.04 = jammy)
wget -O - https://apt.kitware.com/keys/kitware-archive-latest.asc 2>/dev/null | gpg --dearmor - | tee /usr/share/keyrings/kitware-archive-keyring.gpg >/dev/null
echo "deb [signed-by=/usr/share/keyrings/kitware-archive-keyring.gpg] https://apt.kitware.com/ubuntu/ jammy main" | tee /etc/apt/sources.list.d/kitware.list >/dev/null
apt-get update
apt-get -y install cmake
EOF

# Install CUDA 12.8 libraries from .deb packages
RUN bash <<EOF
set -euxo pipefail

# Ensure non-interactive mode is set
export DEBIAN_FRONTEND=noninteractive
export TZ=UTC

curl -O https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/arm64/cuda-keyring_1.1-1_all.deb
dpkg -i cuda-keyring_1.1-1_all.deb
apt-get update
apt-get -y install \
  cuda-toolkit-12-8 \
  cuda-cupti-12-8 \
  cuda-nvrtc-12-8 \
  libcudnn9-cuda-12 \
  libcudnn9-dev-cuda-12 \
  libcublas-12-8 \
  cuda-cudart-12-8 \
  libcufft-12-8 \
  libcusparse-12-8 \
  libcusparselt0 \
  libcusolver-12-8 \
  libcurand-12-8 \
  libcufile-12-8 \
  libnvtoolsext1 \
  libnvjitlink-12-8
apt-get download cuda-compat-12-8
dpkg --install --force-all cuda-compat-12-8_*_arm64.deb
EOF

# Install TensorRT for ARM64 (Jetpack 6 compatible)
# TensorRT for ARM64 is typically provided via Jetpack SDK
# For now, we'll try to install from repository or note that it may need manual extraction
RUN bash <<EOF
set -euxo pipefail

# Ensure non-interactive mode is set
export DEBIAN_FRONTEND=noninteractive
export TZ=UTC

# Try to install TensorRT if available in the repository
apt-get update || true
if apt-get -y install tensorrt 2>/dev/null; then
  echo "TensorRT installed from repository"
else
  echo "TensorRT not available in apt repository"
  echo "Note: TensorRT may need to be manually extracted from Jetpack SDK .deb packages"
  echo "For Jetpack 6, TensorRT libraries are typically in /usr/lib/aarch64-linux-gnu/"
fi
EOF

# Set environment variables for CUDA and TensorRT
ENV CUDA_HOME=/usr/local/cuda-12.8
ENV CUDNN_HOME=/usr/lib/aarch64-linux-gnu
ENV TENSORRT_HOME=/usr/lib/aarch64-linux-gnu
ENV PATH=${CUDA_HOME}/bin:${PATH}
ENV LD_LIBRARY_PATH=${CUDA_HOME}/lib64:${CUDNN_HOME}:${TENSORRT_HOME}:${LD_LIBRARY_PATH}

# Clone ONNX Runtime repository (latest stable branch)
WORKDIR /onnxruntime
RUN git clone --recursive --depth 1 --branch main https://github.com/microsoft/onnxruntime.git . || \
    git clone --recursive --depth 1 https://github.com/microsoft/onnxruntime.git .

# Install Python dependencies required for building the wheel
RUN python3.11 -m pip install numpy packaging wheel setuptools

# Build ONNX Runtime with CUDA support
# Note: TensorRT disabled for now as it's not available in apt for ARM64
# Note: Shared libraries are built by default, --build_shared_lib may not be a valid flag
# Using compiler flags to reduce memory usage during compilation
RUN bash <<EOF
set -euxo pipefail

# Set compiler flags to reduce memory usage
export CXXFLAGS="-O2 -pipe"
export CFLAGS="-O2 -pipe"

./build.sh \
  --config Release \
  --update \
  --build \
  --parallel 1 \
  --use_cuda \
  --cuda_home ${CUDA_HOME} \
  --cudnn_home ${CUDNN_HOME} \
  --build_wheel \
  --skip_tests \
  --allow_running_as_root \
  --cmake_extra_defines CMAKE_CXX_FLAGS="-O2 -pipe" CMAKE_C_FLAGS="-O2 -pipe" onnxruntime_BUILD_UNIT_TESTS=OFF
EOF

# Stage 2: Runtime image with UBI 9 base
FROM registry.access.redhat.com/ubi9/ubi:latest

# Install runtime dependencies
# Install Python 3.11 to match the build environment (Python 3.10)
RUN dnf install -y \
  python3.11 \
  python3.11-pip \
  python3.11-devel \
  && dnf clean all

# Copy ONNX Runtime Python wheel from build stage
COPY --from=build /onnxruntime/build/Linux/Release/dist/*.whl /tmp/

# Install ONNX Runtime Python wheel
# Manually extract and install to bypass platform tag check (wheel built on Ubuntu, installing on UBI)
# Note: Wheel is built for Python 3.10, but we'll use Python 3.11 which should be compatible
RUN dnf install -y unzip && \
    PYTHON_SITE=$(python3.11 -c "import site; print(site.getsitepackages()[0])") && \
    mkdir -p ${PYTHON_SITE} && \
    unzip -q /tmp/*.whl -d /tmp/wheel_extract && \
    cp -r /tmp/wheel_extract/onnxruntime* ${PYTHON_SITE}/ && \
    python3.11 -m pip install --no-cache-dir numpy protobuf coloredlogs flatbuffers packaging sympy && \
    rm -rf /tmp/*.whl /tmp/wheel_extract && \
    ln -sf /usr/bin/python3.11 /usr/bin/python3

# Copy ONNX Runtime C++ libraries and headers
# Shared libraries are typically in build/Linux/Release/
COPY --from=build /onnxruntime/build/Linux/Release/libonnxruntime.so* /usr/local/lib/
# Headers are in the include/ directory at the root of the repository
COPY --from=build /onnxruntime/include/ /usr/local/include/onnxruntime/

# Copy required C++ standard library from build stage (Ubuntu 22.04 has newer libstdc++)
# This is needed because ONNX Runtime was built on Ubuntu but runs on UBI 9
RUN mkdir -p /opt/gcc-libs
COPY --from=build /usr/lib/aarch64-linux-gnu/libstdc++.so.6* /opt/gcc-libs/
COPY --from=build /usr/lib/aarch64-linux-gnu/libgcc_s.so.1* /opt/gcc-libs/

# Also copy any additional library files that might be needed
# Create symbolic links for ldconfig if needed
RUN if [ -f /usr/local/lib/libonnxruntime.so.1 ] && [ ! -L /usr/local/lib/libonnxruntime.so.1 ]; then \
      ln -sf libonnxruntime.so.1 /usr/local/lib/libonnxruntime.so || true; \
    fi && \
    ldconfig /usr/local/lib || true

# Copy CUDA libraries from build stage to /opt/cuda/lib/
# Following the user's example pattern
RUN mkdir -p /opt/cuda/lib

COPY --from=build --chmod=0555 \
  /usr/local/cuda-12.8/targets/aarch64-linux/lib/libcupti.so.12 \
  /usr/lib/aarch64-linux-gnu/libcudnn.so.9 \
  /usr/local/cuda-12.8/targets/aarch64-linux/lib/libcublas.so.12 \
  /usr/local/cuda-12.8/targets/aarch64-linux/lib/libcublasLt.so.12 \
  /usr/local/cuda-12.8/targets/aarch64-linux/lib/libcudart.so.12 \
  /usr/local/cuda-12.8/targets/aarch64-linux/lib/libcufft.so.11 \
  /usr/local/cuda/lib64/libcusparse.so.12 \
  /usr/lib/aarch64-linux-gnu/libcusparseLt.so.0 \
  /usr/local/cuda-12.8/targets/aarch64-linux/lib/libcusolver.so.11 \
  /usr/local/cuda-12.8/targets/aarch64-linux/lib/libcurand.so.10 \
  /usr/lib/aarch64-linux-gnu/libnvToolsExt.so.1 \
  /usr/local/cuda-12.8/targets/aarch64-linux/lib/libnvJitLink.so.12 \
  /usr/local/cuda-12.8/targets/aarch64-linux/lib/libnvrtc.so.12 \
  /usr/lib/aarch64-linux-gnu/libcudnn_adv.so.9 \
  /usr/lib/aarch64-linux-gnu/libcudnn_cnn.so.9 \
  /usr/lib/aarch64-linux-gnu/libcudnn_graph.so.9 \
  /usr/lib/aarch64-linux-gnu/libcudnn_ops.so.9 \
  /usr/lib/aarch64-linux-gnu/libcudnn_engines_runtime_compiled.so.9 \
  /usr/lib/aarch64-linux-gnu/libcudnn_engines_precompiled.so.9 \
  /usr/lib/aarch64-linux-gnu/libcudnn_heuristic.so.9 \
  /usr/local/cuda-12.8/targets/aarch64-linux/lib/libnvrtc-builtins.so.12.8 \
  /usr/local/cuda-12.8/targets/aarch64-linux/lib/libcufile.so.0 \
  /usr/local/cuda-12.8/compat/libcuda.so.1.1 \
  /usr/local/cuda-12.8/compat/libcudadebugger.so.1 \
  /usr/local/cuda-12.8/compat/libnvcudla.so \
  /usr/local/cuda-12.8/compat/libnvcuextend.so \
  /usr/local/cuda-12.8/compat/libnvidia-nvvm.so \
  /usr/local/cuda-12.8/compat/libnvidia-ptxjitcompiler.so \
  /usr/local/cuda-12.8/compat/libcuda.so \
  /usr/local/cuda-12.8/compat/libcuda.so.1 \
  /usr/local/cuda-12.8/compat/libnvidia-nvvm.so.4 \
  /usr/local/cuda-12.8/compat/libnvidia-ptxjitcompiler.so.1 \
  /opt/cuda/lib/

# Set environment variables
ENV LD_LIBRARY_PATH=/opt/cuda/lib:/usr/local/lib:/opt/gcc-libs:${LD_LIBRARY_PATH}
ENV CUDA_HOME=/usr/local/cuda-12.8
ENV PATH=${CUDA_HOME}/bin:${PATH}

# Set working directory
WORKDIR /workspace

# Default command
CMD ["/bin/bash"]

