# The previously documented DigitalOcean MI300X PyTorch preinstall.
# The droplet was not running when this file was prepared; verify the image on the new host.
ARG ROCM_IMAGE=rocm/pytorch:rocm7.14_ubuntu24.04_py3.12_pytorch_release_2.12.0
FROM ${ROCM_IMAGE}
USER root
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements-rocm.txt /tmp/epikd-requirements.txt
RUN python -m pip install --no-cache-dir -r /tmp/epikd-requirements.txt \
    && python -c "import torch,numpy,pandas,scipy,sklearn,lightgbm,matplotlib; assert torch.version.hip, 'ROCm torch missing'; print('torch',torch.__version__,'HIP',torch.version.hip)"
WORKDIR /workspace/epikd
