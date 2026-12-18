# Mistral 5 Nano (NemoChonk) for RTX PRO 6000 Blackwell (sm_120).
# Builds vLLM from PR #75326 and applies the Humming SM120 routing patch.
#
#   docker build -t mistral5-nano-sm120 \
#     --build-arg VLLM_REF=<sha-or-pull/75326/head> \
#     -f Dockerfile .
#
# First build compiles CUDA extensions for arch 12.0 — expect 30-90+ minutes.
# For GB10 / SM121: --build-arg TORCH_CUDA_ARCH_LIST=12.1
ARG CUDA_IMAGE=nvcr.io/nvidia/pytorch:25.11-py3
FROM ${CUDA_IMAGE}

# Pin to a known PR #75326 merge tip (update when landing upstream).
ARG VLLM_REF=b4ba5f85324f7a54149b031723a347f2f3c0199f
ARG TORCH_CUDA_ARCH_LIST=12.0
ENV TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST}
ENV PIP_DISABLE_PIP_VERSION_CHECK=1
ENV DEBIAN_FRONTEND=noninteractive

WORKDIR /opt

RUN apt-get update && apt-get install -y --no-install-recommends \
      git git-lfs ca-certificates curl build-essential \
    && rm -rf /var/lib/apt/lists/*

# mistral_common prerelease required by NemoChonk tokenizer / parsers
RUN pip install -U pip setuptools wheel \
 && pip install 'mistral-common>=2.0.0rc1' 'humming-kernels>=0.1.21' \
      'flashinfer-python>=0.7.6' || \
    pip install 'mistral-common>=1.8.0' 'flashinfer-python'

RUN git clone --filter=blob:none https://github.com/vllm-project/vllm.git /opt/vllm \
 && cd /opt/vllm \
 && (git fetch --depth 1 origin "${VLLM_REF}" \
     || git fetch --depth 1 origin "refs/pull/75326/head") \
 && git checkout FETCH_HEAD \
 && git rev-parse HEAD > /opt/VLLM_SHA.txt \
 && cat /opt/VLLM_SHA.txt

COPY apply_sm120_humming.py /opt/apply_sm120_humming.py
RUN python3 /opt/apply_sm120_humming.py /opt/vllm

# Source install; sm_120 kernels. Prefer editable so the patch stays visible.
# vLLM setup.py imports setuptools_rust / setuptools_scm at metadata time
# (--no-build-isolation). Reinstall build deps AFTER requirements so they are
# not clobbered by transitive pins.
WORKDIR /opt/vllm
# deep_jit (deep_gemm) needs elfutils/libdwfl.h
RUN apt-get update && apt-get install -y --no-install-recommends libdw-dev \
 && rm -rf /var/lib/apt/lists/*

RUN pip install -r requirements/common.txt \
 && (pip install -r requirements/cuda.txt || true) \
 && pip install -U 'pip' 'setuptools>=78.1.1,<81.0.0' 'setuptools-rust>=1.9.0,<1.14' \
      'setuptools-scm>=8' 'wheel' 'ninja' \
 && pip install -e . --no-build-isolation

COPY entrypoint.sh /opt/entrypoint.sh
RUN chmod +x /opt/entrypoint.sh

LABEL mistral5.sm120=humming \
      mistral5.model=NemoChonk-Nano-95B-A7B-Preview

EXPOSE 8001
ENTRYPOINT ["/opt/entrypoint.sh"]
