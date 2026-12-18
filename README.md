# Mistral 5 Nano on SM120 (RTX PRO 6000 Blackwell)

Thin **recipe** (not a vLLM fork) to serve
[`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
on **consumer / workstation Blackwell SM120** (e.g. RTX PRO 6000 96 GB).

Official Mistral / vLLM paths target SM90 and SM100/SM103. On SM12x the CuTe-DSL
MXFP4 MoE kernels are unavailable; this recipe routes experts through **Humming**
and unlocks **Triton sparse-MQA** for compute capability major 12.

Verified on **1× RTX PRO 6000 Blackwell (96 GB, `sm_120`)**, TP=1,
tools + vision + reasoning + MTP.

> For peak SM120 decode (~200+ tok/s), see community forks such as
> [shisa-ai/Mistral5-NemoChonk-Preview](https://github.com/shisa-ai/Mistral5-NemoChonk-Preview).
> This repo prioritizes a **correct, reproducible bring-up** with OpenAI tools.

## Why this path

| Approach | Tools | Official MXFP4 | SM120 |
|---|---|---|---|
| Stock Mistral / vLLM NemoChonk | yes | yes | ❌ CuTe MoE / MQA gates |
| This recipe (Humming + patch) | **yes** | **yes** | **yes** |
| Speed-tuned forks (e.g. shisa) | yes | yes | yes (+ extra quant/kernels) |

Related upstream: [vLLM #75326](https://github.com/vllm-project/vllm/pull/75326),
[Mistral PR #7](https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/7),
[issue #14](https://github.com/mistral/Mistral5-NemoChonk-Preview/issues/14).

## Requirements

- NVIDIA GPU with **SM120** (or SM121 with `TORCH_CUDA_ARCH_LIST=12.1` — see GB10 notes)
- ~96 GB VRAM for Nano at useful context (weights ~59 GiB)
- Docker + NVIDIA Container Toolkit
- Hugging Face token with access to the Mistral 5 Ecosystem weights
- Host disk: ~80 GB+ for weights, plus image build space

## Quick start

```bash
git clone git@github.com:yannicklevederpvtl/mistral5-nano-sm120.git
cd mistral5-nano-sm120

# 1) Weights (~59 GiB)
export HF_TOKEN=hf_...
export MODEL_DIR=/path/to/NemoChonk-Nano-95B-A7B-Preview
./scripts/download-weights.sh

# 2) Image (first build: 30–90+ minutes — compiles CUDA extensions)
./scripts/build-image.sh

# 3) Serve
export MODEL_DIR=/path/to/NemoChonk-Nano-95B-A7B-Preview
./scripts/start.sh --wait
```

OpenAI base URL: `http://127.0.0.1:8001/v1`  
Served model id: `mistral-5-nano`

```bash
curl -sS http://127.0.0.1:8001/v1/chat/completions \
  -H "Authorization: Bearer $(cat ~/.mistral5_nano_api_key)" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mistral-5-nano",
    "messages": [{"role":"user","content":"Reply with the word ready."}],
    "max_tokens": 32,
    "temperature": 1.0,
    "top_p": 1.0,
    "extra_body": {"min_p": 0.005, "reasoning_effort": "low"}
  }'
```

Stop: `./scripts/stop.sh`

## Default serve flags

| Knob | Default | Notes |
|---|---|---|
| `--moe-backend` | `humming` | Required on SM12x |
| `--linear-backend` | `humming` | Measured win vs default on PRO 6000 |
| MTP `num_speculative_tokens` | `1` | A/B: 1 ≈ 2 on code; 1 often better prose/accept rate |
| `max_model_len` | `262144` | Set `MAX_MODEL_LEN=1048576` for 1M (more KV pressure) |
| Tools / reasoning / vision | on | mistral parsers + auto tool choice |

Env overrides: `SPEC_TOKENS`, `MAX_MODEL_LEN`, `GPU`, `GPU_MEMORY_UTILIZATION`,
`LINEAR_BACKEND`, `SERVED_MODEL_NAME`, `PORT`, `API_KEY_FILE`.

## Measured (1× RTX PRO 6000 Blackwell, this recipe)

Numbers below were measured at a **~300 W** power limit (Max-Q-class envelope)
on 1× RTX PRO 6000 Blackwell. Higher TDP SKUs may run faster.

Defaults under test unless noted: Humming MoE + `linear_backend=humming`, MTP-1,
`max_model_len=262144`, `reasoning_effort=low`.

### Single-stream

~400 completion tokens (wall-clock / usage):

| Config | Code tok/s | Prose tok/s |
|---|---:|---:|
| Early Humming MoE, MTP-3 | ~106 | ~87 |
| + `linear_backend=humming`, MTP-2 | ~154 | ~118 |
| Same + MTP-1 | ~148 | ~131 |

### Concurrent decode (batching)

Short prompt (~100 tokens in), `max_tokens=256`, **warm** second pass at each
concurrency (first pass discarded — Triton/graph JIT). **Aggregate** = total
completion tokens ÷ wall (whole box). Per-stream is each client’s own rate.

| Concurrency | Aggregate tok/s | Per-stream tok/s | p50 latency |
|---:|---:|---|---:|
| C1 | ~158 | ~158 | ~1.6 s |
| C2 | ~280 | ~140–142 | ~1.8 s |
| C4 | ~483 | ~121–126 | ~2.1 s |
| C8 | ~829 | ~104–111 | ~2.4 s |

Scales cleanly through C8 on this profile (no concurrency cliff).

Post-READY warm: tiny ping **~2.8 s → ~0.08 s** after a one-shot completion
(wired into `./scripts/start.sh --wait`).

Expect **TTFT** to feel slower than multi-GPU denser stacks: hybrid GDP +
sparse MQA + MoE prefill on one card with Triton/Humming, not SM100 CuTe.

## What this does *not* do

- **Online MXFP8** on `lm_head` / `wqkv_gate` / routed latent projs — config
  targets alone are not enough on the pinned PR tip; weight padding / loader
  gaps need shisa-style `prepare_ml5_weights` work. Left off by default
  (`ONLINE_MXFP8=0`). Experimental hooks exist behind `APPLY_ONLINE_MXFP8_WIRE=1`
  in the applicator — do not enable for production.
- **FlashInfer autotune** — skipped; hot path is Humming + Triton sparse-MQA.
- **GB10 / SM121 peak tuning** — same Humming bring-up applies with
  `TORCH_CUDA_ARCH_LIST=12.1` and an aarch64-capable base image; expect lower
  tok/s than PRO 6000. Prefer Spark-specific recipes for max speed.

## Build notes

- Pin: vLLM commit `b4ba5f85324f…` (PR [#75326](https://github.com/vllm-project/vllm/pull/75326)).
- Install **`libdw-dev`** before `pip install -e .` (`deep_gemm` / deep_jit needs
  `elfutils/libdwfl.h`).
- First editable build compiles many CUDA extensions — long and CPU-heavy.
- `apply_sm120_humming.py` extends sparse-MQA `capability.major` with `12` and
  widens legacy Humming gates if present. Re-run at container start.

## License

- **This repository** (scripts, Dockerfile, docs): Apache-2.0.
- **Weights**: Mistral 5 Ecosystem Open-Weight License (Hub gate; orgs over
  revenue threshold need a separate Mistral agreement).
- **vLLM**: Apache-2.0 (upstream).

## Acknowledgements

Builds on Mistral’s NemoChonk work, vLLM PR #75326, and community SM12x
discussion (PR #7 / issue #14). Speed-oriented SM120 work by shisa-ai and
others is complementary, not replaced by this recipe.
