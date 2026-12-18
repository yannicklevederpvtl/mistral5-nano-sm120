#!/usr/bin/env python3
"""Unlock Mistral 5 Nano sparse-MQA on SM120/SM121.

Against vLLM PR #75326 HEAD (post-simplify, ~b4ba5f8):

* CuTe-DSL MXFP4 experts only support sm_100/103 — SM12x must use another
  MoE backend. HummingIndexedExperts already accepts SM120
  (`has_device_capability((7, 5))`) and CLAMPED_RELU2_NO_MUL. Prefer
  `--moe-backend humming` at serve time (set in entrypoint.sh).
* Sparse MQA still gates on `capability.major in (9, 10)` — extend to 12 so
  the Triton fallback can load on consumer/workstation Blackwell.

Older PR revisions had explicit Hopper-only Humming gates in
`mistral_large5/nvidia/moe.py` / `mxfp4_routed_experts.py`; those files are
gone. This script still tries to widen any leftover sm_90 Humming gates.
Idempotent.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path


def _find_vllm_root(explicit: str | None) -> Path:
    if explicit:
        root = Path(explicit)
        if not (root / "vllm").is_dir():
            raise SystemExit(f"no vllm/ under {root}")
        return root
    try:
        import vllm  # type: ignore

        return Path(vllm.__file__).resolve().parent.parent
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"cannot locate vllm package: {exc}") from exc


def _patch_file(path: Path, replacer) -> bool:
    if not path.is_file():
        return False
    before = path.read_text()
    after = replacer(before)
    if after == before:
        return False
    path.write_text(after)
    print(f"patched {path}")
    return True


def _extend_humming_gate(text: str) -> str:
    """Legacy moe.py: open Humming for SM120 family (pre-simplify trees)."""
    if "is_device_capability_family(120)" in text and "humming" in text:
        return text
    pattern = re.compile(
        r"(moe_config\.moe_backend == [\"']auto[\"']\s*"
        r"and current_platform\.is_cuda\(\)\s*"
        r"and )current_platform\.is_device_capability\(90\)",
        re.MULTILINE,
    )
    repl = (
        r"\1(\n"
        r"                current_platform.is_device_capability(90)\n"
        r"                or current_platform.is_device_capability_family(120)\n"
        r"            )"
    )
    new, n = pattern.subn(repl, text, count=1)
    if n:
        return new
    if "moe_backend = \"humming\"" in text or "moe_backend = 'humming'" in text:
        pattern2 = re.compile(
            r"current_platform\.is_device_capability\(90\)(?!\s*\n\s*or)"
        )
        new, n = pattern2.subn(
            "(current_platform.is_device_capability(90) "
            "or current_platform.is_device_capability_family(120))",
            text,
            count=1,
        )
        if n:
            return new
    return text


def _extend_mxfp4_quant(text: str) -> str:
    """Legacy mxfp4_routed_experts.py Hopper online path."""
    pattern = re.compile(
        r"(def get_quant_method\([\s\S]*?)"
        r"if current_platform\.is_device_capability\(90\):",
        re.MULTILINE,
    )
    repl = (
        r"\1if (\n"
        r"                current_platform.is_device_capability(90)\n"
        r"                or current_platform.is_device_capability_family(120)\n"
        r"            ):"
    )
    new, n = pattern.subn(repl, text, count=1)
    if n:
        return new
    if "RoutedExperts" in text and "Mxfp4" in text:
        pattern2 = re.compile(r"if current_platform\.is_device_capability\(90\):")
        new, n = pattern2.subn(
            "if (current_platform.is_device_capability(90) "
            "or current_platform.is_device_capability_family(120)):",
            text,
            count=1,
        )
        if n:
            return new
    return text


def _extend_sparse_mqa(text: str) -> str:
    """sparse_mqa.py: allow major==12 alongside 9 and 10."""

    def repl(m: re.Match[str]) -> str:
        inner = m.group(1)
        parts = [p.strip() for p in inner.split(",") if p.strip()]
        if "12" in parts:
            return m.group(0)
        parts.append("12")
        return f"return capability.major in ({', '.join(parts)})"

    pattern = re.compile(r"return capability\.major in \(([^)]+)\)")
    new, n = pattern.subn(repl, text, count=1)
    return new if n else text


def _skip_online_in_prepare_ml5(text: str) -> str:
    """Online MXFP8 modules allocate MXFP8 params (uses_meta_device) but the
    checkpoint only has BF16 weights — prepare_ml5_weights must not treat them
    as checkpoint-MXFP8 shards that need qscale_weight pairs.
    """
    if "uses_meta_device" in text and "prepare_ml5_weights" in text:
        return text
    needle = """    mxfp8_layers: set[str] = set()
    for name, module in root.named_modules():
        if isinstance(module, LinearBase) and module.weight.dtype == MXFP8_VALUE_DTYPE:
            parent, dot, leaf = name.rpartition(".")
            shards = packed_modules_mapping.get(leaf, [leaf])
            mxfp8_layers.update(f"{parent}{dot}{shard}" for shard in shards)"""
    repl = """    mxfp8_layers: set[str] = set()
    for name, module in root.named_modules():
        if isinstance(module, LinearBase) and module.weight.dtype == MXFP8_VALUE_DTYPE:
            # Online / meta-device methods load BF16 then quantize in
            # process_weights_after_loading — they have no checkpoint qscale.
            qm = getattr(module, "quant_method", None)
            if getattr(qm, "uses_meta_device", False):
                continue
            parent, dot, leaf = name.rpartition(".")
            shards = packed_modules_mapping.get(leaf, [leaf])
            mxfp8_layers.update(f"{parent}{dot}{shard}" for shard in shards)"""
    if needle not in text:
        return text
    return text.replace(needle, repl, 1)


def _wire_online_quant_linears(text: str, kind: str) -> str:
    """PR #75326 left routed latent projs at quant_config=None.

    Online ``--quantization-config targets`` never sees those layers
    (LinearBase short-circuits to UnquantizedLinearMethod). Wire
    ``quant_config`` for routed_expert_{up,down}_proj so MXFP8 targets apply.

    Do **not** wire wqkv_gate on this PR pin: fused GDN packing + online
    requant expects a full fused BF16 tensor, but the checkpoint loads as
    incomplete shard stacks (missing ~3% elements). shisa rewrote
    prepare_ml5_weights for that path; keep wqkv_gate BF16 here.
    """
    if kind == "moe":
        # quant_config = vllm_config.quant_config is already in scope in __init__.
        out = text
        for name in ("routed_expert_down_proj", "routed_expert_up_proj"):
            needle = (
                "quant_config=None,\n"
                f'            prefix=f"{{prefix}}.{name}",'
            )
            repl = (
                "quant_config=quant_config,\n"
                f'            prefix=f"{{prefix}}.{name}",'
            )
            if needle in out:
                out = out.replace(needle, repl, 1)
        return out

    return text


def main() -> int:
    root = _find_vllm_root(sys.argv[1] if len(sys.argv) > 1 else None)
    vllm = root / "vllm"
    print(f"vllm root: {root}")

    moe_files = list(vllm.glob("**/mistral_large5/**/moe.py"))
    mxfp4_files = list(vllm.glob("**/mistral_large5/**/mxfp4*.py"))
    sparse_files = list(vllm.glob("**/mistral_large5/**/sparse_mqa.py"))
    # Online MXFP8 target wiring (moe quant_config + prepare_ml5 skip) is
    # implemented above but NOT applied by default: on this PR pin, online
    # requant leaves ~3% of elements unloaded (MXFP8 pad vs BF16 checkpoint)
    # for both wqkv_gate and routed latent projs. Needs shisa-style
    # prepare_ml5_weights. Set APPLY_ONLINE_MXFP8_WIRE=1 to experiment.

    if not sparse_files and not moe_files:
        raise SystemExit(
            "mistral_large5 sources not found — is this a NemoChonk-capable vLLM tree?"
        )

    changed = 0
    for path in moe_files:
        if _patch_file(path, _extend_humming_gate):
            changed += 1
    for path in mxfp4_files:
        if _patch_file(path, _extend_mxfp4_quant):
            changed += 1
    for path in sparse_files:
        if _patch_file(path, _extend_sparse_mqa):
            changed += 1

    apply_online = os.environ.get("APPLY_ONLINE_MXFP8_WIRE", "0") in (
        "1",
        "true",
        "yes",
    )
    if apply_online:
        model_files = list(vllm.glob("**/mistral_large5/**/model.py"))
        for path in moe_files:
            if _patch_file(path, lambda t: _wire_online_quant_linears(t, "moe")):
                changed += 1
        for path in model_files:
            if _patch_file(path, _skip_online_in_prepare_ml5):
                changed += 1

    sparse_ok = False
    for path in sparse_files:
        text = path.read_text()
        if re.search(r"capability\.major in \([^)]*\b12\b", text):
            sparse_ok = True
            break

    if sparse_files and not sparse_ok:
        raise SystemExit(
            "sparse_mqa SM120 unlock failed (capability.major missing 12). "
            "Inspect mistral_large5/nvidia/sparse_mqa.py"
        )

    print(
        f"done: {changed} file(s) modified; "
        f"sparse_mqa_sm120={sparse_ok}; "
        f"online_mxfp8_wire={apply_online}; "
        "serve with --moe-backend humming on SM12x"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
