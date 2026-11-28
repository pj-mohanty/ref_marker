"""
GPU inference utilities, ported verbatim in behaviour from Notebook 04.

``torch`` / ``transformers`` / ``bitsandbytes`` are imported lazily so the rest
of the package stays importable on a CPU-only machine.

Nothing here changes the model, the quantization, the decoding strategy or the
generation budget. The only degrees of freedom exposed are the batch size and
the device, both of which are recorded in the run configuration.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Sequence

MODEL_ID = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
MODEL_REVISION = "916b56a44061fd5cd7d6a8fb632557ed4f724f60"
THINK_END_TOKEN_ID = 151649


# ----------------------------------------------------------------------
# environment
# ----------------------------------------------------------------------


def environment_report() -> dict:
    """Record the actual hardware and software the run executed on."""
    import platform
    import sys

    report = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
    }
    try:
        import torch

        report["torch_version"] = torch.__version__
        report["cuda_available"] = bool(torch.cuda.is_available())
        report["cuda_version"] = torch.version.cuda
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            report["gpu_name"] = torch.cuda.get_device_name(0)
            report["gpu_count"] = torch.cuda.device_count()
            report["compute_capability"] = [props.major, props.minor]
            report["total_vram_bytes"] = int(props.total_memory)
            report["total_vram_gib"] = round(props.total_memory / 1024**3, 2)
            report["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
    except ImportError:
        report["torch_version"] = None

    for name in ("transformers", "accelerate", "bitsandbytes", "huggingface_hub",
                 "safetensors", "numpy", "pandas"):
        try:
            module = __import__(name)
            report[f"{name}_version"] = getattr(module, "__version__", "unknown")
        except ImportError:
            report[f"{name}_version"] = None
    return report


def check_environment(report: dict) -> list[str]:
    """Return a list of human-readable blockers; empty means good to go."""
    problems = []
    if not report.get("cuda_available"):
        problems.append("CUDA is not available")
    if report.get("bitsandbytes_version") is None:
        problems.append("bitsandbytes is not installed (NF4 quantization requires it)")
    if report.get("transformers_version") is None:
        problems.append("transformers is not installed")
    vram = report.get("total_vram_gib") or 0
    if vram and vram < 20:
        problems.append(
            f"only {vram} GiB of VRAM detected; the H100 plan assumes ~80 GiB"
        )
    return problems


# ----------------------------------------------------------------------
# model loading
# ----------------------------------------------------------------------


def build_quantization_config():
    """
    The frozen quantization recipe: NF4, FP16 compute, double quant disabled.

    These values are read back out of the saved config and compared against the
    T4 run, so any divergence shows up in the run manifest instead of being
    silently absorbed.
    """
    import torch
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=False,
        bnb_4bit_compute_dtype=torch.float16,
    )


def load_tokenizer(model_id: str = MODEL_ID, revision: str = MODEL_REVISION):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return tokenizer


def load_model(model_id: str = MODEL_ID, revision: str = MODEL_REVISION):
    """
    Load the pinned model with the frozen quantization recipe.

    ``dtype`` replaced ``torch_dtype`` in Transformers 4.56/4.57. The pinned
    version accepts ``dtype``, but the fallback costs nothing and means a
    version drift on the RunPod image fails at the assertion in the notebook
    rather than part-way through a paid session.
    """
    import torch
    from transformers import AutoModelForCausalLM

    kwargs = dict(
        revision=revision,
        quantization_config=build_quantization_config(),
        attn_implementation="sdpa",
        device_map={"": 0},
        low_cpu_mem_usage=True,
    )
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.float16, **kwargs
        )
    except TypeError:
        # Older Transformers: same value, former keyword name.
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.float16, **kwargs
        )
    model.eval()
    return model


# Declared dependency constraints, checked against the installed environment
# before any GPU work. Sourced from each package's own metadata.
DEPENDENCY_CONSTRAINTS = {
    "transformers": {"pinned": "4.57.6", "requires": {"torch": ">=2.2"}},
    "accelerate": {"pinned": "1.12.0", "requires": {"torch": ">=2.0.0"}},
    "bitsandbytes": {"pinned": "0.48.2", "requires": {}},
    "huggingface_hub": {"pinned": "0.36.2", "requires": {}},
    "safetensors": {"pinned": "0.6.2", "requires": {}},
}


def _version_tuple(v: str) -> tuple:
    parts = []
    for chunk in str(v).split("+")[0].split("."):
        digits = "".join(c for c in chunk if c.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts[:3])


def check_dependency_compatibility(report: dict) -> dict:
    """
    Check installed versions against the pinned set and their torch minimums.

    Returns a dict with ``ok``, plus ``mismatches`` (installed version differs
    from the pin -- a declared deviation, not necessarily fatal) and
    ``violations`` (a declared minimum is not satisfied -- fatal).
    """
    torch_version = report.get("torch_version")
    out = {
        "torch_version": torch_version,
        "cuda_version": report.get("cuda_version"),
        "checks": [],
        "mismatches": [],
        "violations": [],
    }
    for name, spec in DEPENDENCY_CONSTRAINTS.items():
        installed = report.get(f"{name}_version")
        entry = {"package": name, "pinned": spec["pinned"], "installed": installed}
        if installed is None:
            out["violations"].append(f"{name} is not installed")
            entry["status"] = "missing"
        else:
            entry["status"] = "pinned" if installed == spec["pinned"] else "drifted"
            if installed != spec["pinned"]:
                out["mismatches"].append(
                    f"{name}: pinned {spec['pinned']}, installed {installed}"
                )
            minimum = spec["requires"].get("torch")
            if minimum and torch_version:
                need = _version_tuple(minimum.lstrip(">="))
                have = _version_tuple(torch_version)
                entry["torch_requirement"] = f"torch{minimum}"
                entry["torch_requirement_met"] = have >= need
                if have < need:
                    out["violations"].append(
                        f"{name} requires torch{minimum}, found {torch_version}"
                    )
        out["checks"].append(entry)
    out["ok"] = not out["violations"]
    return out


def model_report(model) -> dict:
    cfg = model.config
    return {
        "model_id": getattr(cfg, "_name_or_path", MODEL_ID),
        "loaded_in_4bit": bool(getattr(model, "is_loaded_in_4bit", False)),
        "loaded_in_8bit": bool(getattr(model, "is_loaded_in_8bit", False)),
        "training_mode": bool(model.training),
        "attention_implementation": getattr(cfg, "_attn_implementation", None),
        "vocab_size": int(cfg.vocab_size),
        "max_position_embeddings": int(cfg.max_position_embeddings),
        "quantization_config": (
            model.config.quantization_config.to_dict()
            if hasattr(cfg, "quantization_config")
            and hasattr(cfg.quantization_config, "to_dict")
            else None
        ),
    }


# ----------------------------------------------------------------------
# batching and generation
# ----------------------------------------------------------------------


def prepare_batch(sequences: Sequence[Sequence[int]], pad_token_id: int, device):
    """
    Left-pad a batch and build the matching attention mask and position ids.

    This is byte-for-byte the behaviour of Notebook 04's ``prepare_final_batch``:
    left padding so the final position of every row is a real token, an
    attention mask that hides the pad, and position ids built from the mask's
    cumulative sum with pad positions pinned to 0.
    """
    import torch

    sequences = [list(map(int, ids)) for ids in sequences]
    if not sequences:
        raise ValueError("empty batch")
    if any(len(ids) == 0 for ids in sequences):
        raise ValueError("empty sequence in batch")

    max_length = max(len(ids) for ids in sequences)
    padded, masks = [], []
    for ids in sequences:
        pad = max_length - len(ids)
        padded.append([pad_token_id] * pad + ids)
        masks.append([0] * pad + [1] * len(ids))

    input_ids = torch.tensor(padded, dtype=torch.long, device=device)
    attention_mask = torch.tensor(masks, dtype=torch.long, device=device)
    position_ids = attention_mask.long().cumsum(dim=-1) - 1
    position_ids.masked_fill_(attention_mask == 0, 0)

    for i, ids in enumerate(sequences):
        if input_ids[i][attention_mask[i].bool()].cpu().tolist() != ids:
            raise AssertionError("padding corrupted a sequence")

    return input_ids, attention_mask, position_ids


@dataclass
class GenerationConfig:
    """The frozen generation contract. Changing any of this invalidates the run."""

    max_new_tokens: int = 2048
    do_sample: bool = False
    num_beams: int = 1
    use_cache: bool = True
    stop_on_eos: bool = True
    stop_on_think_end: bool = False
    padding_side: str = "left"
    batch_size: int = 8

    def to_dict(self) -> dict:
        return {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.do_sample,
            "num_beams": self.num_beams,
            "use_cache": self.use_cache,
            "stop_on_eos": self.stop_on_eos,
            "stop_on_think_end": self.stop_on_think_end,
            "padding_side": self.padding_side,
            "batch_size": self.batch_size,
            "decoding": "greedy",
        }


def generate_batch(model, tokenizer, records: Sequence[dict], config: GenerationConfig):
    """
    Generate continuations for one batch.

    Returns ``(results, batch_metrics)``. ``results`` carries the raw token ids,
    the decoded text, and explicit EOS / reasoning-closure / truncation
    bookkeeping, exactly as Notebook 04 recorded them.
    """
    import torch

    device = next(model.parameters()).device
    eos_id = int(tokenizer.eos_token_id)
    pad_id = int(tokenizer.pad_token_id)

    sequences = [row["input_ids"] for row in records]
    input_ids, attention_mask, _ = prepare_batch(sequences, pad_id, device)
    padded_input_length = int(input_ids.shape[1])

    limit = int(model.config.max_position_embeddings)
    if padded_input_length + config.max_new_tokens > limit:
        raise AssertionError(
            f"batch would exceed the context window: "
            f"{padded_input_length} + {config.max_new_tokens} > {limit}"
        )

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()

    with torch.inference_mode():
        generated = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=config.max_new_tokens,
            do_sample=config.do_sample,
            num_beams=config.num_beams,
            use_cache=config.use_cache,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
            return_dict_in_generate=False,
        )

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    produced = generated[:, padded_input_length:].detach().cpu().tolist()

    results = []
    for row, ids in zip(records, produced):
        # PAD and EOS share a token id, so keep only through the first EOS.
        if eos_id in ids:
            ids = ids[: ids.index(eos_id) + 1]
            eos_reached = True
        else:
            eos_reached = False

        think_end_position = (
            ids.index(THINK_END_TOKEN_ID) if THINK_END_TOKEN_ID in ids else None
        )
        n = len(ids)
        truncated = n >= config.max_new_tokens and not eos_reached
        if not 0 < n <= config.max_new_tokens:
            raise AssertionError(f"implausible generated length {n}")

        results.append(
            {
                "generated_token_ids": ids,
                "raw_continuation": tokenizer.decode(
                    ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
                ),
                "input_token_count": len(row["input_ids"]),
                "generated_token_count": n,
                "max_new_tokens": config.max_new_tokens,
                "eos_reached": eos_reached,
                "think_end_reached": think_end_position is not None,
                "think_end_position": think_end_position,
                "truncated": truncated,
                "batch_size": len(records),
                "batch_runtime_seconds": elapsed,
            }
        )

    metrics = {
        "runtime_seconds": elapsed,
        "total_generated_tokens": sum(r["generated_token_count"] for r in results),
        **memory_metrics(
            torch.cuda.max_memory_allocated(),
            torch.cuda.max_memory_reserved(),
            cache_emptied_before_batch=False,
        ),
        "padded_input_length": padded_input_length,
        "batch_size": len(records),
    }
    metrics["aggregate_tokens_per_second"] = (
        metrics["total_generated_tokens"] / elapsed if elapsed > 0 else 0.0
    )

    del generated, input_ids, attention_mask
    return results, metrics


def free_cuda_memory() -> None:
    import gc

    gc.collect()
    try:
        import torch

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


@dataclass
class BenchmarkResult:
    batch_size: int
    padded_input_length: int
    max_new_tokens: int
    runtime_seconds: float
    tokens_per_second: float
    peak_reserved_gib: float
    peak_allocated_gib: float
    ok: bool = True
    error: str = ""
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "batch_size": self.batch_size,
            "padded_input_length": self.padded_input_length,
            "max_new_tokens": self.max_new_tokens,
            "runtime_seconds": round(self.runtime_seconds, 3),
            "tokens_per_second": round(self.tokens_per_second, 2),
            "peak_reserved_gib": round(self.peak_reserved_gib, 3),
            "peak_allocated_gib": round(self.peak_allocated_gib, 3),
            "ok": self.ok,
            "error": self.error,
            **self.extra,
        }


def benchmark_batch_size(
    model,
    tokenizer,
    records: Sequence[dict],
    batch_size: int,
    probe_new_tokens: int = 128,
) -> BenchmarkResult:
    """
    Time one short generation at a candidate batch size.

    The probe deliberately uses the *longest* prompts available and a short
    token budget: peak memory is dominated by the KV cache, which scales with
    (batch x padded input + generated), so a short probe at the worst padded
    length is the cheapest honest signal. Probe output is never saved as
    experimental data.
    """
    free_cuda_memory()
    batch = list(records[:batch_size])
    if len(batch) < batch_size:
        raise ValueError(f"need {batch_size} records, got {len(batch)}")
    cfg = GenerationConfig(max_new_tokens=probe_new_tokens, batch_size=batch_size)
    try:
        results, metrics = generate_batch(model, tokenizer, batch, cfg)
    except Exception as e:  # out of memory or anything else
        free_cuda_memory()
        return BenchmarkResult(
            batch_size=batch_size,
            padded_input_length=max(len(r["input_ids"]) for r in batch),
            max_new_tokens=probe_new_tokens,
            runtime_seconds=float("nan"),
            tokens_per_second=0.0,
            peak_reserved_gib=float("nan"),
            peak_allocated_gib=float("nan"),
            ok=False,
            error=f"{type(e).__name__}: {e}",
        )
    out = BenchmarkResult(
        batch_size=batch_size,
        padded_input_length=metrics["padded_input_length"],
        max_new_tokens=probe_new_tokens,
        runtime_seconds=metrics["runtime_seconds"],
        tokens_per_second=metrics["aggregate_tokens_per_second"],
        peak_reserved_gib=metrics["peak_reserved_gib"],
        peak_allocated_gib=metrics["peak_allocated_gib"],
    )
    free_cuda_memory()
    return out


def memory_metrics(
    peak_allocated_bytes: int,
    peak_reserved_bytes: int,
    *,
    cache_emptied_before_batch: bool,
) -> dict:
    """
    Build the memory block of a batch's metrics, labelled with what it means.

    ``peak_allocated_gib`` is what the computation actually required.
    ``peak_reserved_gib`` is what PyTorch's caching allocator had claimed from
    the driver, and it is **not** a per-batch measurement unless the cache was
    emptied first: ``torch.cuda.reset_peak_memory_stats()`` rebases the peak
    counters to the currently reserved pool, not to zero, so a batch inherits
    every block the previous batch left cached.

    In the H100 run this was not understood at the time. Reserved memory rose
    monotonically from 12.9 GiB to 69.8 GiB and then stayed there, with the
    final batch -- half the batch size, 13.6 GiB allocated -- reporting
    bit-for-bit the same 69.833984375 GiB as the batch before it. Allocated
    memory never exceeded 20.81 GiB, about 26% of the card.

    ``memory_decision_metric`` names the field that a safety check should
    actually compare against a VRAM budget.
    """
    return {
        "peak_allocated_gib": peak_allocated_bytes / 1024**3,
        "peak_reserved_gib": peak_reserved_bytes / 1024**3,
        "peak_reserved_is_cumulative": not cache_emptied_before_batch,
        "memory_decision_metric": "peak_allocated_gib",
    }


def project_full_budget_memory(
    result: BenchmarkResult,
    full_new_tokens: int,
    worst_padded_input: int,
    *,
    baseline_gib: float | None = None,
) -> float:
    """
    Extrapolate peak memory from a short probe to the full generation budget.

    With ``baseline_gib`` -- memory already resident after the model is loaded
    and before any generation -- only the part that actually grows is scaled::

        baseline + (peak_allocated - baseline) * (full_total / probe_total)

    The KV cache grows linearly in total sequence length; model weights and
    fixed allocator overhead do not. Scaling the whole peak inflates the fixed
    part, which is what the original formula did: it scaled the probe's total
    *reserved* figure, most of which was weights, and still underestimated the
    observed number because it modelled no cross-batch allocator accumulation
    at all.

    Without ``baseline_gib`` the legacy whole-peak-reserved scaling is used, so
    existing callers keep their previous behaviour. Either way this is an
    estimate from a short probe, not a measurement at the full budget.
    """
    probe_total = result.padded_input_length + result.max_new_tokens
    full_total = worst_padded_input + full_new_tokens
    if probe_total <= 0:
        return float("nan")
    ratio = full_total / probe_total
    if baseline_gib is None:
        return result.peak_reserved_gib * ratio
    growing = max(result.peak_allocated_gib - baseline_gib, 0.0)
    return baseline_gib + growing * ratio
