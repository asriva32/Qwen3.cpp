#!/usr/bin/env python3
"""Regenerate the parity fixture. Not needed to build or run the tests.

    pip install torch==2.16.0 transformers==5.27.1 safetensors
    python tests/parity/generate_fixture.py
"""

import json
import struct
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.models.qwen3 import modeling_qwen3

HERE = Path(__file__).resolve().parent
CONVERT = HERE.parents[1] / "convert.py"
ROPE_THETA = 1_000_000.0
# Odd sizes leave partial tiles in the CUDA matmul (tile 16).
VOCAB = 97
PROMPT_LENGTHS = (1, 128, 129)
# 17 leaves a partial 32-token tile in the tensor-core matmul.
BF16_PROMPT_LENGTHS = (128, 129, 17)
STEPS = 6  # one prefill result plus five decode steps
PREFILL_CHUNK = 128  # kPrefillBatchSize in include/backend.h
CONTEXT = 256
# Far above twice the C++ tolerance, so a tolerated error cannot change the
# greedy token.
MIN_MARGIN = 0.06
# The BF16 reference uses prompts whose logits move at most MAX_NOISE_ERROR
# when every matmul output gets noise of twice the f32 epsilon. A value near a
# BF16 rounding midpoint can round the other way on the GPU, and on some
# prompts that alone moves a logit by 0.02.
NOISE = 2.4e-7
NOISE_SEEDS = 32
MAX_NOISE_ERROR = 2.5e-4


def match_engine_kv_precision() -> None:
    """Round K and V to BF16 before attention, as the engine's KV cache does.

    This is the only change to Transformers' math. Without it the engine differs
    from the reference by about 0.014 on this fixture, which would force a
    tolerance loose enough to hide real bugs. Remove it, and regenerate, if the
    engine ever stores its cache in f32.
    """
    attention = modeling_qwen3.eager_attention_forward

    def bf16_cache_attention(module, query, key, value, *args, **kwargs):
        return attention(
            module, query, key.bfloat16().float(), value.bfloat16().float(),
            *args, **kwargs,
        )

    modeling_qwen3.eager_attention_forward = bf16_cache_attention


@contextmanager
def bf16_prompt_inputs(model, prompt_length: int):
    """Round the inputs of every matmul except lm_head to BF16 for prompt tokens
    processed in chunks of 2+ tokens, as the CUDA backend does on sm_80+.

    Decode steps and one-token chunks stay f32. Rows are independent, so
    recomputing the whole sequence matches the engine's cached run.
    """
    def round_prompt_rows(module, args):
        x = args[0].clone()
        for start in range(0, prompt_length, PREFILL_CHUNK):
            end = min(start + PREFILL_CHUNK, prompt_length)
            if end - start > 1:
                x[:, start:end] = x[:, start:end].bfloat16().to(x.dtype)
        return (x, *args[1:])

    handles = [
        module.register_forward_pre_hook(round_prompt_rows)
        for module in model.model.modules()
        if isinstance(module, torch.nn.Linear)
    ]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def matmul_noise(model, seed: int):
    generator = torch.Generator().manual_seed(seed)

    def perturb(module, args, output):
        return output * (1 + NOISE * torch.randn(output.shape, generator=generator))

    handles = [
        module.register_forward_hook(perturb)
        for module in model.model.modules()
        if isinstance(module, torch.nn.Linear)
    ]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def logits_of(lines: list[str]) -> torch.Tensor:
    return torch.tensor([[float(value) for value in line.split()[1:]] for line in lines[2:]])


def bf16_case(model, prompt: list[int]) -> tuple[list[str], float] | None:
    with bf16_prompt_inputs(model, len(prompt)):
        lines, margin = reference_case(model, prompt)
        expected = logits_of(lines)
        for seed in range(NOISE_SEEDS):
            with matmul_noise(model, seed):
                noisy = logits_of(reference_case(model, prompt)[0])
            if noisy.shape != expected.shape or (noisy - expected).abs().max() > MAX_NOISE_ERROR:
                return None
    return lines, margin


def build_model() -> Qwen3ForCausalLM:
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=VOCAB,
        hidden_size=40,
        intermediate_size=72,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=12,
        max_position_embeddings=4096,
        rope_parameters={"rope_type": "default", "rope_theta": ROPE_THETA},
        rms_norm_eps=1e-6,
        # Large so that attention is far from uniform and position matters.
        initializer_range=0.15,
        tie_word_embeddings=True,
        bos_token_id=0,
        eos_token_id=1,
        attn_implementation="eager",
    )
    model = Qwen3ForCausalLM(config)
    with torch.no_grad():
        # Norm weights of ones would hide ordering or indexing bugs.
        for name, parameter in model.named_parameters():
            if "norm" in name:
                parameter.uniform_(0.6, 1.4)
    return model.to(torch.bfloat16)


def reference_case(model, prompt: list[int]) -> tuple[list[str], float]:
    length = len(prompt)
    sequence = list(prompt)
    lines = [f"case prompt_{length} {CONTEXT} {length} {STEPS} {VOCAB}"]
    lines.append(" ".join(map(str, prompt)))
    smallest_margin = float("inf")
    for _ in range(STEPS):
        with torch.no_grad():
            logits = model(torch.tensor([sequence]), use_cache=False).logits[0, -1]
        top = logits.topk(2).values
        smallest_margin = min(smallest_margin, float(top[0] - top[1]))
        token = int(logits.argmax())
        lines.append(f"{token} " + " ".join(f"{value:.9g}" for value in logits.tolist()))
        sequence.append(token)
    return lines, smallest_margin


def main() -> None:
    match_engine_kv_precision()
    model = build_model()
    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory)
        model.save_pretrained(source)

        config_path = source / "config.json"
        config = json.loads(config_path.read_text())
        config.pop("rope_parameters", None)
        config["rope_theta"] = ROPE_THETA
        config["rope_scaling"] = None
        config_path.write_text(json.dumps(config))

        vocabulary = {f"t{i}": i for i in range(VOCAB)}
        (source / "tokenizer.json").write_text(
            json.dumps({"model": {"vocab": vocabulary, "merges": []}})
        )

        output = HERE / "tiny.qwen3model"
        subprocess.run(
            [sys.executable, "-B", str(CONVERT), "--input", str(source),
             "--output", str(output)],
            check=True,
        )

        # Reload from disk: casting the in-memory model would round the RoPE
        # frequencies too.
        reference = Qwen3ForCausalLM.from_pretrained(
            source, dtype=torch.float32, attn_implementation="eager"
        ).eval()
        inv_freq = reference.model.rotary_emb.inv_freq
        assert inv_freq.dtype == torch.float32
        assert torch.allclose(
            inv_freq, ROPE_THETA ** (-torch.arange(0, 12, 2).float() / 12), rtol=1e-6
        )

    data = output.read_bytes()
    (size,) = struct.unpack_from("<Q", data, 12)
    assert json.loads(data[20 : 20 + size])["rope_theta"] == ROPE_THETA

    generator = torch.Generator().manual_seed(1)
    smallest_margin = float("inf")
    lines = []
    bf16_lines = []
    for length in PROMPT_LENGTHS:
        for _ in range(1000):
            prompt = torch.randint(2, VOCAB, (length,), generator=generator).tolist()
            case_lines, margin = reference_case(reference, prompt)
            if margin >= MIN_MARGIN:
                break
        else:
            raise RuntimeError(f"no prompt of length {length} has a clear margin")
        smallest_margin = min(smallest_margin, margin)
        lines += case_lines
        if length == 1:
            bf16_lines += case_lines

    # Separate prompts, so that the f32 reference above stays as it was.
    generator = torch.Generator().manual_seed(2)
    for length in BF16_PROMPT_LENGTHS:
        for _ in range(1000):
            prompt = torch.randint(2, VOCAB, (length,), generator=generator).tolist()
            case = bf16_case(reference, prompt)
            if case is not None and case[1] >= MIN_MARGIN:
                break
        else:
            raise RuntimeError(f"no BF16 prompt of length {length} is clear and stable")
        smallest_margin = min(smallest_margin, case[1])
        bf16_lines += case[0]
    (HERE / "reference_logits.txt").write_text("\n".join(lines) + "\n")
    (HERE / "reference_logits_bf16.txt").write_text("\n".join(bf16_lines) + "\n")
    print(f"smallest top-1/top-2 margin: {smallest_margin:.4f}")


if __name__ == "__main__":
    main()
