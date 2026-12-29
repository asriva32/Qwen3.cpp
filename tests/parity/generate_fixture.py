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
# 17 leaves a partial 32-token tile in the tensor-core matmul; 530 takes two
# prompt chunks, the second attending across 512 cached tokens.
BF16_PROMPT_LENGTHS = (129, 17, 530)
# Candidates are drawn in this order, so 128 keeps the later prompts unchanged.
BF16_DRAWN_LENGTHS = (128, 129, 17, 530)
# Chosen by the stricter search in the README, which this script does not run.
BF16_PINNED = {530: 193}
STEPS = 6  # one prefill result plus five decode steps
BF16_PROMPT_CHUNK = 512  # CudaBackend::PromptChunk() with tensor cores
ATTENTION_TILE = 64  # keys per step of the tensor-core prompt attention
CONTEXT = 256
# Far above twice the C++ tolerance, so a tolerated error cannot change the
# greedy token.
MIN_MARGIN = 0.06
# A value near a BF16 rounding midpoint can round the other way on the GPU, and
# on some prompts that alone moves a logit by 0.02. The BF16 reference uses
# prompts whose logits move at most MAX_NOISE_ERROR (half the C++ tolerance)
# when every sum runs in another f32 order, in each of NOISE_SEEDS orders. Of
# the first CANDIDATES prompts that do, it takes the one that moves least when
# every matmul output and attention score is instead scaled by 1 + NOISE * N(0, 1);
# prompt_17 must stay within MAX_NOISE_ERROR there too.
NOISE = 2.4e-7
NOISE_SEEDS = 32
MAX_NOISE_ERROR = 2.5e-4
CANDIDATES = 300

# Query rows of multi-token prompt chunks while a BF16 reference runs, and the
# generators of the noise trial that is running.
prompt_rows: list[range] = []
order_noise: list[torch.Generator] = []
score_noise: list[torch.Generator] = []


def prompt_attention(query, key, value, scaling, rows: range) -> torch.Tensor:
    """The tensor-core prompt attention for the given query rows: the query is
    rounded to BF16, keys are taken in tiles of 64 with a running f32 maximum and
    sum, and each tile's weights exp(score - running maximum) are rounded to BF16
    before they multiply V. Returns (batch, heads, rows, head_dim).
    """
    q = query[:, :, rows.start : rows.stop].bfloat16().float()
    if order_noise:
        order = torch.randperm(q.shape[-1], generator=order_noise[0])
        q, key = q[..., order], key[..., order]
    scores = torch.matmul(q, key.transpose(2, 3)) * scaling
    if score_noise:
        scores = scores * (1 + NOISE * torch.randn(scores.shape, generator=score_noise[0]))
    positions = torch.arange(key.shape[2])
    visible = positions[None, :] <= torch.arange(rows.start, rows.stop)[:, None]
    scores = scores.masked_fill(~visible, float("-inf"))
    shape = scores.shape[:-1]
    maximum = torch.full(shape, float("-inf"))
    total = torch.zeros(shape)
    output = torch.zeros(*shape, value.shape[-1])
    for base in range(0, rows.stop, ATTENTION_TILE):
        tile = scores[..., base : base + ATTENTION_TILE]
        following = torch.maximum(maximum, tile.amax(-1))
        factor = torch.exp(maximum - following)
        weights = torch.exp(tile - following[..., None])
        values = value[:, :, base : base + ATTENTION_TILE]
        if order_noise:
            order = torch.randperm(weights.shape[-1], generator=order_noise[0])
            weights, values = weights[..., order], values[..., order, :]
        total = total * factor + weights.sum(-1)
        output = output * factor[..., None] + torch.matmul(weights.bfloat16().float(), values)
        maximum = following
    return output / total[..., None]


def match_engine_kv_precision() -> None:
    """Round K and V to BF16 before attention, as the engine's KV cache does.

    This is the only change to Transformers' math. Without it the engine differs
    from the reference by about 0.014 on this fixture, which would force a
    tolerance loose enough to hide real bugs. Remove it, and regenerate, if the
    engine ever stores its cache in f32.
    """
    attention = modeling_qwen3.eager_attention_forward

    def bf16_cache_attention(module, query, key, value, attention_mask, scaling, *args, **kwargs):
        key = key.bfloat16().float()
        value = value.bfloat16().float()
        output, weights = attention(
            module, query, key, value, attention_mask, scaling, *args, **kwargs,
        )
        if prompt_rows:
            key = modeling_qwen3.repeat_kv(key, module.num_key_value_groups)
            value = modeling_qwen3.repeat_kv(value, module.num_key_value_groups)
            output = output.clone()
            for rows in prompt_rows:
                output[:, rows.start : rows.stop] = prompt_attention(
                    query, key, value, scaling, rows
                ).transpose(1, 2)
        return output, weights

    modeling_qwen3.eager_attention_forward = bf16_cache_attention


@contextmanager
def bf16_prompt_inputs(model, prompt_length: int):
    """Round the inputs of every matmul except lm_head to BF16, and use the
    tensor-core prompt attention, for prompt tokens processed in chunks of 2+
    tokens, as the CUDA backend does on sm_80+.

    Decode steps and one-token chunks stay f32. Rows are independent, so
    recomputing the whole sequence matches the engine's cached run.
    """
    chunks = [
        range(start, min(start + BF16_PROMPT_CHUNK, prompt_length))
        for start in range(0, prompt_length, BF16_PROMPT_CHUNK)
    ]
    chunks = [rows for rows in chunks if len(rows) > 1]

    def round_prompt_rows(module, args):
        x = args[0].clone()
        for rows in chunks:
            x[:, rows.start : rows.stop] = x[:, rows.start : rows.stop].bfloat16().to(x.dtype)
        return (x, *args[1:])

    handles = [
        module.register_forward_pre_hook(round_prompt_rows)
        for module in model.model.modules()
        if isinstance(module, torch.nn.Linear)
    ]
    prompt_rows[:] = chunks
    try:
        yield
    finally:
        prompt_rows.clear()
        for handle in handles:
            handle.remove()


@contextmanager
def summation_order(model, seed: int):
    generator = torch.Generator().manual_seed(seed)

    def reorder(module, args, output):
        order = torch.randperm(args[0].shape[-1], generator=generator)
        return torch.nn.functional.linear(args[0][..., order], module.weight[:, order])

    handles = [
        module.register_forward_hook(reorder)
        for module in model.model.modules()
        if isinstance(module, torch.nn.Linear)
    ]
    order_noise[:] = [generator]
    try:
        yield
    finally:
        order_noise.clear()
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
    score_noise[:] = [generator]
    try:
        yield
    finally:
        score_noise.clear()
        for handle in handles:
            handle.remove()


def logits_of(lines: list[str]) -> torch.Tensor:
    return torch.tensor([[float(value) for value in line.split()[1:]] for line in lines[2:]])


def noise_error(model, prompt, expected, noise, limit: float) -> float:
    """The largest logit change over NOISE_SEEDS trials, or the first one above limit."""
    worst = 0.0
    for seed in range(NOISE_SEEDS):
        with noise(model, seed):
            noisy = logits_of(reference_case(model, prompt)[0])
        if noisy.shape != expected.shape:
            return float("inf")
        worst = max(worst, float((noisy - expected).abs().max()))
        if worst > limit:
            break
    return worst


def bf16_case(model, prompt: list[int], best: float):
    """(lines, margin, order error, scale error) for a prompt that qualifies and
    moves less than best under scaled noise, else None."""
    with bf16_prompt_inputs(model, len(prompt)):
        lines, margin = reference_case(model, prompt)
        if margin < MIN_MARGIN:
            return None
        expected = logits_of(lines)
        order = noise_error(model, prompt, expected, summation_order, MAX_NOISE_ERROR)
        if order > MAX_NOISE_ERROR:
            return None
        limit = min(best, MAX_NOISE_ERROR) if len(prompt) == 17 else best
        scaled = noise_error(model, prompt, expected, matmul_noise, limit)
        if scaled > limit or scaled == best:
            return None
    return lines, margin, order, scaled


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
    context = max(CONTEXT, length + STEPS)
    lines = [f"case prompt_{length} {context} {length} {STEPS} {VOCAB}"]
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
    for length in BF16_DRAWN_LENGTHS:
        prompts = [torch.randint(2, VOCAB, (length,), generator=generator).tolist()
                   for _ in range(CANDIDATES)]
        if length not in BF16_PROMPT_LENGTHS:
            continue
        chosen, index = None, 0
        for candidate, prompt in enumerate(prompts, 1):
            if BF16_PINNED.get(length, candidate) != candidate:
                continue
            case = bf16_case(reference, prompt, chosen[3] if chosen else float("inf"))
            if case is not None:
                chosen, index = case, candidate
        if chosen is None:
            raise RuntimeError(f"no BF16 prompt of length {length} is clear and stable")
        print(
            f"prompt_{length}: candidate {index}, margin {chosen[1]:.4f}, "
            f"order error {chosen[2]:.3g}, scaled-noise error {chosen[3]:.3g}"
        )
        smallest_margin = min(smallest_margin, chosen[1])
        bf16_lines += chosen[0]
    (HERE / "reference_logits.txt").write_text("\n".join(lines) + "\n")
    (HERE / "reference_logits_bf16.txt").write_text("\n".join(bf16_lines) + "\n")
    print(f"smallest top-1/top-2 margin: {smallest_margin:.4f}")


if __name__ == "__main__":
    main()
