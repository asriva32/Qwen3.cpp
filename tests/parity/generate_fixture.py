#!/usr/bin/env python3
"""Regenerate the parity fixture. Not needed to build or run the tests.

    pip install torch==2.16.0 transformers==5.27.1 safetensors
    python tests/parity/generate_fixture.py
    cmake --build BUILD_DIR --target qwen3_parity_tests
    BUILD_DIR/qwen3_parity_tests record-wraparound tests/parity

The last command re-records the wraparound characterization from the current
CPU engine; only do that when a change in that behavior is intended.
"""

import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.models.qwen3 import modeling_qwen3

HERE = Path(__file__).resolve().parent
CONVERT = HERE.parents[1] / "convert.py"
ROPE_THETA = 1_000_000.0
# Odd sizes on purpose: they leave partial tiles in the CUDA matmul (tile 16).
VOCAB = 97
# Prompt lengths around the prefill batch size of 128.
PROMPT_LENGTHS = (1, 128, 129)
STEPS = 6  # one prefill result plus five decode steps
CONTEXT = 256
# Far above twice the C++ test's tolerance, so a within-tolerance error cannot
# change the greedy token. Prompts with a closer top-1/top-2 pair are redrawn.
MIN_MARGIN = 0.06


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
        # Larger than usual so attention is far from uniform and position matters.
        initializer_range=0.15,
        tie_word_embeddings=True,
        bos_token_id=0,
        eos_token_id=1,
        attn_implementation="eager",
    )
    model = Qwen3ForCausalLM(config)
    with torch.no_grad():
        # Norm weights default to ones, which would hide ordering or indexing bugs.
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

        # convert.py reads a flat rope_theta, as in the published Qwen3 configs.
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

        # Reference: the same BF16-rounded weights, computed in f32. Reload from
        # disk: casting the in-memory model would round the RoPE frequencies too.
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
    (HERE / "reference_logits.txt").write_text("\n".join(lines) + "\n")
    print(f"smallest top-1/top-2 margin: {smallest_margin:.4f}")


if __name__ == "__main__":
    main()
