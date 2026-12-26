# Parity fixture

`ctest` runs `qwen3_parity_cpu` and `qwen3_parity_cuda` against these files. No
Python or downloads are needed.

| File | Contents |
| --- | --- |
| `tiny.qwen3model` | Random 2-layer Qwen3 (width 40, 97 tokens), written by `convert.py` |
| `reference_logits.txt` | Hugging Face Transformers logits for prompts of 1, 128 and 129 tokens, prefill plus 5 decode steps |
| `wraparound_cpu_logits.txt` | Characterization of the engine's own CPU output past the context length |
| `generate_fixture.py` | Regenerates the first two |

## Reference and tolerance

The reference is Transformers in f32 over the same BF16 weights, with one change:
K and V are rounded to BF16 before attention, matching the engine's KV cache.
Measured CPU error on the reference cases is about 3e-6, and the tolerance is
1e-3. Against an unmodified f32 cache the error is about 0.014.

## Wraparound case

Transformers has no equivalent of the engine's sink-token ring buffer. The third
file records what the CPU engine does today (context 16, prompt 12, 20 generated
tokens). CUDA is compared with that CPU output. It detects changes; it does not
show the behavior is correct. Sink keys are re-rotated and re-rounded to BF16 on
every step, which drifts from the exact rotation. A fix for that is expected to
change this file.

## On a GPU machine

A missing GPU or CUDA build reports the CUDA test as skipped. Set
`QWEN3_REQUIRE_CUDA=1` to turn that skip into a failure.

## Not covered

Untied output weights, sampling with temperature above zero, the tokenizer,
`convert.py`'s handling of nested `rope_parameters`, and accuracy on real Qwen3
weights.
