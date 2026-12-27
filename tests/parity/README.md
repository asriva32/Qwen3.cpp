# Parity fixture

`ctest` runs `qwen3_parity_cpu` and `qwen3_parity_cuda` against these files. No
Python or downloads are needed.

| File | Contents |
| --- | --- |
| `tiny.qwen3model` | Random 2-layer Qwen3 (width 40, 97 tokens), written by `convert.py` |
| `reference_logits.txt` | Hugging Face Transformers logits for prompts of 1, 128 and 129 tokens, prefill plus 5 decode steps |
| `generate_fixture.py` | Regenerates both |

## Reference and tolerance

The reference is Transformers in f32 over the same BF16 weights, with one change:
K and V are rounded to BF16 before attention, matching the engine's KV cache.
Against an unmodified f32 cache the error is about 0.014. The tolerance is 1e-4
on both devices. Measured maximum logit error:

| Case | CPU | CUDA |
| --- | --- | --- |
| `prompt_1` | 8.94e-07 | 9.54e-07 |
| `prompt_128` | 2.80e-06 | 1.91e-06 |
| `prompt_129` | 2.86e-06 | 1.61e-06 |

CPU with GCC 15.2 here; CUDA on Arnav's WSL2 GPU machine.

## Context length

Generation stops with `std::out_of_range` before a forward pass would run at a
position at or past the context length. The test checks, on each device, that a
prompt of P tokens in a context of C returns exactly C - P + 1 tokens (the last
sampled token needs no forward pass) with the same logits as a run with a larger
context, and that asking for one more token fails after those C - P + 1 tokens.
It covers a 12-token prompt in a context of 16, a prompt that fills the context,
and a 129-token prompt (two prefill chunks) in a context of 130. A prompt longer
than the context fails up front, before any token.

## On a GPU machine

A missing GPU or CUDA build reports the CUDA test as skipped. Set
`QWEN3_REQUIRE_CUDA=1` to turn that skip into a failure.

## Not covered

Untied output weights, sampling with temperature above zero, the tokenizer,
`convert.py`, and accuracy on real Qwen3 weights.
