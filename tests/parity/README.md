# Parity fixture

`ctest` runs `qwen3_parity_cpu` and `qwen3_parity_cuda` against these files. No
Python or downloads are needed.

| File | Contents |
| --- | --- |
| `tiny.qwen3model` | Random 2-layer Qwen3 (width 40, 97 tokens), written by `convert.py` |
| `reference_logits.txt` | Hugging Face Transformers logits for prompts of 1, 128 and 129 tokens, prefill plus 5 decode steps |
| `reference_logits_bf16.txt` | The same with matmul inputs of multi-token prompt chunks rounded to BF16, for GPUs with tensor cores, plus a 17-token prompt |
| `generate_fixture.py` | Regenerates all three |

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

## BF16 prompt reference

On GPUs of compute capability 8.0 or newer, the CUDA backend rounds the inputs
of every matmul except the output layer to BF16 for prompt chunks of two or more
tokens. Decode steps and one-token chunks stay f32. There the test reads
`reference_logits_bf16.txt`, whose hooks round the same rows, at 5e-4 per
logit. `prompt_1` runs entirely in f32 there and stays at 1e-4, as does the
f32 file.

The f32 file's prompts are unchanged. The BF16 cases use their own prompts,
chosen so that noise of twice the f32 epsilon on every matmul output moves no
logit by more than 2.5e-4 in 32 trials: a value near a BF16 rounding midpoint
can round the other way on the GPU, and on many random prompts that alone moves
a logit by 0.005 to 0.02. `prompt_17` leaves a partial tile in the
kernel used for chunks of up to 32 tokens. With 128 fresh trials the chosen
prompts move at most 3.9e-4 (`prompt_128`), 2.0e-4 (`prompt_129`) and 2.2e-4
(`prompt_17`). Ignoring the rounding errs by 0.011 to 0.014, and a float64
reference with the same rounding differs by 3e-6 on `prompt_128` and `prompt_129`.

`qwen3_decode_cuda` compares decode with a prompt of the same tokens at 1e-4.
With tensor cores the GPU prompt is rounded and decode is not, so there it
compares GPU decode with the CPU's f32 prompt instead.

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
