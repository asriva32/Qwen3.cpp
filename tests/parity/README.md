# Parity fixture

`ctest` runs `qwen3_parity_cpu` and `qwen3_parity_cuda` against these files. No
Python or downloads are needed.

| File | Contents |
| --- | --- |
| `tiny.qwen3model` | Random 2-layer Qwen3 (width 40, 97 tokens), written by `convert.py` |
| `reference_logits.txt` | Hugging Face Transformers logits for prompts of 1, 128 and 129 tokens, prefill plus 5 decode steps |
| `reference_logits_bf16.txt` | The same with matmul inputs of multi-token prompt chunks rounded to BF16 and the GPU's prompt attention, for GPUs with tensor cores, with prompts of 1, 17, 129 and 530 tokens |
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

On GPUs of compute capability 8.0 or newer, the CUDA backend fills the prompt
in chunks of 512 tokens and rounds the inputs of every matmul except the output
layer to BF16 for chunks of two or more tokens. Its prompt attention rounds the
query to BF16, walks the keys in tiles of 64 with a running f32 maximum and sum,
and rounds each tile's weights to BF16 before they multiply V. Decode steps and
one-token chunks stay f32. There the test reads `reference_logits_bf16.txt`,
whose hooks do the same, at 5e-4 per logit. `prompt_1` runs entirely in f32
there and stays at 1e-4, as does the f32 file. `prompt_17` leaves a partial
tile in the kernel used for chunks of up to 32 tokens; `prompt_530` takes two
chunks, the second attending across 512 cached keys.

A value near a BF16 rounding midpoint can round the other way on the GPU, and on
many random prompts that alone moves a logit by 0.005 to 0.02, so the BF16 cases
use their own prompts. A candidate qualifies if no logit moves by more than
2.5e-4 when every matmul and attention sum runs in another f32 order (inputs
permuted along the summed axis, keys permuted within each tile), in each of 32
orders. Torch's own f32 sums differ from exact ones by 2e-8 (median) to 9e-7
(99th percentile), the same size as the GPU's. Of the first 300 candidates of
each length, the fixture takes the qualifying one that moves least when every
matmul output and attention score is instead scaled by 1 + 2.4e-7 N(0, 1);
`prompt_17` stays within 2.5e-4 there too.

`prompt_530` is fixed to candidate 193 (`BF16_PINNED`), chosen offline by a
stricter search that the script does not run. Its logits also move at most
2.5e-4 when a single f32 step, in each direction, is added to every `expf`,
`rsqrtf`, matmul sum or attention score (8 trials each), or when the attention's
P·V sums round toward zero. Of 179 candidates evaluated, 4 pass, and 193
moves least of those (1.3e-4). The 128-token case was dropped after its best
candidates failed an emulation of the GPU kernels. Its candidates are still
drawn, so the other prompts are unchanged.

| Case | Candidate | Order error | Scaled error | Margin |
| --- | --- | --- | --- | --- |
| `prompt_17` | 40 | 1.7e-6 | 2.3e-6 | 0.60 |
| `prompt_129` | 43 | 2.3e-5 | 1.3e-3 | 0.28 |
| `prompt_530` | 193 | 4.6e-5 | 8.5e-3 | 0.61 |

Mistakes the test must catch, as the largest logit change on these prompts:

| Error | `prompt_17` | `prompt_129` | `prompt_530` |
| --- | --- | --- | --- |
| Second chunk's positions one too high | | | 1.6 |
| Second chunk ignores the cached keys | | | 3.5 |
| Causal mask admits the next key | 0.46 | 0.099 | 0.047 |
| Causal mask hides the current key | 1.3 | 0.13 | 0.097 |
| Attention skips its BF16 rounding (query and weights) | 0.015 | 0.012 | 0.015 |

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
a 129-token prompt in a context of 130 and a 530-token prompt in a context of
536, so prefill takes at least two chunks on every device. A prompt longer
than the context fails up front, before any token.

## On a GPU machine

A missing GPU or CUDA build reports the CUDA test as skipped. Set
`QWEN3_REQUIRE_CUDA=1` to turn that skip into a failure.

## Not covered

Untied output weights, sampling with temperature above zero, the tokenizer,
`convert.py`, and accuracy on real Qwen3 weights.
