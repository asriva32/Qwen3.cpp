#!/usr/bin/env python3
"""Regenerate the tokenizer fixtures. Not needed to build or run the tests.

    pip install torch==2.16.0 safetensors tokenizers==0.23.3
    curl -LO https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main/tokenizer.json
    python tests/tokenizer/generate_fixture.py tokenizer.json

The full Qwen3 tokenizer is 11 MB, so each fixture holds only what its corpus can
use: the 256 byte tokens, every merge whose two halves occur next to each other
in a corpus text (raw or NFC), and all added tokens, including any the corpus
adds itself. IDs are renumbered in their original order. The expected IDs are
checked against the full tokenizer.
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer, normalizers

HERE = Path(__file__).resolve().parent
CONVERT = HERE.parents[1] / "convert.py"

ADDED_TOKEN_CORPUS = [
    "<think>",
    "</think>",
    "<think>\nLet me check.\n</think>\n\nHello world",
    '<tool_call>\n{"name": "add", "arguments": {"a": 1}}\n</tool_call>',
    "<tool_response>ok</tool_response>",
    "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n",
    "<|endoftext|><|fim_prefix|>x<|fim_suffix|>y<|repo_name|>z<|file_sep|>",
    "a<think>b</think>c <tool_call> d",
    "<think><think></think></think>",
    "<think ><thin k> <THINK> <|> <| im_end |> <|unknown|>",
]

# Tokens added with add_tokens(), as a fine-tune would; Hugging Face gives them
# normalized=true. "<|im_start|>user" contains a normalized=false token, which
# is matched first; "<custom>" and "<custom>x" share a prefix.
NORMALIZED_TOKENS = ["<custom>", "<custom>x", "zq zq", "<|im_start|>user", "custom_tok"]

NORMALIZED_TOKEN_CORPUS = [
    "<custom>",
    "a<custom>b",
    "<custom>x <custom>y <custom>",
    "zq zq zq",
    " zq zqzq zq",
    "<|im_start|>user\nHi<|im_end|>",
    "<|im_start|>users",
    "custom_tok custom_to custom_tokk",
    "<think><custom></think>",
    "<custom<custom>>",
]

UNICODE_CORPUS = [
    "café",
    "cafe\u0301",  # decomposed: NFC composes it
    "Cafe\u0301 au lait, naïve résumé coöperate",
    "²½ Ⅻ",
    "x²+y³ = z½, Ⅻ ⅻ ① ⑳",
    "٣٤ ४२ ໓ 12345 3.14159 1,000,000",
    "中文测试，你好！日本語のテキスト。カタカナ",
    "한국어 텍스트 \u1100\u1161\u11a8 \uac00\u11a8",  # Hangul composition
    "😀 👍🏽 👨\u200d👩\u200d👧 🇺🇸",
    "مرحبا بالعالم ١٢٣",
    "Привет, мир! Ελληνικά ไทย",
    "a\u00a0b\u3000c\u2003d\u2028e\u0085f\u200bg\ufeffh",
    "  \u00a0 x \u3000\u3000中\u00a0\u00a0",
    "tab\tsep\x0bvt\x0cff\r\nline\n\n\u3000\n x",
    "don't I'M they'RE we'll 'ſ 'ſt",  # U+017F folds to s
    "e\u0301\u0327 \u1e0b\u0323 q\u0323\u0307 x\u0300\u0301\u0302",  # reordering
    "Å Å Ω fi ﬁ \u0958 \u0915\u093c",  # singletons, exclusions
    "𝐀𝐁𝐂 𝟙𝟚 \U00010400\U00010428 ⓐⓑ ⒜ 々〆",
    "«» “quoted” — – • ¿¡ €100 £5 ₹9",
    # NFC follows Unicode 9.0 as Hugging Face does: U+1E2EE (Unicode 12) is
    # not reordered against U+0333.
    "O\U0001e2ee\U0001e00a\u0333",
    "<think>Cafe\u0301²</think>",
]

# Added tokens with normalized=true are matched after NFC, against their own
# NFC form: "cafe\u0301!" is stored decomposed and matches "café!".
NORMALIZED_UNICODE_TOKENS = ["café", "cafe\u0301!", "\u212b", "x\u0327\u0301"]

NORMALIZED_UNICODE_CORPUS = [
    "café",
    "cafe\u0301",
    "café!",
    "cafe\u0301!",
    "xcafe\u0301y café! cafe",
    "\u212b \u00c5 A\u030a",
    "x\u0327\u0301 x\u0301\u0327 x\u0327",
    "<think>cafe\u0301</think>",
]

# name: (corpus, tokens added on top of the Qwen3 tokenizer)
CORPORA = {
    "added_tokens": (ADDED_TOKEN_CORPUS, []),
    "normalized_tokens": (NORMALIZED_TOKEN_CORPUS, NORMALIZED_TOKENS),
    "unicode": (UNICODE_CORPUS, []),
    "normalized_unicode": (NORMALIZED_UNICODE_CORPUS, NORMALIZED_UNICODE_TOKENS),
}


def byte_alphabet() -> list[str]:
    """The character that stands for each byte in ByteLevel BPE."""
    direct = [*range(33, 127), *range(161, 173), *range(174, 256)]
    others = [byte for byte in range(256) if byte not in direct]
    return [chr(b if b in direct else 256 + others.index(b)) for b in range(256)]


def write_fixture(name: str, corpus: list[str], full: dict) -> None:
    alphabet = byte_alphabet()
    nfc = normalizers.NFC()
    # NUL separates texts so that no pair is matched across two of them.
    haystack = "\0".join(
        "".join(alphabet[byte] for byte in variant.encode())
        for text in corpus
        for variant in (text, nfc.normalize_str(text))
    )
    merges = [pair for pair in full["model"]["merges"] if "".join(pair) in haystack]
    used = set(alphabet) | {"".join(pair) for pair in merges}

    old_vocab = full["model"]["vocab"]
    vocab = {t: i for i, t in enumerate(sorted(used, key=old_vocab.__getitem__))}
    added = [
        {**token, "id": len(vocab) + i}
        for i, token in enumerate(full["added_tokens"])
    ]
    new_id = {old_vocab[token]: i for token, i in vocab.items()}
    new_id.update(
        {old["id"]: new["id"] for old, new in zip(full["added_tokens"], added)}
    )

    reduced = {**full, "added_tokens": added}
    reduced["model"] = {**full["model"], "vocab": vocab, "merges": merges}
    reduced_json = json.dumps(reduced, ensure_ascii=False, separators=(",", ":"))

    full_tokenizer = Tokenizer.from_str(json.dumps(full))
    reduced_tokenizer = Tokenizer.from_str(reduced_json)
    lines = []
    for text in corpus:
        ids = reduced_tokenizer.encode(text, add_special_tokens=False).ids
        full_ids = full_tokenizer.encode(text, add_special_tokens=False).ids
        assert ids == [new_id[i] for i in full_ids], repr(text)
        lines.append(f"{text.encode().hex()} " + " ".join(map(str, ids)))
    (HERE / f"{name}.txt").write_text("\n".join(lines) + "\n")

    # The smallest model the loader accepts; only its tokenizer is under test.
    config = {
        "architectures": ["Qwen3ForCausalLM"],
        "hidden_act": "silu",
        "hidden_size": 2,
        "intermediate_size": 2,
        "head_dim": 2,
        "num_hidden_layers": 1,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "vocab_size": len(vocab) + len(added),
        "max_position_embeddings": 8,
        "bos_token_id": 0,
        "eos_token_id": 0,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": True,
    }
    layer = "model.layers.0."
    shapes = {
        "model.embed_tokens.weight": (config["vocab_size"], 2),
        "model.norm.weight": (2,),
        layer + "input_layernorm.weight": (2,),
        layer + "post_attention_layernorm.weight": (2,),
        layer + "self_attn.q_norm.weight": (2,),
        layer + "self_attn.k_norm.weight": (2,),
    }
    for projection in ("q", "k", "v", "o"):
        shapes[f"{layer}self_attn.{projection}_proj.weight"] = (2, 2)
    for projection in ("gate", "up", "down"):
        shapes[f"{layer}mlp.{projection}_proj.weight"] = (2, 2)

    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory)
        (source / "config.json").write_text(json.dumps(config))
        (source / "tokenizer.json").write_text(reduced_json)
        save_file(
            {key: torch.zeros(shape, dtype=torch.bfloat16) for key, shape in shapes.items()},
            source / "model.safetensors",
        )
        subprocess.run(
            [sys.executable, "-B", str(CONVERT), "--input", str(source),
             "--output", str(HERE / f"{name}.qwen3model")],
            check=True,
            stdout=subprocess.DEVNULL,
        )
    print(f"{name}: {len(corpus)} cases, {len(vocab)} tokens, {len(merges)} merges")


def with_added_tokens(full: dict, tokens: list[str]) -> dict:
    if not tokens:
        return full
    tokenizer = Tokenizer.from_str(json.dumps(full))
    assert tokenizer.add_tokens(tokens) == len(tokens)
    extended = json.loads(tokenizer.to_str())
    for token in extended["added_tokens"]:
        if token["content"] in tokens:
            assert token["normalized"] and not token["special"], token
    return extended


def main() -> None:
    full = json.loads(Path(sys.argv[1]).read_text())
    for name, (corpus, tokens) in CORPORA.items():
        write_fixture(name, corpus, with_added_tokens(full, tokens))


if __name__ == "__main__":
    main()
