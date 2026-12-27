#!/usr/bin/env python3
"""Print the expected IDs for qwen3_tokenizer_tests --token-options.

    pip install tokenizers==0.23.2
    python tests/tokenizer/token_options.py

Sets lstrip, rstrip and single_word in turn on the added token <custom> of the
tokenizer.json embedded in normalized_tokens.qwen3model, and encodes TEXT.
"""

import json
from pathlib import Path

from tokenizers import Tokenizer

FIXTURE = Path(__file__).resolve().parent / "normalized_tokens.qwen3model"
TEXT = "a <custom> b<custom>c <custom>"

data = FIXTURE.read_bytes()
start = data.index(b'{"version"')
config, _ = json.JSONDecoder().raw_decode(data[start:].decode("utf-8", errors="replace"))

for option in [None, "lstrip", "rstrip", "single_word"]:
    patched = json.loads(json.dumps(config))
    for token in patched["added_tokens"]:
        if token["content"] == "<custom>" and option:
            token[option] = True
    ids = Tokenizer.from_str(json.dumps(patched)).encode(TEXT, add_special_tokens=False).ids
    print(f"{option or 'none'}: {ids}")
