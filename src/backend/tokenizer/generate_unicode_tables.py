#!/usr/bin/env python3
"""Write unicode_tables.inc, the Unicode data the tokenizer needs.

    python3 src/backend/tokenizer/generate_unicode_tables.py [UCD_9_DIR]

Standard library only. Not needed to build; the output is committed.

The tables reproduce the Hugging Face tokenizers library (checked against
0.23.3), which takes its data from two Unicode versions:

- Character classes of the Qwen pre-tokenizer regex (Oniguruma): \\p{L}
  (general category L*), \\p{N} (N*) and \\s (the White_Space property, which
  unicodedata does not expose, so it is listed here; it has not changed since
  Unicode 4.1). These come from the running Python's unicodedata, which must
  be Unicode 16.0.0 (Python 3.14); it agrees with Hugging Face on every code
  point. Other versions are refused, as their classes would differ.
- NFC, from the unicode-normalization-alignments crate, which is frozen at
  Unicode 9.0.0: canonical combining classes, canonical decompositions and
  primary composites, read from the Unicode 9.0.0 UnicodeData.txt and
  CompositionExclusions.txt. Pass a directory holding both, or the script
  downloads them from unicode.org and checks their SHA-256. Hangul syllables
  are handled algorithmically, not tabled.
"""

import hashlib
import sys
import unicodedata
import urllib.request
from pathlib import Path

OUTPUT = Path(__file__).resolve().parent / "unicode_tables.inc"

# The version checked against Hugging Face; see the module docstring.
CLASS_UNICODE_VERSION = "16.0.0"

WHITE_SPACE = {
    *range(0x09, 0x0E), 0x20, 0x85, 0xA0, 0x1680, *range(0x2000, 0x200B),
    0x2028, 0x2029, 0x202F, 0x205F, 0x3000,
}
HANGUL = range(0xAC00, 0xAC00 + 11172)
NFC_UNICODE_VERSION = "9.0.0"
UCD_FILES = {
    "UnicodeData.txt": "68dfc414d28257b9b5d6ddbb8b466c768c00ebdf6cbf7784364a9b6cad55ee8f",
    "CompositionExclusions.txt": "5623df16856ad4007c60bdfff6f054e087521becd24cb4006be69c3a1d851aee",
}
CLASS_NAMES = {"L": "kLetter", "N": "kNumber", "S": "kSpace"}


def code_points():
    return (cp for cp in range(0x110000) if not 0xD800 <= cp <= 0xDFFF)


def char_class(cp: int) -> str | None:
    if cp in WHITE_SPACE:
        return "S"
    category = unicodedata.category(chr(cp))[0]
    return category if category in ("L", "N") else None


def ranges(values):
    """Merge (code point, value) pairs into (first, last, value) runs."""
    runs = []
    for cp, value in values:
        if runs and runs[-1][1] == cp - 1 and runs[-1][2] == value:
            runs[-1][1] = cp
        else:
            runs.append([cp, cp, value])
    return runs


def read_ucd(directory: Path | None) -> dict[str, str]:
    files = {}
    for name, digest in UCD_FILES.items():
        if directory is not None:
            data = (directory / name).read_bytes()
        else:
            url = f"https://www.unicode.org/Public/{NFC_UNICODE_VERSION}/ucd/{name}"
            with urllib.request.urlopen(url) as response:
                data = response.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise SystemExit(f"{name} is not the Unicode {NFC_UNICODE_VERSION} file")
        files[name] = data.decode()
    return files


def nfc_data(ucd: dict[str, str]):
    """Combining classes, decompositions and compositions of the UCD files."""
    combining = {}
    decompositions = {}
    for line in ucd["UnicodeData.txt"].splitlines():
        fields = line.split(";")
        cp = int(fields[0], 16)
        if int(fields[3]) != 0:
            combining[cp] = int(fields[3])
        if fields[5] and not fields[5].startswith("<") and cp not in HANGUL:
            decompositions[cp] = [int(part, 16) for part in fields[5].split()]
    excluded = set()
    for line in ucd["CompositionExclusions.txt"].splitlines():
        line = line.split("#")[0].strip()
        if line:
            excluded.add(int(line, 16))
    compositions = []
    for cp, parts in decompositions.items():
        assert len(parts) in (1, 2), hex(cp)
        # Full composition exclusion: listed, singleton or non-starter.
        if (len(parts) == 2 and cp not in excluded and combining.get(cp, 0) == 0
                and combining.get(parts[0], 0) == 0):
            compositions.append((parts[0], parts[1], cp))
    return (
        ranges(sorted(combining.items())),
        [(cp, parts[0], parts[1] if len(parts) == 2 else 0)
         for cp, parts in sorted(decompositions.items())],
        sorted(compositions),
    )


def rows(entries, per_line=4):
    """Format entries several to a line to keep the file short."""
    return [
        "    " + " ".join(entries[i:i + per_line])
        for i in range(0, len(entries), per_line)
    ]


def main() -> None:
    if unicodedata.unidata_version != CLASS_UNICODE_VERSION:
        sys.exit(
            f"This Python has Unicode {unicodedata.unidata_version} data; the character "
            f"classes need Unicode {CLASS_UNICODE_VERSION} (Python 3.14)"
        )
    classes = ranges(
        (cp, value) for cp in code_points() if (value := char_class(cp)) is not None
    )
    ucd = read_ucd(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
    combining, decompositions, compositions = nfc_data(ucd)

    lines = [
        "// Generated by generate_unicode_tables.py. Do not edit.",
        f"// Character classes: Unicode {unicodedata.unidata_version}. "
        f"NFC: Unicode {NFC_UNICODE_VERSION}.",
        "// Included only by tokenizer.cpp.",
        "",
        "struct ClassRange { std::uint32_t first, last; CharClass value; };",
        "struct CombiningRange { std::uint32_t first, last; std::uint8_t value; };",
        "struct Decomposition { std::uint32_t code_point, first, second; };",
        "struct Composition { std::uint32_t first, second, composite; };",
        "",
        f"constexpr std::array<ClassRange, {len(classes)}> kClassRanges{{{{",
    ]
    lines += rows([f"{{0x{a:X}, 0x{b:X}, CharClass::{CLASS_NAMES[v]}}}," for a, b, v in classes], 3)
    lines += ["}};", "", f"constexpr std::array<CombiningRange, {len(combining)}> kCombiningRanges{{{{"]
    lines += rows([f"{{0x{a:X}, 0x{b:X}, {v}}}," for a, b, v in combining], 5)
    lines += ["}};", "", "// Canonical decompositions, one level deep; second is 0 for a singleton."]
    lines += [f"constexpr std::array<Decomposition, {len(decompositions)}> kDecompositions{{{{"]
    lines += rows([f"{{0x{a:X}, 0x{b:X}, 0x{c:X}}}," for a, b, c in decompositions])
    lines += ["}};", "", "// Primary composites, sorted by (first, second)."]
    lines += [f"constexpr std::array<Composition, {len(compositions)}> kCompositions{{{{"]
    lines += rows([f"{{0x{a:X}, 0x{b:X}, 0x{c:X}}}," for a, b, c in compositions])
    lines += ["}};", ""]
    OUTPUT.write_text("\n".join(lines))
    print(
        f"{OUTPUT.name}: {len(classes)} class ranges (Unicode {unicodedata.unidata_version}), "
        f"{len(combining)} combining ranges, {len(decompositions)} decompositions, "
        f"{len(compositions)} compositions (Unicode {NFC_UNICODE_VERSION})",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
