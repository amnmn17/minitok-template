"""Part B — compare my Part-A tokenizer (minitok) with tiktoken cl100k_base.

Run from the project root:

    pip install tiktoken
    python partb/compare.py

tiktoken is used ONLY in this file (Part B), as the project rules require.
The results are printed and also saved to partb/results.txt.
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import tiktoken

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))  # so "import minitok" works from any folder

from minitok.automata import ScanError, Token, build_token_dfa, scan  # noqa: E402
from minitok.spec import load_spec  # noqa: E402

SPEC_FILE = HERE / "tokens_b.json"
CORPUS_FILE = HERE / "corpus.txt"
RESULTS_FILE = HERE / "results.txt"

# Short examples for the report: rare words, long identifiers, numbers, emoji.
EXAMPLES = {
    "common word": "token",
    "rare word": "antidisestablishmentarianism",
    "long identifier": "numberOfRegisteredStudentsInComputerScience",
    "snake_case identifier": "very_long_variable_name_for_testing",
    "integer": "1000000",
    "float": "3.14159",
    "year": "2026",
    "emoji": "😀",
    "flag emoji": "🇧🇭",
    "code line": "total = 3.14 + x_1",
}


def minitok_tokens(spec, dfa, text: str) -> list[Token]:
    """Scan with minitok. My scanner stops at the first character it cannot
    match (ScanError). For the comparison I want to keep going, so each
    such character becomes one 'UNKNOWN' token and scanning continues."""
    result: list[Token] = []
    pos = 0
    while pos < len(text):
        try:
            for t in scan(dfa, spec, text[pos:]):
                result.append(Token(t.type, t.lexeme, t.position + pos))
            break
        except ScanError as err:
            bad = pos + err.position
            for t in scan(dfa, spec, text[pos:bad]):  # the part before the error
                result.append(Token(t.type, t.lexeme, t.position + pos))
            result.append(Token("UNKNOWN", text[bad], bad))
            pos = bad + 1
    return result


def tiktoken_pieces(enc, text: str) -> list[str]:
    """The text of each tiktoken token. One emoji can be split into several
    byte pieces; a piece that is not valid UTF-8 alone is shown as bytes."""
    pieces = []
    for tid in enc.encode(text):
        raw = enc.decode_single_token_bytes(tid)
        try:
            pieces.append(raw.decode("utf-8"))
        except UnicodeDecodeError:
            pieces.append(str(raw))
    return pieces


def main() -> None:
    spec = load_spec(SPEC_FILE)
    dfa = build_token_dfa(spec)
    enc = tiktoken.get_encoding("cl100k_base")
    text = CORPUS_FILE.read_text(encoding="utf-8")

    lines: list[str] = []

    def out(s: str = "") -> None:
        print(s)
        lines.append(s)

    # 1. Whole corpus
    mt = minitok_tokens(spec, dfa, text)
    tk = enc.encode(text)
    types = Counter(t.type for t in mt)

    out("=== Corpus ===")
    out(f"size: {len(text.encode('utf-8'))} bytes, {len(text)} characters")
    out()
    out(f"{'':28}{'minitok':>12}{'tiktoken':>12}")
    out(f"{'vocabulary size':28}{len(spec.tokens):>12}{enc.n_vocab:>12}")
    out(f"{'tokens in corpus':28}{len(mt):>12}{len(tk):>12}")
    out(f"{'different token strings':28}"
        f"{len({t.lexeme for t in mt}):>12}{len(set(tk)):>12}")
    out(f"{'characters per token':28}"
        f"{len(text) / len(mt):>12.2f}{len(text) / len(tk):>12.2f}")
    out()
    out("minitok tokens per class: "
        + ", ".join(f"{k}={v}" for k, v in types.most_common()))
    unknown = [t.lexeme for t in mt if t.type == "UNKNOWN"]
    out(f"minitok UNKNOWN characters: {unknown}")

    # 2. Examples
    out()
    out("=== Examples ===")
    for label, sample in EXAMPLES.items():
        m = minitok_tokens(spec, dfa, sample)
        t = tiktoken_pieces(enc, sample)
        out()
        out(f"[{label}] {sample!r}")
        out(f"  minitok  ({len(m)}): "
            + " | ".join(f"{x.type}:{x.lexeme}" for x in m))
        out(f"  tiktoken ({len(t)}): " + " | ".join(repr(p) for p in t))

    RESULTS_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nsaved to {RESULTS_FILE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
