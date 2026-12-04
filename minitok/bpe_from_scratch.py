"""BONUS — Byte-Pair Encoding from scratch (+2% course-total bonus).

Standard library ONLY in this module (tiktoken is for Part B comparisons,
not here). Implement:

  train_bpe(corpus: str, num_merges: int) -> list[tuple[str, str]]
      Learn `num_merges` merge rules from the corpus. Start from the
      character-level vocabulary; repeatedly merge the most frequent
      adjacent pair; record rules in order. Ties: deterministic (e.g.,
      lexicographically smallest pair first).

  encode(text: str, merges: list[tuple[str, str]]) -> list[str]
      Apply merge rules in training order to `text` (start from its
      character sequence) and return the final token list.

  decode(tokens: list[str]) -> str
      Inverse of encode (concatenation).

Autograded by tests/test_bpe_bonus.py. Keep the exact signatures above.
"""

from __future__ import annotations


def _merge_pair(tokens: list[str], pair: tuple[str, str]) -> list[str]:
    """Merge non-overlapping occurrences of pair from left to right"""
    left, right = pair
    merged: list[str] = []
    i = 0

    while i < len(tokens):
        if i + 1 < len(tokens) and tokens[i] == left and tokens[i + 1] == right:
            merged.append(left + right)
            i += 2
        else:
            merged.append(tokens[i])
            i += 1

    return merged


def train_bpe(corpus: str, num_merges: int) -> list[tuple[str, str]]:
    """Learn merge rules, choosing the most frequent adjacent pair each time.

    Frequency ties are resolved by choosing the lexicographically smallest
    (left, right) pair, making training deterministic.
    """
    if num_merges <= 0 or len(corpus) < 2:
        return []

    tokens = list(corpus)
    merges: list[tuple[str, str]] = []

    for _ in range(num_merges):
        pair_counts: dict[tuple[str, str], int] = {}

        for i in range(len(tokens) - 1):
            pair = (tokens[i], tokens[i + 1])
            pair_counts[pair] = pair_counts.get(pair, 0) + 1

        if not pair_counts:
            break

        best_pair = None
        best_count = 0

        for pair in pair_counts:
            count = pair_counts[pair]

            if count > best_count:
                best_pair = pair
                best_count = count

            elif count == best_count and (best_pair is None or pair < best_pair):
                best_pair = pair

        tokens = _merge_pair(tokens, best_pair)
        merges.append(best_pair)

    return merges


def encode(text: str, merges: list[tuple[str, str]]) -> list[str]:
    """Encode text by applying learned merge rules in their training order."""
    tokens = list(text)

    for pair in merges:
        tokens = _merge_pair(tokens, pair)

    return tokens


def decode(tokens: list[str]) -> str:
    """Decode tokens by concatenating them."""
    return "".join(tokens)
