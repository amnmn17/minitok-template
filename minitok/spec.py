r"""Part A1 — Token specification loader and validator.

A token specification is a JSON object:

{
  "tokens": [
    {"name": "WS",    "regex": "( |\t|\n)*",        "skip": true},
    {"name": "FLOAT", "regex": "<digit>*.<digit>*", "skip": false},
    {"name": "INT",   "regex": "<digit>*",          "skip": false},
    {"name": "IDENT", "regex": "<letter>(<letter>|<digit>|_)*", "skip": false},
    {"name": "OP",    "regex": "==|=|\+|-|\*|/|<|>", "skip": false}
  ]
}

Regex syntax (a small extension of Sipser §1.3):
  literals          letters, digits, and the operator characters + - * / < > =
                    when they are NOT acting as operators (use \\ to escape
                    operator chars: \\* means literal asterisk)
  <letter>          shorthand class: a-z A-Z
  <digit>           shorthand class: 0-9
  a|b               union
  ab                concatenation
  a*                Kleene star (in this spec: ONE or more repetitions, i.e.
                    the regular operation a(a)*  — "plus" — because a token
                    must be non-empty; see README §A2)
  ( ... )           grouping
  Precedence: * > concatenation > |

`skip: true` token classes (typically whitespace/comments) are recognized
and discarded by the scanner instead of being emitted.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


class SpecError(ValueError):
    """Raised when a token specification is invalid."""


@dataclass
class TokenClass:
    name: str
    regex: str
    skip: bool = False


@dataclass
class TokenSpec:
    tokens: list[TokenClass] = field(default_factory=list)

    @property
    def names(self) -> list[str]:
        return [t.name for t in self.tokens]


def load_spec(source: str | Path) -> TokenSpec:
    """Load and validate a token specification from a JSON file path or a
    JSON string.

    Must raise SpecError (with a helpful message) for:
      - malformed JSON
      - missing/empty "tokens" list
      - duplicate token names
      - empty regex strings
      - regexes that can match the empty string (tokens must be non-empty)
      - unknown shorthand classes or unbalanced parentheses

    Returns a TokenSpec preserving the declared order (order defines
    priority for maximal-munch tie-breaking: earlier = higher priority).
    """
    #get the text, from a JSON string or from a file path
    text = str(source)
    if isinstance(source, Path) or not text.lstrip().startswith("{"):
        text = Path(source).read_text()

    # Check valid JSON
    try:
        data = json.loads(_keep_regex_escapes(text))
    except json.JSONDecodeError as e:
        raise SpecError(f"malformed JSON: {e}")

    # Check "tokens" must exist and be a non-empty list
    if not isinstance(data, dict):
        raise SpecError("spec must be a JSON object with a 'tokens' list")
    items = data.get("tokens")
    if not isinstance(items, list) or len(items) == 0:
        raise SpecError("missing or empty 'tokens' list")

    tokens = []
    seen_names = set()
    for i, item in enumerate(items):
        if not isinstance(item, dict):
            raise SpecError(f"token #{i} must be an object")
        name = item.get("name")
        regex = item.get("regex")
        skip = item.get("skip", False)

        if not isinstance(name, str) or name == "":
            raise SpecError(f"token #{i} has no valid 'name'")
        if not isinstance(regex, str):
            raise SpecError(f"token '{name}' has no valid 'regex'")
        if not isinstance(skip, bool):
            raise SpecError(f"token '{name}': 'skip' must be true or false")

        # Check duplicate names
        if name in seen_names:
            raise SpecError(f"duplicate token name '{name}'")
        seen_names.add(name)

        # Checks look inside the regex
        _check_regex(name, regex)

        tokens.append(TokenClass(name=name, regex=regex, skip=skip))

    return TokenSpec(tokens=tokens)

# Backslash escapes that JSON itself understands.
_JSON_ESCAPES = set('"\\/bfnrtu')
def _keep_regex_escapes(text: str) -> str:
    """Double every backslash that is not a valid JSON escape (e.g. \\+),
    so json.loads keeps it as one real backslash for the regex."""
    out = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "\\" and i + 1 < len(text):
            nxt = text[i + 1]
            if nxt in _JSON_ESCAPES:      # valid JSON escape: copy both chars
                out.append(ch + nxt)
                i += 2
                continue
            out.append("\\\\")            # invalid escape: double the backslash
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)

_SHORTHANDS = {"letter", "digit"}


def _check_regex(name: str, regex: str) -> None:
    """Static checks on one regex. Raises SpecError on the first problem."""
    # Check empty regex
    if regex == "":
        raise SpecError(f"token '{name}': empty regex")

    depth = 0
    prev = None  # previous significant character: "(" , "|" , or other
    i = 0
    while i < len(regex):
        ch = regex[i]

        if ch == "\\":
            # an escaped character is a literal; skip it
            if i + 1 >= len(regex):
                raise SpecError(f"token '{name}': dangling backslash")
            prev = "lit"
            i += 2
            continue

        # Check shorthand classes like <digit>
        if ch == "<":
            j = i + 1
            while j < len(regex) and (regex[j].isalpha() or regex[j] == "_"):
                j += 1
            if j > i + 1 and j < len(regex) and regex[j] == ">":
                word = regex[i + 1:j]
                if word not in _SHORTHANDS:
                    raise SpecError(
                        f"token '{name}': unknown shorthand <{word}>")
                prev = "lit"
                i = j + 1
                continue
            # otherwise "<" is just a literal character

        # Check balanced parentheses
        if ch == "(":
            depth += 1
            prev = "("
        elif ch == ")":
            depth -= 1
            if depth < 0:
                raise SpecError(f"token '{name}': unbalanced ')'")
            # Check "()" or "|)" means an empty part, so it can match ""
            if prev in ("(", "|"):
                raise SpecError(f"token '{name}': empty group or branch")
            prev = "lit"
        elif ch == "|":
            # Check "(|" , "||" or a leading "|" means an empty branch
            if prev in (None, "(", "|"):
                raise SpecError(f"token '{name}': empty branch before '|'")
            prev = "|"
        else:
            prev = "lit"
        i += 1

    if depth != 0:
        raise SpecError(f"token '{name}': unbalanced '('")
    # Check a trailing "|" means an empty branch
    if prev == "|":
        raise SpecError(f"token '{name}': empty branch after '|'")