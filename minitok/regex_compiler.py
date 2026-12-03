"""Part A2 — Regular-expression compiler: regex -> NFA (Thompson's construction).

Grammar you must support (see spec.py for the surface syntax):

    union   := concat ('|' concat)*
    concat  := star+
    star    := atom '*'*
    atom    := LITERAL | CLASS | '(' union ')'
    CLASS   := '<letter>' | '<digit>'
    LITERAL := alnum | escaped operator char | space | '_' | '.' etc.

Design guidance:
  - Parse to an AST (or postfix) with correct precedence (* > concat > |).
  - Compile each AST node to an NFA fragment following Sipser's inductive
    construction (§1.3): one start state, one accept state per fragment.
  - Remember: postfix '*' in THIS spec means "one or more" (a+), so
    `a*` compiles as concat(a, closure(a)). Empty matches must be impossible.

    '*' on a single literal/class -> 'plus' (one or more), e.g. <digit>*
    '*' on a ( group )            -> 'star' (zero or more), e.g. IDENT
"""

from __future__ import annotations

import string
from dataclasses import dataclass

from .automata import EPS, NFA


class RegexSyntaxError(ValueError):
    """Raised for malformed regular expressions."""


@dataclass
class _Node:
    """AST node.
    kind: 'literal' | 'class' | 'union' | 'concat' | 'plus' | 'star'
    """
    kind: str
    value: str = ""
    children: list["_Node"] | None = None


# Character sets of the shorthand classes.
_CLASSES = {
    "letter": string.ascii_letters,  # a-z A-Z
    "digit": string.digits,          # 0-9
}
_OPERATORS = "|*()"


# Step 1: lexing the regex itself into small tokens
# Each token is a tuple (kind, value, position):
def _lex(regex: str) -> list[tuple[str, str, int]]:
    toks = []
    i = 0
    while i < len(regex):
        ch = regex[i]

        if ch == "\\":  # escape: the next character is a literal
            if i + 1 >= len(regex):
                raise RegexSyntaxError(f"dangling backslash at position {i}")
            nxt = regex[i + 1]
            toks.append(("LIT", nxt, i))
            i += 2
            continue

        if ch == "<":  # maybe a shorthand class like <digit>
            j = i + 1
            while j < len(regex) and (regex[j].isalpha() or regex[j] == "_"):
                j += 1
            if j > i + 1 and j < len(regex) and regex[j] == ">":
                word = regex[i + 1:j]
                if word not in _CLASSES:
                    raise RegexSyntaxError(
                        f"unknown shorthand class <{word}> at position {i}")
                toks.append(("CLASS", word, i))
                i = j + 1
                continue
            # otherwise '<' is just the literal less than character

        if ch in _OPERATORS:
            toks.append(("OP", ch, i))
        else:
            toks.append(("LIT", ch, i))
        i += 1
    return toks


# Step 2: recursive-descent parser (one function per grammar rule)
# Precedence comes from the call order: union calls concat, concat calls
# star, star calls atom.  The deeper the rule, the tighter it binds, so
# '*' > concatenation > '|'.

class _Parser:
    def __init__(self, regex: str):
        self.regex = regex
        self.toks = _lex(regex)
        self.pos = 0

    def _peek(self):
        return self.toks[self.pos] if self.pos < len(self.toks) else None

    def _is_op(self, tok, op: str) -> bool:
        return tok is not None and tok[0] == "OP" and tok[1] == op

    def parse(self) -> _Node:
        if not self.toks:
            raise RegexSyntaxError("empty regex")
        node = self._union()
        tok = self._peek()
        if tok is not None:  # something is left over
            if self._is_op(tok, ")"):
                raise RegexSyntaxError(
                    f"unbalanced ')' at position {tok[2]} in {self.regex!r}")
            raise RegexSyntaxError(
                f"unexpected {tok[1]!r} at position {tok[2]}")
        return node

    # union -> concat ('|' concat)*
    def _union(self) -> _Node:
        branches = [self._concat()]
        while self._is_op(self._peek(), "|"):
            self.pos += 1
            branches.append(self._concat())
        if len(branches) == 1:
            return branches[0]
        return _Node("union", children=branches)

    # concat -> star+      (stops at '|', ')' or end of input)
    def _concat(self) -> _Node:
        parts = []
        while True:
            tok = self._peek()
            if tok is None or self._is_op(tok, "|") or self._is_op(tok, ")"):
                break
            parts.append(self._star())
        if not parts:
            where = "end of regex" if self._peek() is None \
                else f"position {self._peek()[2]}"
            raise RegexSyntaxError(
                f"empty branch or group (nothing before {where}) "
                f"in {self.regex!r}")
        if len(parts) == 1:
            return parts[0]
        return _Node("concat", children=parts)

    # star -> atom '*'*
    def _star(self) -> _Node:
        node, is_group = self._atom()
        while self._is_op(self._peek(), "*"):
            self.pos += 1
            # group  -> Kleene star (zero or more)
            # single -> plus        (one or more)
            node = _Node("star" if is_group else "plus", children=[node])
        return node

    # atom -> LITERAL | CLASS | '(' union ')'
    # returns (node, is_group)
    def _atom(self) -> tuple[_Node, bool]:
        tok = self._peek()
        kind, value, where = tok  # never None: _concat checked it
        if kind == "LIT":
            self.pos += 1
            return _Node("literal", value=value), False
        if kind == "CLASS":
            self.pos += 1
            return _Node("class", value=value), False
        if value == "(":
            self.pos += 1
            inner = self._union()
            if not self._is_op(self._peek(), ")"):
                raise RegexSyntaxError(
                    f"unbalanced '(' opened at position {where} "
                    f"in {self.regex!r}")
            self.pos += 1
            return inner, True
        # the only operator that can reach here is '*'
        raise RegexSyntaxError(
            f"'*' at position {where} has nothing to repeat")


def parse(regex: str) -> _Node:
    """Parse a regex string into an AST. Raise RegexSyntaxError on bad input."""
    return _Parser(regex).parse()


# Step 3:(Sipser §1.3)
# Every AST node becomes a *fragment* with exactly one start state and one
# accept state.  Fragments are glued together with epsilon edges.

class _Builder:
    def __init__(self):
        self.count = 0
        self.transitions: dict[int, dict[str, set[int]]] = {}
        self.alphabet: set[str] = set()

    def new_state(self) -> int:
        s = self.count
        self.count += 1
        return s

    def edge(self, src: int, symbol: str, dst: int) -> None:
        self.transitions.setdefault(src, {}).setdefault(symbol, set()).add(dst)
        if symbol != EPS:
            self.alphabet.add(symbol)

    def build(self, node: _Node) -> tuple[int, int]:
        """Return (start, accept) of the fragment for `node`."""
        if node.kind == "literal":
            # start --c--> accept
            s, f = self.new_state(), self.new_state()
            self.edge(s, node.value, f)
            return s, f

        if node.kind == "class":
            # start --c--> accept   for every c in the class
            s, f = self.new_state(), self.new_state()
            for c in _CLASSES[node.value]:
                self.edge(s, c, f)
            return s, f

        if node.kind == "concat":
            # N1.accept --eps--> N2.start --> ... --> Nk.accept
            frags = [self.build(child) for child in node.children]
            for (_, f1), (s2, _) in zip(frags, frags[1:]):
                self.edge(f1, EPS, s2)
            return frags[0][0], frags[-1][1]

        if node.kind == "union":
            # new start --eps--> each branch;  each branch --eps--> new accept
            s, f = self.new_state(), self.new_state()
            for child in node.children:
                cs, cf = self.build(child)
                self.edge(s, EPS, cs)
                self.edge(cf, EPS, f)
            return s, f

        if node.kind in ("plus", "star"):
            #   s --eps--> N.start ... N.accept --eps--> f
            #   N.accept --eps--> N.start          (loop: repeat again)
            #   s --eps--> f                        (only for star: skip N)
            cs, cf = self.build(node.children[0])
            s, f = self.new_state(), self.new_state()
            self.edge(s, EPS, cs)
            self.edge(cf, EPS, cs)
            self.edge(cf, EPS, f)
            if node.kind == "star":
                self.edge(s, EPS, f)
            return s, f

        raise RegexSyntaxError(f"internal error: unknown node {node.kind!r}")


def compile_regex(regex: str) -> NFA:
    """Compile a regex string to an NFA (see automata.NFA for the model).

    The returned NFA must accept exactly the (non-empty) language of the
    regex, have exactly one start state and one accept state, and use
    epsilon transitions as needed (automata.EPS).
    """
    ast = parse(regex)
    b = _Builder()
    start, accept = b.build(ast)
    return NFA(
        states=set(range(b.count)),
        alphabet=b.alphabet,
        transitions=b.transitions,
        start=start,
        accepts={accept},
    )