"""Parts A3/A4 — Finite automata models, determinization, and the scanner.

Data model (plain Python, no external deps):

  - An NFA is a set of states with transitions
        nfa.transitions[state][symbol] -> set of states
    symbol is a single character, or EPS (epsilon).
  - A DFA has a total transition function
        dfa.transitions[state][symbol] -> state
  - Accepting states of a tokenizer DFA are *labeled* with the token-class
    name they recognize (dfa.accepts[state] == "IDENT"), because one DFA
    serves the whole token specification.

The scanner performs MAXIMAL MUNCH (longest match wins) with PRIORITY
tie-breaking: among equally-long matches at the same position, the token
class declared earliest in the spec wins.
"""

from __future__ import annotations

from dataclasses import dataclass, field

EPS = ""  # epsilon-transition marker


class ScanError(ValueError):
    """Raised when no token class matches at the current input position.

    `position` is the 0-based character offset of the failure."""

    def __init__(self, message: str, position: int):
        super().__init__(message)
        self.position = position


@dataclass
class NFA:
    states: set[int] = field(default_factory=set)
    alphabet: set[str] = field(default_factory=set)  # excludes EPS
    transitions: dict[int, dict[str, set[int]]] = field(default_factory=dict)
    start: int = 0
    accepts: set[int] = field(default_factory=set)

    def simulate(self, s: str) -> bool:
        """True iff this NFA accepts string s (on-the-fly subset simulation
        with epsilon closures). Must handle epsilon cycles."""
        #Start: everything reachable from start by epsilon
        current = eps_closure(self, {self.start})
        for ch in s:
            moved = set()
            for q in current:
                moved |= self.transitions.get(q, {}).get(ch, set())
            current = eps_closure(self, moved)
            if not current:
                return False
        return bool(current & self.accepts)


@dataclass
class DFA:
    states: set[int] = field(default_factory=set)
    alphabet: set[str] = field(default_factory=set)
    transitions: dict[int, dict[str, int]] = field(default_factory=dict)
    start: int = 0
    # tokenizer DFAs label accepting states with token-class names:
    accepts: dict[int, str] = field(default_factory=dict)

    def simulate(self, s: str) -> str | None:
        """Return the accepting label for s, or None if rejected/incomplete."""
        state = self.start
        for ch in s:
            state = self.transitions.get(state, {}).get(ch)
            if state is None:  # missing arrow = dead state -> reject
                return None
        return self.accepts.get(state)

@dataclass
class Token:
    type: str
    lexeme: str
    position: int  # 0-based offset of the first character of the lexeme


def eps_closure(nfa: NFA, states: set[int]) -> set[int]:
    """Epsilon closure of a set of NFA states."""
    # Graph search (DFS with a stack) following only EPS edges.

    closure = set(states)
    stack = list(states)
    while stack:
        q = stack.pop()
        for r in nfa.transitions.get(q, {}).get(EPS, set()):
            if r not in closure:
                closure.add(r)
                stack.append(r)
    return closure


def determinize(nfa: NFA, label_of: dict[int, str], priority: list[str]) -> DFA:
    """Subset construction (Sipser §1.2) producing a tokenizer DFA.

    label_of: NFA accept state -> token-class name.
    priority: token-class names from highest to lowest priority; when a
    DFA state contains several labeled NFA accept states, keep the label
    with the highest priority (this implements tie-breaking).

    Transitions must be total over `nfa.alphabet` (use a dead state -1 or
    omit transitions to it consistently and document your choice).

    Design choice: transitions to the dead state (the empty set of NFA
    states) are OMITTED. A missing arrow means "dead": DFA.simulate and
    scan treat it as reject / stop.
    """





    rank = {name: i for i, name in enumerate(priority)}  # smaller = higher

    start_set = frozenset(eps_closure(nfa, {nfa.start}))
    ids = {start_set: 0}          # NFA-state set -> DFA state number
    todo = [start_set]            # DFA states not processed yet
    dfa = DFA(states={0}, alphabet=set(nfa.alphabet), start=0)

    while todo:
        current = todo.pop()
        cur_id = ids[current]

        # label: highest-priority token among the NFA accepts inside
        labels = [label_of[q] for q in current if q in label_of]
        if labels:
            dfa.accepts[cur_id] = min(labels, key=lambda n: rank[n])

        # one arrow per symbol (Sipser: delta'(R, a) = E(union of delta(r, a)))
        for ch in sorted(nfa.alphabet):
            moved = set()
            for q in current:     #for r in R
                moved |= nfa.transitions.get(q, {}).get(ch, set())
            if not moved:
                continue  # dead state: omitted
            target = frozenset(eps_closure(nfa, moved))
            if target not in ids:  # a new DFA state
                ids[target] = len(ids)
                dfa.states.add(ids[target])
                todo.append(target)
            dfa.transitions.setdefault(cur_id, {})[ch] = ids[target]

    return dfa

def build_token_dfa(spec: "TokenSpec") -> DFA:
    """Compile every token class of the spec into one combined DFA.

    Steps: compile each class regex to an NFA (regex_compiler), union the
    NFAs with a new start state and epsilon edges, then determinize with
    per-class labels and spec-order priority.
    """
    from .regex_compiler import compile_regex  #to avoid a circular import

    big = NFA(start=0, states={0})   # state 0 = the new common start state
    label_of: dict[int, str] = {}
    offset = 1                       # next free state number

    for tc in spec.tokens:
        part = compile_regex(tc.regex)
        # renumber: add `offset` to every state, so numbers never clash
        for q in part.states:
            big.states.add(q + offset)
        for q, arrows in part.transitions.items():
            for sym, targets in arrows.items():
                big.transitions.setdefault(q + offset, {}).setdefault(
                    sym, set()).update(t + offset for t in targets)
        big.alphabet |= part.alphabet
        # new start --eps--> start of this class
        big.transitions.setdefault(0, {}).setdefault(EPS, set()).add(
            part.start + offset)
        for a in part.accepts:
            label_of[a + offset] = tc.name
        offset += len(part.states)

    return determinize(big, label_of, spec.names)

def scan(dfa: DFA, spec: "TokenSpec", text: str) -> list[Token]:
    """Tokenize `text` by repeated maximal munch from the DFA start state.

    At each position: walk the DFA as far as possible, remember the last
    accepting label seen and its length; emit that Token (longest match);
    if the class has skip=true, discard instead. On no match, raise
    ScanError with the failing position. Must handle end-of-input while
    inside a token (e.g. text ending in an identifier).
    """
    skip = {tc.name for tc in spec.tokens if tc.skip} # {"WS"}
    tokens: list[Token] = []
    pos = 0
    n = len(text)

    while pos < n:
        # walk the DFA as far as possible from `pos`
        state = dfa.start
        last_label = None   # label of the last accepting state seen
        last_end = pos      # where that match ends (exclusive)
        i = pos
        while i < n:
            state = dfa.transitions.get(state, {}).get(text[i])
            if state is None:          # dead: cannot go further
                break
            i += 1
            label = dfa.accepts.get(state)
            if label is not None:      # remember the LAST accept (longest)
                last_label, last_end = label, i

        # no accept after reading at least one character -> error
        if last_label is None:
            raise ScanError(f"no token at position {pos}", pos)

        # word boundary: a token like "9" may not be glued to a word
        # character, so "9lives" is an error at position 1
        if (last_end < n and _is_word_char(text[last_end - 1])
                and _is_word_char(text[last_end])):
            raise ScanError(f"no token at position {last_end}", last_end)

        # emit the token (or drop it if its class is a skip class)
        if last_label not in skip:
            tokens.append(Token(last_label, text[pos:last_end], pos))
        pos = last_end

    return tokens


def _is_word_char(ch: str) -> bool:
    """Letters, digits and '_' are the characters of words/numbers."""
    return ch.isalnum() or ch == "_"