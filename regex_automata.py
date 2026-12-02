"""Regex to NFA, DFA, Minimized DFA converter and string matcher.

Supports:
- Literals and escaped literals (e.g., \\*, \\+, \\|, \\(, \\), \\\\)
- Epsilon literal via '\\e' or 'ε'
- Alternation: |
- Concatenation (implicit)
- Grouping: ( ... )
- Kleene Star: * (0 or more)
- Kleene Plus: + (1 or more)

Algorithms:
- Shunting-Yard algorithm for infix-to-postfix regex conversion
- Thompson's construction for NFA
- Subset construction (powerset construction) for NFA -> DFA
- Partition refinement (Moore/Hopcroft style) for DFA minimization
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass, field
import sys
from typing import Dict, FrozenSet, Iterable, List, Optional, Set, Tuple


EPSILON = "ε"
EMPTY_SET = "∅"


def configure_console_encoding() -> None:
    """Ensure stdout/stderr support UTF-8 symbols when possible."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


# ---------------------------------------------------------------------------
# 1. Regex Lexing & Infix-to-Postfix (Shunting-Yard)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Token:
    kind: str  # CHAR, EPSILON, LPAREN, RPAREN, UNION, CONCAT, STAR, PLUS
    value: str


_PRECEDENCE = {
    "UNION": 1,
    "CONCAT": 2,
    "STAR": 3,
    "PLUS": 3,
}


def tokenize_regex(pattern: str) -> List[Token]:
    """Convert a regex string into a list of tokens with validation."""
    if not pattern:
        raise ValueError("Regular expression cannot be empty.")

    raw_tokens: List[Token] = []
    i = 0
    n = len(pattern)

    while i < n:
        ch = pattern[i]
        if ch == "\\":
            if i + 1 >= n:
                raise ValueError("Trailing backslash '\\' at end of regex.")
            nxt = pattern[i + 1]
            if nxt == "e":
                raw_tokens.append(Token("EPSILON", EPSILON))
            else:
                raw_tokens.append(Token("CHAR", nxt))
            i += 2
        elif ch == "(":
            raw_tokens.append(Token("LPAREN", ch))
            i += 1
        elif ch == ")":
            raw_tokens.append(Token("RPAREN", ch))
            i += 1
        elif ch == "|":
            raw_tokens.append(Token("UNION", ch))
            i += 1
        elif ch == "*":
            raw_tokens.append(Token("STAR", ch))
            i += 1
        elif ch == "+":
            raw_tokens.append(Token("PLUS", ch))
            i += 1
        elif ch == EPSILON:
            raw_tokens.append(Token("EPSILON", EPSILON))
            i += 1
        else:
            raw_tokens.append(Token("CHAR", ch))
            i += 1

    # Validate token adjacency and parentheses balance
    depth = 0
    can_end_expr = {"CHAR", "EPSILON", "RPAREN", "STAR", "PLUS"}
    can_start_expr = {"CHAR", "EPSILON", "LPAREN"}

    for idx, tok in enumerate(raw_tokens):
        if tok.kind == "LPAREN":
            depth += 1
        elif tok.kind == "RPAREN":
            depth -= 1
            if depth < 0:
                raise ValueError(f"Unmatched ')' at token index {idx}.")
            if idx == 0 or raw_tokens[idx - 1].kind in {"LPAREN", "UNION"}:
                raise ValueError("Empty sub-expression before ')'.")
        elif tok.kind == "UNION":
            if idx == 0 or raw_tokens[idx - 1].kind in {"LPAREN", "UNION"}:
                raise ValueError("Missing left operand for '|'.")
            if idx == len(raw_tokens) - 1:
                raise ValueError("Missing right operand for '|'.")
        elif tok.kind in {"STAR", "PLUS"}:
            if idx == 0 or raw_tokens[idx - 1].kind not in can_end_expr:
                raise ValueError(f"Unary operator '{tok.value}' has no operand.")

    if depth != 0:
        raise ValueError("Unclosed '(' in regular expression.")

    # Insert explicit concatenation tokens
    tokens_with_concat: List[Token] = []
    for idx, tok in enumerate(raw_tokens):
        if idx > 0:
            prev = raw_tokens[idx - 1]
            if prev.kind in can_end_expr and tok.kind in can_start_expr:
                tokens_with_concat.append(Token("CONCAT", "."))
        tokens_with_concat.append(tok)

    return tokens_with_concat


def regex_to_postfix(pattern: str) -> List[Token]:
    """Convert an infix regex string into postfix token order."""
    tokens = tokenize_regex(pattern)
    output: List[Token] = []
    op_stack: List[Token] = []

    for tok in tokens:
        if tok.kind in {"CHAR", "EPSILON"}:
            output.append(tok)
        elif tok.kind in {"STAR", "PLUS"}:
            # Postfix unary operators have highest precedence; emit directly.
            output.append(tok)
        elif tok.kind == "LPAREN":
            op_stack.append(tok)
        elif tok.kind == "RPAREN":
            while op_stack and op_stack[-1].kind != "LPAREN":
                output.append(op_stack.pop())
            if not op_stack or op_stack[-1].kind != "LPAREN":
                raise ValueError("Mismatched parentheses in regular expression.")
            op_stack.pop()
        elif tok.kind in {"CONCAT", "UNION"}:
            prec = _PRECEDENCE[tok.kind]
            while (
                op_stack
                and op_stack[-1].kind != "LPAREN"
                and _PRECEDENCE[op_stack[-1].kind] >= prec
            ):
                output.append(op_stack.pop())
            op_stack.append(tok)
        else:
            raise ValueError(f"Unexpected token: {tok}")

    while op_stack:
        top = op_stack.pop()
        if top.kind in {"LPAREN", "RPAREN"}:
            raise ValueError("Mismatched parentheses in regular expression.")
        output.append(top)

    return output


# ---------------------------------------------------------------------------
# 2. NFA Construction (Thompson's Algorithm)
# ---------------------------------------------------------------------------

@dataclass
class _NFAFragment:
    start: int
    accept: int


@dataclass
class NFA:
    states: List[str]
    alphabet: List[str]
    start: str
    accept_states: Set[str]
    transitions: Dict[str, Dict[str, Set[str]]]

    def epsilon_closure(self, state_set: Iterable[str]) -> FrozenSet[str]:
        """Return the epsilon-closure of a set of NFA states."""
        closure: Set[str] = set(state_set)
        stack: List[str] = list(closure)
        while stack:
            current = stack.pop()
            for nxt in self.transitions.get(current, {}).get(EPSILON, ()):
                if nxt not in closure:
                    closure.add(nxt)
                    stack.append(nxt)
        return frozenset(closure)

    def move(self, state_set: Iterable[str], symbol: str) -> Set[str]:
        """Return NFA states reachable from state_set via symbol."""
        result: Set[str] = set()
        for state in state_set:
            result.update(self.transitions.get(state, {}).get(symbol, ()))
        return result

    def accepts(self, word: str) -> bool:
        """Simulate the NFA directly on an input word."""
        current = self.epsilon_closure({self.start})
        for ch in word:
            if ch not in self.alphabet:
                return False
            current = self.epsilon_closure(self.move(current, ch))
            if not current:
                return False
        return any(s in self.accept_states for s in current)


def build_nfa(pattern: str) -> NFA:
    """Build an NFA from a regex using Thompson's construction."""
    postfix = regex_to_postfix(pattern)

    next_id = 0
    raw_transitions: Dict[int, Dict[str, Set[int]]] = {}
    alphabet_set: Set[str] = set()

    def new_state() -> int:
        nonlocal next_id
        sid = next_id
        next_id += 1
        raw_transitions[sid] = {}
        return sid

    def add_edge(src: int, symbol: str, dst: int) -> None:
        raw_transitions.setdefault(src, {}).setdefault(symbol, set()).add(dst)

    stack: List[_NFAFragment] = []

    for tok in postfix:
        if tok.kind == "CHAR":
            alphabet_set.add(tok.value)
            s, t = new_state(), new_state()
            add_edge(s, tok.value, t)
            stack.append(_NFAFragment(s, t))

        elif tok.kind == "EPSILON":
            s, t = new_state(), new_state()
            add_edge(s, EPSILON, t)
            stack.append(_NFAFragment(s, t))

        elif tok.kind == "CONCAT":
            if len(stack) < 2:
                raise ValueError("Invalid regex: insufficient operands for concatenation.")
            right = stack.pop()
            left = stack.pop()
            # Merge left.accept with right.start (invariant: left.accept has no
            # outgoing edges and right.start has no incoming edges).
            for sym, targets in raw_transitions.pop(right.start, {}).items():
                for tgt in targets:
                    add_edge(left.accept, sym, tgt)
            stack.append(_NFAFragment(left.start, right.accept))

        elif tok.kind == "UNION":
            if len(stack) < 2:
                raise ValueError("Invalid regex: insufficient operands for '|'.")
            right = stack.pop()
            left = stack.pop()
            s, t = new_state(), new_state()
            add_edge(s, EPSILON, left.start)
            add_edge(s, EPSILON, right.start)
            add_edge(left.accept, EPSILON, t)
            add_edge(right.accept, EPSILON, t)
            stack.append(_NFAFragment(s, t))

        elif tok.kind == "STAR":
            if not stack:
                raise ValueError("Invalid regex: missing operand for '*'.")
            frag = stack.pop()
            s, t = new_state(), new_state()
            add_edge(s, EPSILON, frag.start)
            add_edge(s, EPSILON, t)
            add_edge(frag.accept, EPSILON, frag.start)
            add_edge(frag.accept, EPSILON, t)
            stack.append(_NFAFragment(s, t))

        elif tok.kind == "PLUS":
            if not stack:
                raise ValueError("Invalid regex: missing operand for '+'.")
            frag = stack.pop()
            s, t = new_state(), new_state()
            add_edge(s, EPSILON, frag.start)
            add_edge(frag.accept, EPSILON, frag.start)
            add_edge(frag.accept, EPSILON, t)
            stack.append(_NFAFragment(s, t))

    if len(stack) != 1:
        raise ValueError("Invalid regular expression.")

    frag = stack.pop()
    alphabet = sorted(alphabet_set)

    # Renumber reachable states sequentially (q0, q1, ...) in BFS order
    ordered_ids: List[int] = []
    visited: Set[int] = {frag.start}
    queue: deque[int] = deque([frag.start])
    symbol_order = alphabet + [EPSILON]

    while queue:
        curr = queue.popleft()
        ordered_ids.append(curr)
        edges = raw_transitions.get(curr, {})
        for sym in symbol_order:
            for nxt in sorted(edges.get(sym, ())):
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)

    id_to_name = {sid: f"q{idx}" for idx, sid in enumerate(ordered_ids)}
    states = [id_to_name[sid] for sid in ordered_ids]
    transitions: Dict[str, Dict[str, Set[str]]] = {}

    for sid in ordered_ids:
        src_name = id_to_name[sid]
        transitions[src_name] = {}
        for sym, targets in raw_transitions.get(sid, {}).items():
            mapped = {id_to_name[t] for t in targets if t in id_to_name}
            if mapped:
                transitions[src_name][sym] = mapped

    return NFA(
        states=states,
        alphabet=alphabet,
        start=id_to_name[frag.start],
        accept_states={id_to_name[frag.accept]},
        transitions=transitions,
    )


# ---------------------------------------------------------------------------
# 3. DFA (Subset Construction) & DFA Minimization
# ---------------------------------------------------------------------------

@dataclass
class DFA:
    states: List[str]
    alphabet: List[str]
    start: str
    accept_states: Set[str]
    transitions: Dict[str, Dict[str, str]]
    state_labels: Dict[str, str] = field(default_factory=dict)

    def accepts(self, word: str) -> bool:
        """Return True if the DFA accepts the given word."""
        accepted, _ = self.simulate(word)
        return accepted

    def simulate(self, word: str) -> Tuple[bool, List[Tuple[str, str, Optional[str]]]]:
        """Simulate the DFA on word and return (accepted, trace_steps)."""
        current = self.start
        trace: List[Tuple[str, str, Optional[str]]] = []

        for ch in word:
            if ch not in self.alphabet:
                trace.append((current, ch, None))
                return False, trace
            nxt = self.transitions[current][ch]
            trace.append((current, ch, nxt))
            current = nxt

        return (current in self.accept_states), trace


def _format_state_set(nfa_states: Iterable[str], nfa_order: Dict[str, int]) -> str:
    items = sorted(nfa_states, key=lambda s: nfa_order.get(s, 0))
    if not items:
        return EMPTY_SET
    return "{" + ", ".join(items) + "}"


def nfa_to_dfa(nfa: NFA) -> DFA:
    """Convert an NFA into a complete DFA using subset construction."""
    nfa_order = {name: idx for idx, name in enumerate(nfa.states)}
    start_subset = nfa.epsilon_closure({nfa.start})

    subset_to_name: Dict[FrozenSet[str], str] = {}
    ordered_subsets: List[FrozenSet[str]] = []
    queue: deque[FrozenSet[str]] = deque()

    def get_or_create_state(subset: FrozenSet[str]) -> str:
        if subset not in subset_to_name:
            name = f"D{len(ordered_subsets)}"
            subset_to_name[subset] = name
            ordered_subsets.append(subset)
            queue.append(subset)
        return subset_to_name[subset]

    start_name = get_or_create_state(start_subset)
    raw_transitions: Dict[str, Dict[str, str]] = {}

    while queue:
        curr_subset = queue.popleft()
        curr_name = subset_to_name[curr_subset]
        raw_transitions[curr_name] = {}

        for sym in nfa.alphabet:
            next_subset = nfa.epsilon_closure(nfa.move(curr_subset, sym))
            next_name = get_or_create_state(next_subset)
            raw_transitions[curr_name][sym] = next_name

    states = [subset_to_name[s] for s in ordered_subsets]
    accept_states = {
        subset_to_name[s]
        for s in ordered_subsets
        if any(q in nfa.accept_states for q in s)
    }
    state_labels = {}
    for s in ordered_subsets:
        name = subset_to_name[s]
        label = _format_state_set(s, nfa_order)
        if not s:
            label = f"{EMPTY_SET} (Dead)"
        state_labels[name] = label

    return DFA(
        states=states,
        alphabet=list(nfa.alphabet),
        start=start_name,
        accept_states=accept_states,
        transitions=raw_transitions,
        state_labels=state_labels,
    )


def minimize_dfa(dfa: DFA) -> DFA:
    """Minimize a complete DFA using partition refinement."""
    # Find reachable states via BFS from start
    reachable_set: Set[str] = {dfa.start}
    bfs: deque[str] = deque([dfa.start])
    while bfs:
        curr = bfs.popleft()
        for sym in dfa.alphabet:
            nxt = dfa.transitions[curr][sym]
            if nxt not in reachable_set:
                reachable_set.add(nxt)
                bfs.append(nxt)

    dfa_order = {s: idx for idx, s in enumerate(dfa.states)}
    reachable = sorted(reachable_set, key=lambda s: dfa_order[s])

    accept_group = tuple(s for s in reachable if s in dfa.accept_states)
    non_accept_group = tuple(s for s in reachable if s not in dfa.accept_states)

    partitions: List[Tuple[str, ...]] = [
        g for g in (accept_group, non_accept_group) if g
    ]

    while True:
        state_to_group: Dict[str, int] = {}
        for group_idx, group in enumerate(partitions):
            for s in group:
                state_to_group[s] = group_idx

        new_partitions: List[Tuple[str, ...]] = []
        for group in partitions:
            buckets: Dict[Tuple[int, ...], List[str]] = {}
            for s in group:
                signature = tuple(
                    state_to_group[dfa.transitions[s][sym]]
                    for sym in dfa.alphabet
                )
                buckets.setdefault(signature, []).append(s)
            for bucket in buckets.values():
                new_partitions.append(tuple(bucket))

        if len(new_partitions) == len(partitions):
            break
        partitions = new_partitions

    # Order groups via BFS from the group containing dfa.start so M0 is start
    state_to_group = {}
    for group_idx, group in enumerate(partitions):
        for s in group:
            state_to_group[s] = group_idx

    start_group = state_to_group[dfa.start]
    ordered_groups: List[int] = [start_group]
    seen_groups: Set[int] = {start_group}
    group_queue: deque[int] = deque([start_group])

    while group_queue:
        g_idx = group_queue.popleft()
        rep = partitions[g_idx][0]
        for sym in dfa.alphabet:
            nxt_state = dfa.transitions[rep][sym]
            nxt_group = state_to_group[nxt_state]
            if nxt_group not in seen_groups:
                seen_groups.add(nxt_group)
                ordered_groups.append(nxt_group)
                group_queue.append(nxt_group)

    group_to_name = {
        g_idx: f"M{pos}" for pos, g_idx in enumerate(ordered_groups)
    }

    min_states = [group_to_name[g_idx] for g_idx in ordered_groups]
    min_accept: Set[str] = set()
    min_transitions: Dict[str, Dict[str, str]] = {}
    min_labels: Dict[str, str] = {}

    for g_idx in ordered_groups:
        m_name = group_to_name[g_idx]
        members = partitions[g_idx]
        rep = members[0]

        if rep in dfa.accept_states:
            min_accept.add(m_name)

        min_transitions[m_name] = {
            sym: group_to_name[state_to_group[dfa.transitions[rep][sym]]]
            for sym in dfa.alphabet
        }

        is_dead = (
            m_name not in min_accept
            and all(min_transitions[m_name][sym] == m_name for sym in dfa.alphabet)
        )
        member_str = "{" + ", ".join(members) + "}"
        if is_dead and dfa.alphabet:
            min_labels[m_name] = f"{member_str} (Dead)"
        else:
            min_labels[m_name] = member_str

    return DFA(
        states=min_states,
        alphabet=list(dfa.alphabet),
        start=group_to_name[start_group],
        accept_states=min_accept,
        transitions=min_transitions,
        state_labels=min_labels,
    )


# ---------------------------------------------------------------------------
# 4. Clean Output Formatting & Legacy Table Formatting
# ---------------------------------------------------------------------------

_HEADER_WIDTH = 32


def _section_header(title: str) -> str:
    bar = "=" * _HEADER_WIDTH
    return f"{bar}\n{title.center(_HEADER_WIDTH).rstrip()}\n{bar}"


def _ordered_accept_states(accept_states: Set[str], ordered_states: List[str]) -> List[str]:
    order_index = {s: idx for idx, s in enumerate(ordered_states)}
    return sorted(accept_states, key=lambda s: order_index.get(s, len(ordered_states)))


def format_nfa(nfa: NFA) -> str:
    """Format the NFA in a clean, minimal state-and-transition layout."""
    nfa_order = {s: idx for idx, s in enumerate(nfa.states)}
    accept_sorted = _ordered_accept_states(nfa.accept_states, nfa.states)
    accept_label = "Accept State" if len(accept_sorted) == 1 else "Accept States"

    lines = [
        _section_header("NFA"),
        f"Start State: {nfa.start}",
        f"{accept_label}: {', '.join(accept_sorted) if accept_sorted else '(none)'}",
        "",
    ]

    symbol_order = list(nfa.alphabet) + [EPSILON]
    has_transitions = False
    for state in nfa.states:
        state_edges = nfa.transitions.get(state, {})
        for sym in symbol_order:
            targets = state_edges.get(sym)
            if targets:
                has_transitions = True
                ordered = sorted(targets, key=lambda s: nfa_order.get(s, 0))
                lines.append(f"{state} --{sym}--> {', '.join(ordered)}")

    if not has_transitions:
        lines.append("(no transitions)")

    return "\n".join(lines)


def format_dfa(dfa: DFA, title: str = "DFA") -> str:
    """Format a DFA (or Minimized DFA) in a clean, minimal layout."""
    accept_sorted = _ordered_accept_states(dfa.accept_states, dfa.states)

    lines = [
        _section_header(title),
        f"Start State: {dfa.start}",
        f"Accept States: {', '.join(accept_sorted) if accept_sorted else '(none)'}",
        "",
    ]

    for idx, state in enumerate(dfa.states):
        if idx > 0:
            lines.append("")
        state_header = f"{state} (accept)" if state in dfa.accept_states else state
        lines.append(state_header)
        for sym in dfa.alphabet:
            lines.append(f"  --{sym}--> {dfa.transitions[state][sym]}")

    return "\n".join(lines)


def _render_table(headers: List[str], rows: List[List[str]]) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))

    sep = "+" + "+".join("-" * (w + 2) for w in widths) + "+"

    def format_row(cells: List[str]) -> str:
        padded = [f" {c.ljust(widths[i])} " for i, c in enumerate(cells)]
        return "|" + "|".join(padded) + "|"

    lines = [sep, format_row(headers), sep]
    for row in rows:
        lines.append(format_row(row))
    lines.append(sep)
    return "\n".join(lines)


def _state_marker(state: str, start: str, accept_states: Set[str]) -> str:
    prefix = ""
    if state == start:
        prefix += "->"
    if state in accept_states:
        prefix += "*"
    return f"{prefix:>3} {state}"


def format_nfa_table(nfa: NFA) -> str:
    """Format the NFA transition table and metadata as a string."""
    nfa_order = {s: idx for idx, s in enumerate(nfa.states)}
    has_epsilon = any(
        EPSILON in nfa.transitions.get(s, {}) for s in nfa.states
    )
    cols = list(nfa.alphabet) + ([EPSILON] if has_epsilon else [])
    headers = ["State"] + cols

    rows: List[List[str]] = []
    for state in nfa.states:
        row = [_state_marker(state, nfa.start, nfa.accept_states)]
        state_edges = nfa.transitions.get(state, {})
        for sym in cols:
            targets = state_edges.get(sym)
            if targets:
                ordered = sorted(targets, key=lambda s: nfa_order.get(s, 0))
                row.append("{" + ", ".join(ordered) + "}")
            else:
                row.append("-")
        rows.append(row)

    summary = [
        "=== NFA Transition Table (Thompson's Construction) ===",
        f"States       : {', '.join(nfa.states)} (Total: {len(nfa.states)})",
        f"Alphabet     : {', '.join(nfa.alphabet) if nfa.alphabet else '(empty)'}",
        f"Start State  : {nfa.start}",
        f"Accept State : {', '.join(sorted(nfa.accept_states))}",
        _render_table(headers, rows),
    ]
    return "\n".join(summary)


def format_dfa_table(dfa: DFA, title: str = "DFA Transition Table") -> str:
    """Format a DFA (or Minimized DFA) transition table and metadata."""
    headers = ["State", "Represents"] + list(dfa.alphabet)
    rows: List[List[str]] = []

    for state in dfa.states:
        label = dfa.state_labels.get(state, "-")
        row = [_state_marker(state, dfa.start, dfa.accept_states), label]
        for sym in dfa.alphabet:
            row.append(dfa.transitions[state][sym])
        rows.append(row)

    accept_sorted = sorted(
        dfa.accept_states,
        key=lambda s: dfa.states.index(s) if s in dfa.states else 0,
    )
    summary = [
        f"=== {title} ===",
        f"States        : {', '.join(dfa.states)} (Total: {len(dfa.states)})",
        f"Alphabet      : {', '.join(dfa.alphabet) if dfa.alphabet else '(empty)'}",
        f"Start State   : {dfa.start}",
        f"Accept States : {', '.join(accept_sorted) if accept_sorted else '(none)'}",
        _render_table(headers, rows),
    ]
    return "\n".join(summary)


# ---------------------------------------------------------------------------
# 5. Pipeline Runner, Demo & Interactive CLI
# ---------------------------------------------------------------------------

def compile_regex(pattern: str) -> Tuple[NFA, DFA, DFA]:
    """Compile a regex into (NFA, DFA, Minimized DFA)."""
    nfa = build_nfa(pattern)
    dfa = nfa_to_dfa(nfa)
    min_dfa = minimize_dfa(dfa)
    return nfa, dfa, min_dfa


def format_simulation_result(dfa: DFA, word: str) -> str:
    """Simulate a word on a DFA and format a readable trace and verdict."""
    accepted, trace = dfa.simulate(word)
    display_word = repr(word) if word else '"" (epsilon)'

    if not word:
        path = f"{dfa.start}"
    else:
        parts = [dfa.start]
        for src, ch, nxt in trace:
            if nxt is None:
                parts.append(f"--({ch} not in alphabet)--> REJECT")
                break
            parts.append(f"--{ch}--> {nxt}")
        path = " ".join(parts)

    verdict = "ACCEPTED" if accepted else "REJECTED"
    return f"  Input {display_word:<16} => {verdict:<8} | Trace: {path}"


_AUTOMATON_MODES: Dict[str, Tuple[str, str]] = {
    "1": ("all", "All (NFA, DFA, Minimized DFA)"),
    "2": ("nfa", "NFA"),
    "3": ("dfa", "DFA"),
    "4": ("min_dfa", "Minimized DFA"),
}


def print_automata(nfa: NFA, dfa: DFA, min_dfa: DFA) -> None:
    """Print NFA, DFA, and Minimized DFA in the clean minimal format."""
    print(format_nfa(nfa))
    print()
    print(format_dfa(dfa, title="DFA"))
    print()
    print(format_dfa(min_dfa, title="MINIMIZED DFA"))


def format_test_result(
    word: str,
    mode: str,
    nfa: NFA,
    dfa: DFA,
    min_dfa: DFA,
) -> str:
    """Evaluate a test string on the selected automaton mode and format results."""
    def verdict(accepted: bool) -> str:
        return "ACCEPTED" if accepted else "REJECTED"

    if mode == "nfa":
        return f"Result: {verdict(nfa.accepts(word))}"
    if mode == "dfa":
        return f"Result: {verdict(dfa.accepts(word))}"
    if mode == "min_dfa":
        return f"Result: {verdict(min_dfa.accepts(word))}"
    if mode == "all":
        return "\n".join([
            f"NFA           : {verdict(nfa.accepts(word))}",
            f"DFA           : {verdict(dfa.accepts(word))}",
            f"Minimized DFA : {verdict(min_dfa.accepts(word))}",
        ])
    raise ValueError(f"Unsupported test mode: {mode}")


def _select_test_mode() -> str:
    """Prompt the user to choose which automaton to test, or 'back'/'exit'."""
    print("Select automaton to test:")
    for key, (_, label) in _AUTOMATON_MODES.items():
        print(f"  {key}. {label}")

    while True:
        try:
            choice = input("\nChoice [1]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return "exit"

        if not choice:
            choice = "1"
        if choice in {"back", "exit"}:
            return choice
        if choice in _AUTOMATON_MODES:
            mode, label = _AUTOMATON_MODES[choice]
            print(f"Testing: {label}")
            print("Press Enter for empty string; type 'mode', 'back', or 'exit'.\n")
            return mode

        print("Invalid choice. Enter 1-4, 'back', or 'exit'.")


def run_case(pattern: str, test_words: List[str]) -> None:
    """Compile a regex, display NFA/DFA/Min-DFA, and test any provided strings."""
    nfa, dfa, min_dfa = compile_regex(pattern)
    print(f"Regular Expression: {pattern}\n")
    print_automata(nfa, dfa, min_dfa)

    if test_words:
        print()
        print(_section_header("STRING TEST"))
        print()
        for word in test_words:
            display_word = word if word else '"" (empty)'
            print(f"Test string: {display_word}")
            print(format_test_result(word, "all", nfa, dfa, min_dfa))
            print()


def run_demo() -> None:
    """Run built-in demo examples."""
    cases = [
        (
            "(1*01*01*)*",
            ["", "1", "00", "0011", "0101", "000", "111"],
        ),
        (
            "((a)(ab))|((aa)(ab))",
            ["aab", "aaab", "ab", "aa", "aaaab", ""],
        ),
        (
            "a(a|b)+b",
            ["aab", "abb", "aaabbb", "ab", "baab", "a", ""],
        ),
    ]
    for pattern, words in cases:
        run_case(pattern, words)


def interactive_cli() -> None:
    """Interactive prompt for entering a regex and testing strings."""
    print("Regex to Automata Converter (type 'exit' to quit)\n")

    while True:
        try:
            pattern = input("Enter Regular Expression: ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not pattern:
            print("Regular expression cannot be empty.\n")
            continue
        if pattern.lower() in {"exit", "quit"}:
            break

        try:
            nfa, dfa, min_dfa = compile_regex(pattern)
        except ValueError as exc:
            print(f"Invalid Regular Expression: {exc}\n")
            continue

        print()
        print_automata(nfa, dfa, min_dfa)
        print()
        print(_section_header("STRING TEST"))

        mode = _select_test_mode()
        if mode == "exit":
            return
        if mode == "back":
            print()
            continue

        while True:
            try:
                word = input("Enter a test string: ")
            except (EOFError, KeyboardInterrupt):
                return

            cmd = word.strip().lower()
            if cmd == "exit":
                return
            if cmd == "back":
                print()
                break
            if cmd == "mode":
                print()
                mode = _select_test_mode()
                if mode == "exit":
                    return
                if mode == "back":
                    print()
                    break
                continue

            print()
            print(format_test_result(word, mode, nfa, dfa, min_dfa))
            print()


def main(argv: Optional[List[str]] = None) -> int:
    configure_console_encoding()

    parser = argparse.ArgumentParser(
        description="Convert a regex to NFA, DFA, and Minimized DFA, and test input strings."
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run built-in demo examples (including the doctor's two examples).",
    )
    parser.add_argument(
        "-r",
        "--regex",
        help="Regular expression to compile.",
    )
    parser.add_argument(
        "-t",
        "--test",
        action="append",
        default=[],
        help="Test string against the compiled regex (can be passed multiple times).",
    )

    args = parser.parse_args(argv)

    if args.demo:
        run_demo()
        return 0

    if args.regex is not None:
        try:
            run_case(args.regex, args.test)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        return 0

    interactive_cli()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
