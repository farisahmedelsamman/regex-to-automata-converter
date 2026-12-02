"""Unit tests for regex_automata.py."""

import contextlib
import io
import itertools
import re
import unittest
from unittest.mock import patch

from regex_automata import (
    build_nfa,
    compile_regex,
    format_dfa,
    format_dfa_table,
    format_nfa,
    format_nfa_table,
    format_test_result,
    interactive_cli,
    minimize_dfa,
    nfa_to_dfa,
)


def all_strings(alphabet: str, max_len: int):
    for length in range(max_len + 1):
        for combo in itertools.product(alphabet, repeat=length):
            yield "".join(combo)


class TestRegexAutomata(unittest.TestCase):
    def assert_matches_python_re(self, pattern: str, alphabet: str, max_len: int = 6):
        nfa, dfa, min_dfa = compile_regex(pattern)
        # Convert our regex syntax (using \e/ε if any) to Python re for oracle check
        py_re = re.compile(pattern)
        for word in all_strings(alphabet, max_len):
            expected = py_re.fullmatch(word) is not None
            self.assertEqual(
                nfa.accepts(word),
                expected,
                f"NFA mismatch for {pattern!r} on {word!r}",
            )
            self.assertEqual(
                dfa.accepts(word),
                expected,
                f"DFA mismatch for {pattern!r} on {word!r}",
            )
            self.assertEqual(
                min_dfa.accepts(word),
                expected,
                f"MinDFA mismatch for {pattern!r} on {word!r}",
            )
        return nfa, dfa, min_dfa

    def test_doctor_example_1_even_zeros(self):
        _, _, min_dfa = self.assert_matches_python_re("(1*01*01*)*", "01", max_len=6)
        # L = {ε} U {w : #0(w) >= 2 and even} has 4 Myhill-Nerode classes:
        # start (ε), non-empty 0-zeros (1+), odd 0s, positive even 0s.
        self.assertEqual(len(min_dfa.states), 4)
        self.assertTrue(min_dfa.accepts(""))
        self.assertFalse(min_dfa.accepts("1"))
        self.assertTrue(min_dfa.accepts("00"))

        # By contrast, 1*(01*01*)* accepts all strings with an even number of 0s (2 states).
        _, _, min_even = self.assert_matches_python_re("1*(01*01*)*", "01", max_len=6)
        self.assertEqual(len(min_even.states), 2)

    def test_doctor_example_2_aab_or_aaab(self):
        _, dfa, min_dfa = self.assert_matches_python_re(
            "((a)(ab))|((aa)(ab))", "ab", max_len=6
        )
        self.assertTrue(min_dfa.accepts("aab"))
        self.assertTrue(min_dfa.accepts("aaab"))
        self.assertFalse(min_dfa.accepts("ab"))
        self.assertFalse(min_dfa.accepts("aaaab"))
        self.assertLessEqual(len(min_dfa.states), len(dfa.states))

    def test_plus_operator_and_minimization(self):
        self.assert_matches_python_re("a(a|b)+b", "ab", max_len=6)
        self.assert_matches_python_re("(0+1)+", "01", max_len=6)
        self.assert_matches_python_re("(a|b)+abb", "ab", max_len=6)

        _, _, min_star = compile_regex("(a|b)*")
        self.assertEqual(len(min_star.states), 1)

        _, _, min_plus = compile_regex("a+")
        self.assertEqual(len(min_plus.states), 2)
        self.assertFalse(min_plus.accepts(""))
        self.assertTrue(min_plus.accepts("a"))
        self.assertTrue(min_plus.accepts("aaaa"))

    def test_rejects_unknown_alphabet_symbol(self):
        nfa, dfa, min_dfa = compile_regex("(0|1)+")
        for machine in (nfa, dfa, min_dfa):
            self.assertFalse(machine.accepts("012"))
            self.assertFalse(machine.accepts("a"))

    def test_escaped_characters_and_epsilon(self):
        nfa, dfa, min_dfa = compile_regex(r"a\+b|\e")
        for machine in (nfa, dfa, min_dfa):
            self.assertTrue(machine.accepts("a+b"))
            self.assertTrue(machine.accepts(""))
            self.assertFalse(machine.accepts("ab"))
            self.assertFalse(machine.accepts("aaab"))

    def test_invalid_regex_raises_value_error(self):
        bad_patterns = ["", "()", "(a", "a)", "*a", "+a", "|a", "a|", "a||b", "a(|b)"]
        for bad in bad_patterns:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    build_nfa(bad)

    def test_table_formatting_contains_metadata(self):
        nfa, dfa, min_dfa = compile_regex("(1*01*01*)*")
        nfa_txt = format_nfa_table(nfa)
        dfa_txt = format_dfa_table(dfa, title="DFA Transition Table")
        min_txt = format_dfa_table(min_dfa, title="Minimized DFA Transition Table")

        self.assertIn("Start State", nfa_txt)
        self.assertIn("Accept State", nfa_txt)
        self.assertIn("D0", dfa_txt)
        self.assertIn("M0", min_txt)

    def test_clean_formatting_output(self):
        nfa, dfa, min_dfa = compile_regex("(1*01*01*)*")
        nfa_txt = format_nfa(nfa)
        dfa_txt = format_dfa(dfa, title="DFA")
        min_txt = format_dfa(min_dfa, title="MINIMIZED DFA")

        self.assertIn("Start State: q0", nfa_txt)
        self.assertIn("Accept State: q2", nfa_txt)
        self.assertIn("q0 --ε--> q1, q2", nfa_txt)
        self.assertNotIn("+--", nfa_txt)

        self.assertIn("Start State: D0", dfa_txt)
        self.assertIn("Accept States: D0, D3, D5", dfa_txt)
        self.assertIn("D0 (accept)\n  --0--> D1\n  --1--> D2", dfa_txt)
        self.assertNotIn("+--", dfa_txt)

        self.assertIn("Start State: M0", min_txt)
        self.assertIn("Accept States: M0, M3", min_txt)
        self.assertIn("M0 (accept)\n  --0--> M1\n  --1--> M2", min_txt)
        self.assertNotIn("+--", min_txt)

    def test_string_testing_modes_agree_on_all_required_inputs(self):
        nfa, dfa, min_dfa = compile_regex("(1*01*01*)*")
        expected = {
            "": True,
            "1": False,
            "00": True,
            "0011": True,
            "0101": True,
            "000": False,
            "111": False,
        }
        for word, is_accepted in expected.items():
            verdict = "ACCEPTED" if is_accepted else "REJECTED"
            self.assertEqual(nfa.accepts(word), is_accepted)
            self.assertEqual(dfa.accepts(word), is_accepted)
            self.assertEqual(min_dfa.accepts(word), is_accepted)
            for mode in ("nfa", "dfa", "min_dfa"):
                self.assertEqual(
                    format_test_result(word, mode, nfa, dfa, min_dfa),
                    f"Result: {verdict}",
                )
            all_res = format_test_result(word, "all", nfa, dfa, min_dfa)
            self.assertIn(f"NFA           : {verdict}", all_res)
            self.assertIn(f"DFA           : {verdict}", all_res)
            self.assertIn(f"Minimized DFA : {verdict}", all_res)

    def test_interactive_cli_flow_modes_back_and_exit(self):
        inputs = [
            "(a",          # invalid regex
            "(1*01*01*)*", # valid regex
            "1",           # All mode
            "",            # empty string -> ACCEPTED
            "1",           # REJECTED
            "0011",        # ACCEPTED
            "mode",        # switch automaton
            "2",           # NFA only
            "0101",        # ACCEPTED
            "back",        # return to regex prompt
            "a+",          # second regex
            "4",           # Minimized DFA only
            "aa",          # ACCEPTED
            "exit",        # quit from string loop
        ]
        buf = io.StringIO()
        with patch("builtins.input", side_effect=inputs):
            with contextlib.redirect_stdout(buf):
                interactive_cli()

        output = buf.getvalue()
        self.assertIn("Invalid Regular Expression:", output)
        self.assertIn("Start State: q0", output)
        self.assertIn("Start State: D0", output)
        self.assertIn("Start State: M0", output)
        self.assertIn("STRING TEST", output)
        self.assertIn("NFA           : ACCEPTED", output)
        self.assertIn("Result: ACCEPTED", output)


if __name__ == "__main__":
    unittest.main()
