"""Harness self-evolution: every failure can yield two changes, a kernel fix and a tool fix.

1. corpus   — keep the concrete failing kernel, its parent and the diff (not a prose lesson).
2. propose  — an agent reads that evidence and drafts a verifier rule plus fixtures.
3. gate     — the rule must flag the preserved failure, and stay silent on good fixtures and on
              every kernel known to be correct. It runs in a child interpreter.
4. accept   — a human installs it; its fixtures become permanent regression tests.
5. stats    — later rounds show whether the rule's warnings predicted real GPU failures.
"""
