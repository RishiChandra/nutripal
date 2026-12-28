"""Tests for scripts/run_meals.py helpers that run without the API."""
from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def run_meals(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    import run_meals

    return run_meals


def test_piped_replies_that_run_out_leave_the_rest_unanswered(run_meals, monkeypatch):
    questions = [SimpleNamespace(question="Was that a gingerbread man?"),
                 SimpleNamespace(question="About how big was it?")]
    monkeypatch.setattr("sys.stdin", io.StringIO("yes, with icing\n"))
    assert run_meals.answer_in_terminal(questions) == ["yes, with icing", ""]
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    assert run_meals.answer_in_terminal(questions) is None
