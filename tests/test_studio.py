"""Unit tests for deterministic LinkedIn tools and Streamlit AppTest UI."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from tools import analyze_linkedin_metrics, audit_linkedin_draft, lookup_hook_formulas, lookup_pedagogy_framework

APP_PATH = Path(__file__).resolve().parent.parent / "streamlit_app.py"


def test_analyze_linkedin_metrics_flags_cliches_and_fold() -> None:
    sample = (
        "Most RAG systems fail before retrieval even runs.\n\n"
        "In today's fast-paced digital world, naive chunking cuts code blocks in half.\n\n"
        "Use structure-aware splitting instead.\n\n"
        "#AI #RAG #Engineering"
    )
    m = analyze_linkedin_metrics(sample)
    assert m["hook_within_fold"] is True
    assert m["hook_chars"] == len("Most RAG systems fail before retrieval even runs.")
    assert m["hashtag_count"] == 3
    assert "in today's fast-paced" in m["cliche_hits"]


def test_tools_return_expected_guidance() -> None:
    ped = lookup_pedagogy_framework.invoke({"strategy": "myth_buster"})
    assert "Myth vs. Reality" in ped

    hooks = lookup_hook_formulas.invoke({"audience": "Engineering / Tech Leader"})
    assert "210 characters" in hooks

    audit = audit_linkedin_draft.invoke({"draft_text": "Short hook.\n\nBody text.\n\n#Tech #Learning #Python"})
    assert "OK" in audit


def test_streamlit_app_renders_and_runs_mocked_pipeline() -> None:
    fake_state = {
        "topic": "Test topic",
        "audience": "Practitioner / Builder",
        "format_choice": "Deep-dive post",
        "tone": "Practitioner & Crisp",
        "strict_review": False,
        "max_rewrites": 2,
        "strategy": "step_by_step_blueprint",
        "strategy_rationale": "Blueprint works well for builders.",
        "plan": [
            {"role": "Hook Strategist", "title": "Opening Hook", "instruction": "Write hook"},
            {"role": "Concept Architect", "title": "Core Model", "instruction": "Explain model"},
        ],
        "sections": ["### Hook Strategist — Opening Hook\nStrong hook here."],
        "draft_post": (
            "Stop splitting markdown docs blindly.\n\n"
            "Keep headings attached to their paragraphs so retrieval keeps full context.\n\n"
            "What chunking strategy worked best for you?\n\n"
            "#RAG #LLM #Engineering"
        ),
        "ab_hooks": [
            "Hook A: Most RAG failures start at chunking.",
            "Hook B: 3 chunking rules for cleaner retrieval.",
            "Hook C: Why 500-token fixed chunks break technical docs.",
        ],
        "hashtags": ["#RAG", "#LLM", "#Engineering"],
        "learning_takeaway": "Align chunk boundaries with document headings.",
        "votes": [
            {
                "round": 0,
                "reviewer": "Pedagogy Reviewer",
                "passed": True,
                "score": 9,
                "feedback": "Approved",
            },
            {
                "round": 0,
                "reviewer": "LinkedIn UX Reviewer",
                "passed": True,
                "score": 9,
                "feedback": "Approved",
            },
            {
                "round": 0,
                "reviewer": "Anti-Fluff & Accuracy Reviewer",
                "passed": True,
                "score": 9,
                "feedback": "Approved",
            },
        ],
        "rewrites": 0,
        "verdict": "PASS",
        "trace": [
            {"stage": "Level 1 · Router", "detail": "Selected step_by_step_blueprint."},
            {"stage": "Level 2 · Review Tally", "detail": "Round 1: 3/3 -> PASS"},
        ],
    }

    def fake_stream(*args, **kwargs):
        yield "router", {"trace": [fake_state["trace"][0]]}, fake_state
        yield "tally", {"trace": [fake_state["trace"][1]]}, fake_state

    with patch("graph.stream_edu_studio", side_effect=fake_stream):
        at = AppTest.from_file(APP_PATH, default_timeout=15).run()
        assert not at.exception
        at.form_submit_button[0].click().run()
        assert not at.exception
        assert at.session_state["last_result"]["verdict"] == "PASS"
        assert at.metric[0].value == "PASS"

        at.segmented_control(key="workspace_view").set_value("Review panel & trace").run()
        assert not at.exception
        assert len(at.dataframe[0].value) == 3

        at.segmented_control(key="workspace_view").set_value("Architecture").run()
        assert not at.exception
        assert len(at.table[0].value) == 4
