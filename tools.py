"""Specialized domain tools and deterministic LinkedIn auditors for worker agents."""

from __future__ import annotations

import re
from typing import Any

from langchain_core.tools import tool

LINKEDIN_FOLD_LIMIT = 210

BANNED_AI_CLICHES = [
    "in today's fast-paced",
    "in today's digital",
    "game-changer",
    "game changer",
    "delve",
    "unlock the power",
    "unleash",
    "tapestry",
    "ever-evolving landscape",
    "revolutionize",
    "synergy",
    "paradigm shift",
    "buckle up",
    "let's dive in",
    "without further ado",
]

PEDAGOGY_FRAMEWORKS: dict[str, str] = {
    "myth_buster": (
        "Framework: Myth vs. Reality Reset\n"
        "1. Name the widespread misconception practitioners repeat.\n"
        "2. Show the exact failure mode where that advice breaks in production.\n"
        "3. Introduce the corrected mental model in one memorable sentence.\n"
        "4. Give a concrete before/after comparison readers can apply today."
    ),
    "step_by_step_blueprint": (
        "Framework: Concrete-to-Abstract Blueprint\n"
        "1. Start with a recognizable real-world bottleneck.\n"
        "2. Break the solution into 3-5 numbered, verb-first steps.\n"
        "3. Attach one specific rule of thumb or guardrail per step.\n"
        "4. End with a 60-second self-check readers can run on their own work."
    ),
    "mental_model": (
        "Framework: Feynman Anchor + Mechanics\n"
        "1. Anchor the concept to an everyday physical or workplace analogy.\n"
        "2. Translate the analogy directly into the real technical/domain mechanism.\n"
        "3. Highlight the boundary where the analogy stops holding.\n"
        "4. Show one tangible decision that changes once you hold this model."
    ),
    "case_study_breakdown": (
        "Framework: Worked Example Teardown\n"
        "1. State the exact starting constraint and measurable stakes.\n"
        "2. Walk through the naive attempt and why it fell short.\n"
        "3. Show the key architectural or strategic pivot.\n"
        "4. Summarize the transferable lesson as a reusable heuristic."
    ),
}

HOOK_FORMULAS: dict[str, str] = {
    "Beginner / Student": (
        "Audience: Beginner / Student\n"
        "- Contrarian Simplifier: 'Most tutorials explain [X] backward. Here is the 3-step picture I wish I had on day 1:'\n"
        "- Honest Mistake: 'I spent 3 weeks confused by [X] until one 2-line mental model clicked.'\n"
        "- Analogy Hook: 'Think of [X] like [everyday object]—once you see it, [topic] stops feeling scary.'\n"
        "Rule: Keep hook + line 2 under 210 characters so the payoff sits right above '...see more'."
    ),
    "Practitioner / Builder": (
        "Audience: Practitioner / Builder\n"
        "- Failure Mode Hook: '90% of [X] bugs happen before a single line of [Y] runs. Here is why:'\n"
        "- Specific Number + Lesson: 'We cut [metric] in half by changing one assumption about [X]:'\n"
        "- Before/After Teardown: 'Stop doing [common habit] for [X]. Do [specific pattern] instead:'\n"
        "Rule: Lead with concrete tension, stay under 210 characters before the fold."
    ),
    "Engineering / Tech Leader": (
        "Audience: Engineering / Tech Leader\n"
        "- Tradeoff Hook: 'Your team does not have a [X] problem. It has a [hidden root cause] problem.'\n"
        "- Decision Rubric: 'Before approving [X], ask these 3 uncomfortable questions:'\n"
        "- Quiet Cost Hook: 'The hidden tax of [common practice] shows up 6 months later as [symptom].'\n"
        "Rule: Focus on second-order tradeoffs and stay crisp under 210 characters."
    ),
}


def analyze_linkedin_metrics(text: str) -> dict[str, Any]:
    """Compute deterministic LinkedIn readability, fold, and anti-fluff metrics."""
    cleaned = text.strip()
    if not cleaned:
        return {
            "total_chars": 0,
            "word_count": 0,
            "hook_text": "",
            "hook_chars": 0,
            "hook_within_fold": True,
            "paragraph_count": 0,
            "max_paragraph_words": 0,
            "hashtag_count": 0,
            "cliche_hits": [],
        }

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", cleaned) if p.strip()]
    first_para = paragraphs[0] if paragraphs else cleaned
    # LinkedIn truncates roughly around 210 chars before "...see more"
    hook_chars = len(first_para)
    hashtags = re.findall(r"(?:^|\s)(#[A-Za-z][A-Za-z0-9_]{1,40})", cleaned)
    lowered = cleaned.lower()
    cliche_hits = [phrase for phrase in BANNED_AI_CLICHES if phrase in lowered]
    max_para_words = max((len(p.split()) for p in paragraphs), default=0)

    return {
        "total_chars": len(cleaned),
        "word_count": len(cleaned.split()),
        "hook_text": first_para,
        "hook_chars": hook_chars,
        "hook_within_fold": hook_chars <= LINKEDIN_FOLD_LIMIT,
        "paragraph_count": len(paragraphs),
        "max_paragraph_words": max_para_words,
        "hashtag_count": len(hashtags),
        "cliche_hits": cliche_hits,
    }


@tool
def lookup_pedagogy_framework(strategy: str) -> str:
    """Look up the instructional design blueprint for an educational teaching strategy.
    Valid strategies: myth_buster, step_by_step_blueprint, mental_model, case_study_breakdown.
    """
    key = strategy.strip().lower()
    if key in PEDAGOGY_FRAMEWORKS:
        return PEDAGOGY_FRAMEWORKS[key]
    for name, body in PEDAGOGY_FRAMEWORKS.items():
        if name in key or key in name:
            return body
    return PEDAGOGY_FRAMEWORKS["mental_model"]


@tool
def lookup_hook_formulas(audience: str) -> str:
    """Look up high-retention LinkedIn opening hook templates for the target audience."""
    lowered = audience.lower()
    if "beginner" in lowered or "student" in lowered:
        return HOOK_FORMULAS["Beginner / Student"]
    if "leader" in lowered or "manager" in lowered or "exec" in lowered:
        return HOOK_FORMULAS["Engineering / Tech Leader"]
    return HOOK_FORMULAS["Practitioner / Builder"]


@tool
def audit_linkedin_draft(draft_text: str) -> str:
    """Audit a LinkedIn draft deterministically for mobile fold length, paragraph density, hashtags, and AI cliches."""
    m = analyze_linkedin_metrics(draft_text)
    cliches = ", ".join(m["cliche_hits"]) if m["cliche_hits"] else "none"
    fold_status = "OK (fits before ~210 char '...see more' fold)" if m["hook_within_fold"] else f"TOO LONG ({m['hook_chars']} chars > {LINKEDIN_FOLD_LIMIT})"
    return (
        f"Total characters: {m['total_chars']} | Words: {m['word_count']}\n"
        f"Opening hook chars: {m['hook_chars']} -> {fold_status}\n"
        f"Paragraphs: {m['paragraph_count']} | Longest paragraph (words): {m['max_paragraph_words']}\n"
        f"Hashtags: {m['hashtag_count']} (ideal: 3-5)\n"
        f"AI cliches detected: {cliches}"
    )
