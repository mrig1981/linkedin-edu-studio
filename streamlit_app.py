"""EduPulse LinkedIn Studio — Multi-agent educational content engine on Groq + LangGraph."""

from __future__ import annotations

import pandas as pd
import streamlit as st

import graph as studio_graph
from models import GROQ_MODEL, has_groq_key
from tools import LINKEDIN_FOLD_LIMIT, analyze_linkedin_metrics

st.set_page_config(
    page_title="EduPulse LinkedIn Studio",
    page_icon=":material/school:",
    layout="wide",
)

SAMPLE_TOPICS: dict[str, dict[str, str]] = {
    "RAG chunking pitfalls": {
        "topic": (
            "Why naive fixed-size text chunking breaks RAG accuracy on technical docs, "
            "and a 3-step structure-aware chunking fix engineers can apply today."
        ),
        "audience": "Practitioner / Builder",
        "format": "Deep-dive post",
        "tone": "Practitioner & Crisp",
    },
    "SQL indexing mental model": {
        "topic": (
            "How B-Tree database indexes actually work using a library catalog analogy, "
            "and when adding an index slows down your writes."
        ),
        "audience": "Beginner / Student",
        "format": "Carousel deck",
        "tone": "Story-Driven Mentor",
    },
    "Multi-agent vs single prompt": {
        "topic": (
            "When a single LLM prompt hits a ceiling and why splitting into parallel "
            "specialists plus an adversarial reviewer panel improves production reliability."
        ),
        "audience": "Engineering / Tech Leader",
        "format": "3-part micro-series",
        "tone": "Contrarian Educator",
    },
}

ARCHITECTURE_MERMAID = """
flowchart TD
    S(["User brief"]) --> R["Level 1 · Pedagogical Router<br/>(Structured Choice)"]
    R --> P["Level 1 · Curriculum Orchestrator<br/>(Plans 3-4 Parallel Subtasks)"]
    P -->|Send isolated slice| W1["Level 2 · Hook & Engagement Agent<br/>(Hook Formula Tool)"]
    P -->|Send isolated slice| W2["Level 2 · Concept Architect Agent<br/>(Pedagogy Framework Tool)"]
    P -->|Send isolated slice| W3["Level 2 · Example Builder Agent<br/>(LinkedIn Audit Tool)"]
    W1 --> A["Level 1 · Deliverable Assembler"]
    W2 --> A
    W3 --> A
    A --> RP["Level 2 · Parallel Review Panel"]
    subgraph RP["Level 2 · 3-Specialist Review Board"]
        R1["Pedagogy Reviewer"]
        R2["LinkedIn UX & Fold Reviewer"]
        R3["Anti-Fluff & Accuracy Reviewer"]
    end
    R1 --> T["Vote Tally<br/>(Majority 2/3 or Strict 3/3)"]
    R2 --> T
    R3 --> T
    T -->|FAIL: targeted critique| A
    T -->|PASS or max revisions| E(["Publication-Ready LinkedIn Deliverable"])
"""


def _init_state() -> None:
    st.session_state.setdefault("topic_input", SAMPLE_TOPICS["RAG chunking pitfalls"]["topic"])
    st.session_state.setdefault("audience_choice", "Practitioner / Builder")
    st.session_state.setdefault("format_choice", "Deep-dive post")
    st.session_state.setdefault("tone_choice", "Practitioner & Crisp")
    st.session_state.setdefault("strict_review", False)
    st.session_state.setdefault("max_rewrites", 2)
    st.session_state.setdefault("last_result", None)


def _apply_preset(preset_name: str) -> None:
    preset = SAMPLE_TOPICS[preset_name]
    st.session_state["topic_input"] = preset["topic"]
    st.session_state["audience_choice"] = preset["audience"]
    st.session_state["format_choice"] = preset["format"]
    st.session_state["tone_choice"] = preset["tone"]


def _format_step_label(node_name: str, update: dict) -> tuple[str, str]:
    trace_items = update.get("trace", []) if isinstance(update, dict) else []
    if trace_items:
        latest = trace_items[-1]
        return latest["stage"], latest["detail"]
    return node_name, "Completed step."


_init_state()

# ---------------------------------------------------------------------------
# Sidebar: global studio configuration & presets
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Studio settings", icon=":material/tune:")
    audience = st.selectbox(
        "Target audience",
        ["Beginner / Student", "Practitioner / Builder", "Engineering / Tech Leader"],
        key="audience_choice",
    )
    format_choice = st.selectbox(
        "LinkedIn deliverable format",
        ["Deep-dive post", "Carousel deck", "3-part micro-series"],
        key="format_choice",
    )
    tone = st.selectbox(
        "Educator voice",
        ["Practitioner & Crisp", "Story-Driven Mentor", "Contrarian Educator"],
        key="tone_choice",
    )
    strict_review = st.toggle(
        "Strict unanimous review (3/3)",
        key="strict_review",
        help="When off, a 2-of-3 majority vote from the review panel approves the post.",
    )
    max_rewrites = st.slider(
        "Max reflection revisions",
        min_value=0,
        max_value=2,
        key="max_rewrites",
    )

    st.subheader("Load an example brief", icon=":material/lightbulb:")
    for preset_label in SAMPLE_TOPICS:
        st.button(
            preset_label,
            key=f"preset_{preset_label}",
            on_click=_apply_preset,
            args=(preset_label,),
            width="stretch",
        )

    st.caption(f"Model: `{GROQ_MODEL}` via Groq API")

# ---------------------------------------------------------------------------
# Header & view switcher
# ---------------------------------------------------------------------------
st.title("EduPulse LinkedIn Studio", icon=":material/school:")
st.caption(
    "A 2-level LangGraph multi-agent system that plans, researches with specialized tools, "
    "assembles, and peer-reviews high-retention educational content for LinkedIn."
)

with st.container(horizontal=True):
    st.badge(f"Groq · {GROQ_MODEL}", icon=":material/memory:", color="blue")
    if has_groq_key():
        st.badge("Groq API connected", icon=":material/check_circle:", color="green")
    else:
        st.badge("GROQ_API_KEY missing", icon=":material/error:", color="red")
    st.badge("Router + Parallel Send + 3-Reviewer Loop", icon=":material/hub:", color="violet")

view = st.segmented_control(
    "Workspace view",
    ["Studio", "Review panel & trace", "Architecture"],
    default="Studio",
    key="workspace_view",
    label_visibility="collapsed",
)

# ---------------------------------------------------------------------------
# View 1: Studio
# ---------------------------------------------------------------------------
if view == "Studio" or view is None:
    with st.form("studio_brief_form", border=True):
        topic = st.text_area(
            "What educational topic do you want to teach on LinkedIn?",
            key="topic_input",
            height=110,
            placeholder="Describe the concept, misconception, or lesson you want your LinkedIn audience to master...",
        )
        with st.container(horizontal=True, vertical_alignment="bottom"):
            st.caption(
                f"Format: **{format_choice}** · Audience: **{audience}** · "
                f"Approval rule: **{'3/3 unanimous' if strict_review else '2/3 majority'}**"
            )
            submitted = st.form_submit_button(
                "Run multi-agent studio",
                type="primary",
                icon=":material/auto_awesome:",
            )

    if submitted:
        if not topic.strip():
            st.warning("Enter an educational topic before running the studio.", title="Topic required")
        elif not has_groq_key():
            st.error(
                "Add `GROQ_API_KEY` to `.streamlit/secrets.toml` (or Streamlit Cloud App Secrets) to run the agents.",
                title="Missing Groq API key",
            )
        else:
            live_container = st.container(border=True)
            live_container.subheader("Live agent execution", icon=":material/neurology:")
            final_state = None
            try:
                for node_name, update, merged in studio_graph.stream_edu_studio(
                    topic=topic,
                    audience=audience,
                    format_choice=format_choice,
                    tone=tone,
                    strict_review=strict_review,
                    max_rewrites=max_rewrites,
                ):
                    stage, detail = _format_step_label(node_name, update)
                    with live_container.status(stage, state="complete", type="step", expanded=False):
                        st.write(detail)
                    final_state = merged
                st.session_state["last_result"] = final_state
                st.toast("LinkedIn educational deliverable ready!", icon=":material/check_circle:")
            except Exception as exc:
                st.error(f"Agent pipeline failed: {exc}", title="Execution error")

    result = st.session_state.get("last_result")
    if result:
        metrics = analyze_linkedin_metrics(result["draft_post"])
        last_round = max((v["round"] for v in result.get("votes", [])), default=0)
        last_votes = [v for v in result.get("votes", []) if v["round"] == last_round]
        passes = sum(1 for v in last_votes if v["passed"])

        k1, k2, k3, k4 = st.columns(4)
        k1.metric(
            "Review verdict",
            result.get("verdict") or "DONE",
            delta=f"{passes}/{len(last_votes)} reviewers passed",
            border=True,
            height="stretch",
        )
        k2.metric(
            "Reflection cycles",
            str(result.get("rewrites", 0)),
            delta=f"Strategy: {result.get('strategy', 'n/a')}",
            border=True,
            height="stretch",
        )
        k3.metric(
            "Opening hook length",
            f"{metrics['hook_chars']} chars",
            delta="Fits above '...see more'" if metrics["hook_within_fold"] else f"Over {LINKEDIN_FOLD_LIMIT} char fold",
            delta_color="normal" if metrics["hook_within_fold"] else "inverse",
            border=True,
            height="stretch",
        )
        k4.metric(
            "Length & hygiene",
            f"{metrics['word_count']} words",
            delta=f"{metrics['hashtag_count']} hashtags · {len(metrics['cliche_hits'])} cliches",
            border=True,
            height="stretch",
        )

        main_col, side_col = st.columns([3, 2], gap="medium")
        with main_col:
            with st.container(border=True):
                st.subheader("Publication-ready LinkedIn deliverable", icon=":material/article:")
                if result.get("learning_takeaway"):
                    st.caption(f"Core takeaway: {result['learning_takeaway']}")
                st.markdown(result["draft_post"])
                with st.container(horizontal=True):
                    st.download_button(
                        "Download markdown",
                        data=result["draft_post"],
                        file_name="linkedin_educational_post.md",
                        mime="text/markdown",
                        icon=":material/download:",
                    )
                copy_exp = st.expander("Copy raw post text", icon=":material/content_copy:", on_change="rerun")
                if copy_exp.open:
                    with copy_exp:
                        st.code(result["draft_post"], language="markdown")

        with side_col:
            with st.container(border=True):
                st.subheader("A/B opening hooks", icon=":material/bolt:")
                st.caption(f"Keep hooks under {LINKEDIN_FOLD_LIMIT} characters so the payoff shows before '...see more'.")
                for idx, hook in enumerate(result.get("ab_hooks", []), start=1):
                    st.markdown(f"**Hook {idx}** (`{len(hook)} chars`): {hook}")

            with st.container(border=True):
                st.subheader("Routing & worker plan", icon=":material/account_tree:")
                st.write(f"**Strategy:** `{result.get('strategy', '')}`")
                if result.get("strategy_rationale"):
                    st.caption(result["strategy_rationale"])
                for task in result.get("plan", []):
                    st.markdown(f"- **{task['role']}** — {task['title']}")

# ---------------------------------------------------------------------------
# View 2: Review panel & trace
# ---------------------------------------------------------------------------
elif view == "Review panel & trace":
    result = st.session_state.get("last_result")
    if not result:
        st.info(
            "Run a topic in the Studio view first to inspect specialist reviewer votes and node traces.",
            icon=":material/info:",
        )
    else:
        st.subheader("3-Specialist review board votes", icon=":material/fact_check:")
        votes = result.get("votes", [])
        if votes:
            votes_df = pd.DataFrame(
                [
                    {
                        "Round": v["round"] + 1,
                        "Reviewer": v["reviewer"],
                        "Verdict": "PASS" if v["passed"] else "FAIL",
                        "Score": f"{v['score']}/10",
                        "Feedback": v["feedback"],
                    }
                    for v in votes
                ]
            )
            st.dataframe(
                votes_df,
                hide_index=True,
                alt="Votes and feedback from the three specialist LinkedIn reviewers across reflection rounds",
            )

        trace_col, worker_col = st.columns(2, gap="medium")
        with trace_col:
            st.subheader("Execution timeline", icon=":material/timeline:")
            for item in result.get("trace", []):
                with st.status(item["stage"], state="complete", type="step", expanded=False):
                    st.write(item["detail"])

        with worker_col:
            st.subheader("Isolated worker outputs", icon=":material/groups:")
            for idx, sec in enumerate(result.get("sections", []), start=1):
                title_line = sec.splitlines()[0].lstrip("# ").strip()
                exp = st.expander(title_line, key=f"worker_sec_{idx}", on_change="rerun")
                if exp.open:
                    with exp:
                        st.markdown(sec)

# ---------------------------------------------------------------------------
# View 3: Architecture
# ---------------------------------------------------------------------------
elif view == "Architecture":
    st.subheader("2-level multi-agent architecture", icon=":material/hub:")
    st.markdown(f"```mermaid\n{ARCHITECTURE_MERMAID.strip()}\n```")

    st.subheader("Why multiple agents beat a single prompt here", icon=":material/verified:")
    benefits_df = pd.DataFrame(
        [
            {
                "Pattern": "Level 1 · Router",
                "Role": "Pedagogical Strategy Selector",
                "Specific Benefit": "Matches the topic & audience to myth-buster, blueprint, mental-model, or case-study framing via strict JSON output.",
            },
            {
                "Pattern": "Level 1 -> 2 · Orchestrator + Parallel Send",
                "Role": "Planner + Tool-Using Workers",
                "Specific Benefit": "Runs Hook, Concept, and Example specialists concurrently with isolated context windows and domain tools.",
            },
            {
                "Pattern": "Level 2 · Tool Specialization",
                "Role": "Pedagogy, Hook & Audit Tools",
                "Specific Benefit": "Enforces deterministic LinkedIn 210-char mobile fold checks and bans generic AI clichés.",
            },
            {
                "Pattern": "Level 2 · 3-Reviewer Majority + Reflection",
                "Role": "Pedagogy, UX & Anti-Fluff Board",
                "Specific Benefit": "Catches blind spots through independent specialist rubrics and triggers targeted rewrites before publishing.",
            },
        ]
    )
    st.table(
        benefits_df,
        alt="Comparison of multi-agent patterns and their concrete benefits for LinkedIn educational content",
    )
