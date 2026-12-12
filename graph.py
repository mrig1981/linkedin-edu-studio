"""Two-level LangGraph multi-agent workflow for LinkedIn educational content."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Iterator, Literal

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from models import get_groq_model, with_strict_schema
from tools import (
    analyze_linkedin_metrics,
    audit_linkedin_draft,
    lookup_hook_formulas,
    lookup_pedagogy_framework,
)


# ---------------------------------------------------------------------------
# Structured output schemas (strict json_schema compatible on Groq)
# ---------------------------------------------------------------------------
class RouteDecision(BaseModel):
    rationale: str = Field(
        description="One concise sentence explaining why this teaching strategy fits the topic and audience."
    )
    strategy: Literal[
        "myth_buster",
        "step_by_step_blueprint",
        "mental_model",
        "case_study_breakdown",
    ] = Field(description="Best pedagogical framing for this LinkedIn educational deliverable.")


class WorkerTask(BaseModel):
    role: str = Field(description="Specialist role name, e.g. Concept Architect, Example Builder, Hook Strategist.")
    title: str = Field(description="Short 2-4 word section title.")
    instruction: str = Field(description="Specific 1-2 sentence assignment for this worker.")


class ContentPlan(BaseModel):
    subtasks: list[WorkerTask] = Field(
        description="Three or four independent specialist subtasks to execute in parallel."
    )


class AssembledDeliverable(BaseModel):
    main_post: str = Field(
        description="Complete LinkedIn educational post/carousel/series with blank lines for mobile readability and 3-5 hashtags at the end."
    )
    ab_hooks: list[str] = Field(
        description="Three alternative opening hooks (each under 200 characters) using different angles."
    )
    hashtags: list[str] = Field(
        description="Three to five relevant LinkedIn hashtags starting with #."
    )
    learning_takeaway: str = Field(
        description="One clear sentence stating the core concept the reader learns."
    )


class ReviewerVote(BaseModel):
    score: int = Field(description="Quality score from 1 (poor) to 10 (publication-ready).")
    passed: bool = Field(description="True only if this dimension meets high LinkedIn educational standards.")
    feedback: str = Field(
        description="Specific actionable fix required if passed is false, or 'Approved' if passed is true."
    )


# ---------------------------------------------------------------------------
# Graph state definitions
# ---------------------------------------------------------------------------
class StudioState(TypedDict):
    topic: str
    audience: str
    format_choice: str
    tone: str
    strict_review: bool
    max_rewrites: int
    strategy: str
    strategy_rationale: str
    plan: list[dict[str, str]]
    sections: Annotated[list[str], operator.add]
    draft_post: str
    ab_hooks: list[str]
    hashtags: list[str]
    learning_takeaway: str
    votes: Annotated[list[dict[str, Any]], operator.add]
    rewrites: int
    verdict: str
    trace: Annotated[list[dict[str, str]], operator.add]


class WorkerPacket(TypedDict):
    topic: str
    audience: str
    format_choice: str
    tone: str
    strategy: str
    role: str
    title: str
    instruction: str


# ---------------------------------------------------------------------------
# Lazy-built compiled graph (safe to import without API keys during tests)
# ---------------------------------------------------------------------------
def build_edu_graph():
    """Construct and compile the 2-level multi-agent LangGraph workflow."""
    fast_model = get_groq_model(temperature=0.1, max_tokens=500)
    creative_model = get_groq_model(temperature=0.35, max_tokens=900)
    assembler_llm = get_groq_model(temperature=0.25, max_tokens=1600)

    router_llm = with_strict_schema(fast_model, RouteDecision)
    planner_llm = with_strict_schema(fast_model, ContentPlan)
    assembler_structured = with_strict_schema(assembler_llm, AssembledDeliverable)
    reviewer_llm = with_strict_schema(fast_model, ReviewerVote)

    # Level-2 specialist worker agent equipped with domain tools
    specialist_worker_agent = create_agent(
        model=creative_model,
        tools=[lookup_pedagogy_framework, lookup_hook_formulas, audit_linkedin_draft],
        system_prompt=(
            "You are a specialist inside a LinkedIn educational content studio. "
            "You receive ONLY your assigned slice of the project. First call the relevant "
            "tool(s) (lookup_pedagogy_framework or lookup_hook_formulas) to ground your work "
            "in proven instructional and LinkedIn patterns. Then produce crisp, high-signal, "
            "jargon-free educational material tailored strictly to the requested audience and tone. "
            "Avoid generic AI filler like 'in today's fast-paced world', 'delve', or 'game-changer'."
        ),
    )

    def router_node(state: StudioState) -> dict[str, Any]:
        decision: RouteDecision = router_llm.invoke(
            "Select the best educational framing strategy for a LinkedIn deliverable.\n\n"
            f"Topic: {state['topic']}\n"
            f"Target audience: {state['audience']}\n"
            f"Desired format: {state['format_choice']}\n"
            f"Tone: {state['tone']}"
        )
        return {
            "strategy": decision.strategy,
            "strategy_rationale": decision.rationale,
            "trace": [
                {
                    "stage": "Level 1 · Router",
                    "detail": f"Selected '{decision.strategy}' — {decision.rationale}",
                }
            ],
        }

    def planner_node(state: StudioState) -> dict[str, Any]:
        plan: ContentPlan = planner_llm.invoke(
            "Break this LinkedIn educational deliverable into 3 or 4 parallel specialist subtasks.\n"
            "Always cover distinct non-overlapping roles such as:\n"
            "1. Hook & Engagement Strategist (opening hook < 210 chars + closing discussion question)\n"
            "2. Concept Architect (core mental model & structured explanation)\n"
            "3. Practitioner Example Builder (concrete worked example, mini case, or before/after)\n"
            "4. If format is Carousel deck or 3-part micro-series, add a Slide/Series Sequencer.\n\n"
            f"Topic: {state['topic']}\n"
            f"Strategy: {state['strategy']}\n"
            f"Audience: {state['audience']}\n"
            f"Format: {state['format_choice']}\n"
            f"Tone: {state['tone']}"
        )
        plan_dicts = [t.model_dump() for t in plan.subtasks]
        roles = ", ".join(t["role"] for t in plan_dicts)
        return {
            "plan": plan_dicts,
            "trace": [
                {
                    "stage": "Level 1 · Orchestrator",
                    "detail": f"Planned {len(plan_dicts)} parallel workers: {roles}",
                }
            ],
        }

    def fan_out_workers(state: StudioState) -> list[Send]:
        return [
            Send(
                "worker",
                {
                    "topic": state["topic"],
                    "audience": state["audience"],
                    "format_choice": state["format_choice"],
                    "tone": state["tone"],
                    "strategy": state["strategy"],
                    "role": item["role"],
                    "title": item["title"],
                    "instruction": item["instruction"],
                },
            )
            for item in state["plan"]
        ]

    def worker_node(packet: WorkerPacket) -> dict[str, Any]:
        prompt = (
            f"Role: {packet['role']}\n"
            f"Section Title: {packet['title']}\n"
            f"Assignment: {packet['instruction']}\n"
            f"Topic: {packet['topic']}\n"
            f"Teaching Strategy: {packet['strategy']}\n"
            f"Target Audience: {packet['audience']}\n"
            f"Format: {packet['format_choice']}\n"
            f"Tone: {packet['tone']}\n\n"
            "Use your tools first, then write a focused, concrete section (120-200 words max)."
        )
        result = specialist_worker_agent.invoke({"messages": [HumanMessage(content=prompt)]})
        text = result["messages"][-1].content.strip()
        return {
            "sections": [f"### {packet['role']} — {packet['title']}\n{text}"],
            "trace": [
                {
                    "stage": f"Level 2 · Worker ({packet['role']})",
                    "detail": f"Completed '{packet['title']}' with isolated context & tools.",
                }
            ],
        }

    def assembler_node(state: StudioState) -> dict[str, Any]:
        is_revision = state["rewrites"] > 0
        if not is_revision:
            prompt = (
                "Synthesize these specialist outputs into one cohesive, publication-ready LinkedIn educational deliverable.\n"
                "Formatting rules:\n"
                "- Open with a scroll-stopping hook under 200 characters BEFORE the first blank line.\n"
                "- Use short 1-2 sentence paragraphs with blank lines between them for mobile scanning.\n"
                "- Match the requested format:\n"
                "  * Deep-dive post: 180-320 words, structured bullets/steps, 1 concrete example, ending question CTA.\n"
                "  * Carousel deck: Hook caption + Slide 1 (Cover) through Slide 7 (Summary & CTA) clearly labeled.\n"
                "  * 3-part micro-series: Day 1 (Mental Model), Day 2 (Worked Example), Day 3 (Playbook & Pitfalls).\n"
                "- End with 3-5 relevant hashtags.\n\n"
                f"Topic: {state['topic']}\n"
                f"Audience: {state['audience']}\n"
                f"Format: {state['format_choice']}\n"
                f"Tone: {state['tone']}\n"
                f"Strategy: {state['strategy']}\n\n"
                "Specialist drafts:\n" + "\n\n".join(state["sections"])
            )
            action_note = "Synthesized initial deliverable + 3 A/B hooks from parallel workers."
        else:
            current_round = state["rewrites"] - 1
            failed_notes = [
                f"- {v['reviewer']}: {v['feedback']}"
                for v in state["votes"]
                if v["round"] == current_round and not v["passed"]
            ]
            metrics = analyze_linkedin_metrics(state["draft_post"])
            prompt = (
                "Revise this LinkedIn educational deliverable to fix EVERY reviewer issue listed below, "
                "while keeping the strong parts intact.\n\n"
                f"Reviewer critiques:\n{chr(10).join(failed_notes)}\n\n"
                f"Measured draft metrics: hook_chars={metrics['hook_chars']} (limit 210), "
                f"cliches={metrics['cliche_hits']}, hashtags={metrics['hashtag_count']}.\n\n"
                f"Current draft:\n{state['draft_post']}"
            )
            action_note = f"Revised draft (version {state['rewrites'] + 1}) addressing reviewer feedback."

        deliverable: AssembledDeliverable = assembler_structured.invoke(prompt)
        return {
            "draft_post": deliverable.main_post.strip(),
            "ab_hooks": deliverable.ab_hooks[:3],
            "hashtags": deliverable.hashtags[:5],
            "learning_takeaway": deliverable.learning_takeaway.strip(),
            "trace": [
                {
                    "stage": "Level 1 · Assembler",
                    "detail": action_note,
                }
            ],
        }

    def make_reviewer(reviewer_name: str, rubric: str, include_metrics: bool = False):
        def reviewer_node(state: StudioState) -> dict[str, Any]:
            extra = ""
            if include_metrics:
                m = analyze_linkedin_metrics(state["draft_post"])
                extra = (
                    "\nMeasured LinkedIn metrics:\n"
                    f"- Opening hook length before first blank line: {m['hook_chars']} chars "
                    f"(LinkedIn fold is ~210 chars; must be <= 210)\n"
                    f"- Longest paragraph: {m['max_paragraph_words']} words (mobile ideal <= 35)\n"
                    f"- Hashtag count: {m['hashtag_count']} (ideal 3-5)\n"
                    f"- Detected AI cliches: {m['cliche_hits'] or 'none'}\n"
                )
            vote: ReviewerVote = reviewer_llm.invoke(
                f"You are the {reviewer_name} on a LinkedIn editorial quality board.\n"
                f"Rubric: {rubric}\n"
                f"Audience: {state['audience']} | Format: {state['format_choice']}\n"
                f"{extra}\n"
                f"Draft to evaluate:\n{state['draft_post']}"
            )
            current_round = state["rewrites"]
            status_tag = "PASS" if vote.passed else "FAIL"
            return {
                "votes": [
                    {
                        "round": current_round,
                        "reviewer": reviewer_name,
                        "passed": vote.passed,
                        "score": vote.score,
                        "feedback": vote.feedback,
                    }
                ],
                "trace": [
                    {
                        "stage": f"Level 2 · {reviewer_name}",
                        "detail": f"{status_tag} ({vote.score}/10) — {vote.feedback}",
                    }
                ],
            }

        return reviewer_node

    reviewer_pedagogy = make_reviewer(
        "Pedagogy Reviewer",
        "Does the post teach one concrete mental model clearly with a real example or step-by-step breakdown suited to the target audience, without skipping logic?",
    )
    reviewer_linkedin_ux = make_reviewer(
        "LinkedIn UX Reviewer",
        "Check hook length (<=210 chars before fold), scannable short paragraphs, clear formatting for the chosen format, engaging closing question, and 3-5 hashtags.",
        include_metrics=True,
    )
    reviewer_antifluff = make_reviewer(
        "Anti-Fluff & Accuracy Reviewer",
        "Check that the post contains zero hollow AI buzzwords/cliches, makes realistic grounded claims, and sounds like an authentic practitioner teaching peers.",
        include_metrics=True,
    )

    def tally_node(state: StudioState) -> dict[str, Any]:
        current_round = state["rewrites"]
        round_votes = [v for v in state["votes"] if v["round"] == current_round]
        passes = sum(1 for v in round_votes if v["passed"])
        required = 3 if state["strict_review"] else 2
        passed_panel = passes >= required
        verdict = "PASS" if passed_panel else "FAIL"
        update: dict[str, Any] = {
            "verdict": verdict,
            "trace": [
                {
                    "stage": "Level 2 · Review Tally",
                    "detail": f"Round {current_round + 1}: {passes}/3 reviewers approved (needed {required}/3) -> {verdict}",
                }
            ],
        }
        if not passed_panel:
            update["rewrites"] = state["rewrites"] + 1
        return update

    def after_tally(state: StudioState) -> str:
        if state["verdict"] == "PASS":
            return "done"
        if state["rewrites"] > state["max_rewrites"]:
            return "done"
        return "rewrite"

    builder = StateGraph(StudioState)
    builder.add_node("router", router_node)
    builder.add_node("planner", planner_node)
    builder.add_node("worker", worker_node)
    builder.add_node("assembler", assembler_node)
    builder.add_node("reviewer_pedagogy", reviewer_pedagogy)
    builder.add_node("reviewer_linkedin_ux", reviewer_linkedin_ux)
    builder.add_node("reviewer_antifluff", reviewer_antifluff)
    builder.add_node("tally", tally_node)

    builder.add_edge(START, "router")
    builder.add_edge("router", "planner")
    builder.add_conditional_edges("planner", fan_out_workers, ["worker"])
    builder.add_edge("worker", "assembler")
    builder.add_edge("assembler", "reviewer_pedagogy")
    builder.add_edge("assembler", "reviewer_linkedin_ux")
    builder.add_edge("assembler", "reviewer_antifluff")
    builder.add_edge("reviewer_pedagogy", "tally")
    builder.add_edge("reviewer_linkedin_ux", "tally")
    builder.add_edge("reviewer_antifluff", "tally")
    builder.add_conditional_edges("tally", after_tally, {"rewrite": "assembler", "done": END})

    return builder.compile()


def initial_studio_state(
    topic: str,
    audience: str,
    format_choice: str,
    tone: str,
    strict_review: bool = False,
    max_rewrites: int = 2,
) -> StudioState:
    """Create a clean initial StudioState payload."""
    return {
        "topic": topic.strip(),
        "audience": audience,
        "format_choice": format_choice,
        "tone": tone,
        "strict_review": strict_review,
        "max_rewrites": max_rewrites,
        "strategy": "",
        "strategy_rationale": "",
        "plan": [],
        "sections": [],
        "draft_post": "",
        "ab_hooks": [],
        "hashtags": [],
        "learning_takeaway": "",
        "votes": [],
        "rewrites": 0,
        "verdict": "",
        "trace": [],
    }


def stream_edu_studio(
    topic: str,
    audience: str,
    format_choice: str,
    tone: str,
    strict_review: bool = False,
    max_rewrites: int = 2,
) -> Iterator[tuple[str, dict[str, Any], StudioState]]:
    """Stream node updates and yield (node_name, update_dict, merged_state)."""
    graph = build_edu_graph()
    state = initial_studio_state(
        topic=topic,
        audience=audience,
        format_choice=format_choice,
        tone=tone,
        strict_review=strict_review,
        max_rewrites=max_rewrites,
    )
    list_append_keys = {"sections", "votes", "trace"}
    for event in graph.stream(state, stream_mode="updates"):
        for node_name, update in event.items():
            if isinstance(update, dict):
                for key, val in update.items():
                    if key in list_append_keys and isinstance(val, list):
                        state[key] = state[key] + val
                    else:
                        state[key] = val
            yield node_name, (update or {}), state
