# EduPulse LinkedIn Studio

A 2-level **LangGraph** + **Streamlit** multi-agent studio for crafting high-retention **LinkedIn educational content**, powered by **Groq (`openai/gpt-oss-120b`)**.

## Why Multi-Agent Architecture for LinkedIn Educational Content?

Single-prompt LinkedIn generators fail predictably: they open with bloated hooks that get cut off before LinkedIn's ~210-character `...see more` fold, explain concepts abstractly without concrete practitioner examples, and slip in generic AI clichés.

**EduPulse LinkedIn Studio** solves this with a 2-level multi-agent architecture:

1. **Level 1 · Pedagogical Router (`router`)** — Routes the brief to the best instructional strategy (`myth_buster`, `step_by_step_blueprint`, `mental_model`, or `case_study_breakdown`) using Groq strict JSON schema decoding.
2. **Level 1 → 2 · Curriculum Orchestrator + Parallel Specialist Workers (`planner` → `Send("worker")`)** — Splits the task into 3–4 non-overlapping specialist roles (Hook & Engagement Strategist, Concept Architect, Practitioner Example Builder, Slide/Series Sequencer) running **in parallel** with strict context isolation and domain tools (`lookup_pedagogy_framework`, `lookup_hook_formulas`, `audit_linkedin_draft`).
3. **Level 1 · Deliverable Assembler (`assembler`)** — Synthesizes worker outputs into a mobile-scannable LinkedIn post, carousel deck, or 3-part micro-series plus 3 A/B hooks.
4. **Level 2 · 3-Specialist Review Board + Reflection Loop (`reviewer_*` → `tally`)** — Three independent reviewers (Pedagogy, LinkedIn UX & Fold, Anti-Fluff & Accuracy) vote in parallel. If the draft fails the majority (`2/3`) or strict (`3/3`) bar, `assembler` revises using the exact failing critiques.

## Local Setup & Run

```powershell
uv sync --link-mode=copy
uv run streamlit run streamlit_app.py
```

Or with `pip`:

```powershell
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Add your Groq API key in `.streamlit/secrets.toml` (never commit this file):

```toml
GROQ_API_KEY = "gsk_..."
```

## Run Tests

```powershell
uv run pytest
```

## Deploy to Streamlit Community Cloud

1. Push this repository to GitHub (`.streamlit/secrets.toml` is ignored by `.gitignore`).
2. Visit [share.streamlit.io](https://share.streamlit.io) → **Create app**.
3. Select your GitHub repository, branch `main`, and main file path `streamlit_app.py`.
4. Open **Advanced settings → Secrets** and paste:
   ```toml
   GROQ_API_KEY = "gsk_your_actual_key"
   ```
5. Click **Deploy**.
