"""Claude-powered coaching logic: gap analysis, interview prep, salary advice,
and a free-form coach chat agent with retrieval tools."""

import json

import anthropic
from anthropic import beta_tool

from .retrieval import format_rows, questions_store, salary_store

MODEL = "claude-opus-4-8"

# Credentials resolve from ANTHROPIC_API_KEY (loaded from .env by main.py).
client = anthropic.Anthropic()

SYSTEM_PROMPT = (
    "You are an expert career coach for technology professionals. You give "
    "specific, evidence-based advice grounded in the candidate's actual resume "
    "and the target job description — never generic filler. When salary data is "
    "provided, cite the specific rows you relied on and clearly state that the "
    "bundled dataset is an illustrative sample, so the candidate should verify "
    "against live sources (levels.fyi, BLS, H-1B disclosures) before negotiating. "
    "Be direct and honest: if the candidate is a weak fit for a role, say so and "
    "explain what would close the gap."
)

GAP_ANALYSIS_SCHEMA = {
    "type": "object",
    "properties": {
        "match_score": {
            "type": "integer",
            "description": "0-100 fit score of the resume against the job description",
        },
        "verdict": {
            "type": "string",
            "description": "One-paragraph honest assessment of overall fit",
        },
        "matched_skills": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "skill": {"type": "string"},
                    "evidence": {
                        "type": "string",
                        "description": "Where in the resume this skill is demonstrated",
                    },
                },
                "required": ["skill", "evidence"],
                "additionalProperties": False,
            },
        },
        "missing_skills": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "skill": {"type": "string"},
                    "importance": {
                        "type": "string",
                        "enum": ["critical", "important", "nice-to-have"],
                    },
                    "suggestion": {
                        "type": "string",
                        "description": "Concrete way to close or reframe this gap",
                    },
                },
                "required": ["skill", "importance", "suggestion"],
                "additionalProperties": False,
            },
        },
        "keyword_gaps": {
            "type": "array",
            "items": {"type": "string"},
            "description": "JD keywords absent from the resume that an ATS would scan for",
        },
        "resume_improvements": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Specific bullet-level rewrites or additions for this application",
        },
    },
    "required": [
        "match_score",
        "verdict",
        "matched_skills",
        "missing_skills",
        "keyword_gaps",
        "resume_improvements",
    ],
    "additionalProperties": False,
}


def analyze_gap(resume_text: str, jd_text: str) -> dict:
    """Structured resume-vs-JD gap analysis."""
    response = client.messages.create(
        model=MODEL,
        max_tokens=5000,
        system=SYSTEM_PROMPT,
        output_config={
            "format": {"type": "json_schema", "schema": GAP_ANALYSIS_SCHEMA},
            "effort": "medium",
        },
        messages=[
            {
                "role": "user",
                "content": (
                    "Analyze how well this resume fits the job description.\n\n"
                    f"<resume>\n{resume_text}\n</resume>\n\n"
                    f"<job_description>\n{jd_text}\n</job_description>\n\n"
                    "Be selective, not exhaustive — report only what changes the "
                    "candidate's next action: the 6 strongest matched skills, the "
                    "5 most consequential gaps, at most 10 missing ATS keywords, "
                    "at most 5 resume improvements, and a verdict under 100 words."
                ),
            }
        ],
    )
    text = next(b.text for b in response.content if b.type == "text")
    return json.loads(text)


def interview_prep(resume_text: str, jd_text: str) -> str:
    """Personalized interview prep pack, grounded in the question bank."""
    retrieved = questions_store.search(f"{jd_text[:2000]}", k=15)
    with client.messages.stream(
        model=MODEL,
        max_tokens=10000,
        thinking={"type": "adaptive"},
        output_config={"effort": "medium"},
        system=SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": (
                    "Create a personalized interview prep pack for this candidate "
                    "and role.\n\n"
                    f"<resume>\n{resume_text}\n</resume>\n\n"
                    f"<job_description>\n{jd_text}\n</job_description>\n\n"
                    "<question_bank>\n"
                    f"{format_rows(retrieved)}\n"
                    "</question_bank>\n\n"
                    "Produce, in Markdown:\n"
                    "1. **The 8 most likely questions** for this specific role — "
                    "adapt from the question bank where relevant and add "
                    "role-specific ones it misses.\n"
                    "2. For each question, a **personalized answer outline** — "
                    "at most 4 tight bullets that use real projects, metrics, and "
                    "technologies from the candidate's resume (STAR format for "
                    "behavioral questions). Outlines, not essays: give the "
                    "candidate hooks to rehearse from, not scripts to memorize.\n"
                    "3. A short **'weak spots to rehearse'** section: the 3 areas "
                    "where the candidate is most exposed, one defusing talking "
                    "point each.\n"
                    "4. **3 smart questions to ask the interviewer** based on the "
                    "job description."
                ),
            }
        ],
    ) as stream:
        response = stream.get_final_message()
    return "".join(b.text for b in response.content if b.type == "text")


def salary_advice(resume_text: str, jd_text: str, location: str = "") -> str:
    """Data-grounded salary assessment and negotiation script."""
    query = f"{jd_text[:1500]} {location}"
    retrieved = salary_store.search(query, k=10)
    with client.messages.stream(
        model=MODEL,
        max_tokens=8000,
        thinking={"type": "adaptive"},
        output_config={"effort": "medium"},
        system=SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": (
                    "Give this candidate salary and negotiation advice for the "
                    "target role.\n\n"
                    f"<resume>\n{resume_text}\n</resume>\n\n"
                    f"<job_description>\n{jd_text}\n</job_description>\n\n"
                    f"<candidate_location>{location or 'not specified'}</candidate_location>\n\n"
                    "<salary_benchmarks>\n"
                    f"{format_rows(retrieved)}\n"
                    "</salary_benchmarks>\n\n"
                    "Keep the whole response under ~500 words — dense and "
                    "actionable, no padding. Produce, in Markdown:\n"
                    "1. **Market range assessment** — where this candidate sits in "
                    "the retrieved ranges, citing the 2-3 most relevant benchmark "
                    "rows only.\n"
                    "2. **Recommended ask** — an anchor number, a walk-away "
                    "number, one short paragraph of reasoning.\n"
                    "3. **Negotiation script** — exact phrasing for 'what are "
                    "your salary expectations?' and for a lowball offer.\n"
                    "4. **Leverage points** — the candidate's 3 strongest cards.\n"
                    "5. A one-line disclaimer that the benchmark data is an "
                    "illustrative sample."
                ),
            }
        ],
    ) as stream:
        response = stream.get_final_message()
    return "".join(b.text for b in response.content if b.type == "text")


# --- Coach chat agent: Claude decides when to search the datasets -----------


@beta_tool
def search_salary_benchmarks(query: str) -> str:
    """Search the salary benchmark database by job title, seniority level, or location.

    Args:
        query: Free-text search, e.g. "senior machine learning engineer Texas".
    """
    return format_rows(salary_store.search(query, k=8))


@beta_tool
def search_interview_questions(query: str) -> str:
    """Search the interview question bank by role family or topic.

    Args:
        query: Free-text search, e.g. "machine learning system design".
    """
    return format_rows(questions_store.search(query, k=10))


CHAT_SYSTEM = SYSTEM_PROMPT + (
    "\n\nYou are in an ongoing coaching chat. Use the search tools whenever "
    "salary numbers or interview questions would strengthen your answer. Keep "
    "responses focused and conversational — this is a chat, not a report. "
    "Stay under ~200 words unless the user explicitly asks for more depth."
)

MAX_CHAT_TURNS = 8  # only the most recent turns are sent, to bound token cost


def coach_chat(history: list[dict], resume_text: str | None) -> str:
    """Multi-turn coach chat. `history` is a list of {role, content} dicts."""
    messages = list(history[-MAX_CHAT_TURNS:])
    if messages and messages[0].get("role") != "user":
        messages = messages[1:]  # history must start with a user turn
    if resume_text:
        messages.insert(
            0,
            {
                "role": "user",
                "content": (
                    "Context — my resume (refer to it when relevant):\n"
                    f"<resume>\n{resume_text}\n</resume>"
                ),
            },
        )
    runner = client.beta.messages.tool_runner(
        model=MODEL,
        max_tokens=4000,
        output_config={"effort": "medium"},
        system=CHAT_SYSTEM,
        tools=[search_salary_benchmarks, search_interview_questions],
        messages=messages,
    )
    final = runner.until_done()
    return "".join(b.text for b in final.content if b.type == "text")
