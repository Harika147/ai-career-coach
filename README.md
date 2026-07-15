# AI Career Coach 🎯

An AI agent that analyzes your **resume** against any **job description** and gives you personalized, data-grounded career coaching:

- **Fit Analysis** — structured resume-vs-JD gap analysis: match score, provable skills, gaps ranked by importance, missing ATS keywords, and bullet-level resume rewrites.
- **Interview Prep** — the 12 most likely questions for that specific role, each with a personalized answer outline built from *your* real projects and metrics (STAR format), plus your weak spots and questions to ask back.
- **Salary Coach** — RAG-grounded market range assessment, a recommended anchor + walk-away number, and an exact negotiation script.
- **Ask the Coach** — a free-form chat agent that autonomously searches the salary benchmark and interview question datasets when it needs data (Claude tool use).

Built with **FastAPI + the Anthropic API (Claude Opus 4.8)**, with a lightweight **BM25 retrieval layer** over bundled datasets — no vector DB or GPU required.

## Architecture

```
Browser (single-page UI)
   │  JSON / multipart
   ▼
FastAPI  ──►  parsing.py     (PDF/DOCX/TXT resume extraction)
         ──►  retrieval.py   (BM25 search over salary + question CSVs)
         ──►  coach.py       (Claude calls: structured outputs, adaptive
                              thinking, streaming, and an agentic tool-use
                              loop for chat)
```

Key API techniques demonstrated:

| Feature | Where |
|---|---|
| Structured outputs (`output_config.format` + JSON schema) | Fit Analysis |
| Adaptive thinking + streaming | Interview Prep, Salary Coach |
| Agentic tool use (`tool_runner` + `@beta_tool`) | Ask the Coach |
| RAG (retrieve-then-generate with cited sources) | Salary Coach, chat tools |

## Quick start

```bash
git clone https://github.com/<your-username>/ai-career-coach.git
cd ai-career-coach

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt

# Add your API key (get one at https://console.anthropic.com/settings/keys)
copy .env.example .env        # Windows  (cp on macOS/Linux)
# then edit .env and paste your key

uvicorn app.main:app --reload
```

Open **http://127.0.0.1:8000**, drop in your resume, paste a job description, and go.

## Data

`data/salary_benchmarks.csv` and `data/interview_questions.csv` ship as **illustrative sample datasets** (modeled on public BLS OES and H-1B disclosure aggregates). The app tells the model this and instructs it to add a disclaimer. To make salary advice production-grade, replace the CSV with real rows from:

- [BLS Occupational Employment Statistics](https://www.bls.gov/oes/) (free API)
- [H-1B LCA disclosure data](https://www.dol.gov/agencies/eta/foreign-labor/performance) (real salaries by employer/title/location)

The retrieval layer (`app/retrieval.py`) is a deliberately simple BM25 store — swap it for Chroma/pgvector + embeddings without touching the rest of the app.

## Roadmap

- [ ] SSE streaming of responses to the browser
- [ ] Real BLS/H-1B ingestion script
- [ ] Vector embeddings retrieval (Chroma)
- [ ] RAGAS-style eval harness for answer faithfulness
- [ ] Session persistence (save analyses per job application)

## Disclaimer

This tool provides general career-preparation guidance from an AI model over sample data. It is not financial, legal, or professional advice — verify salary figures against live sources before negotiating.
