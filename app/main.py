"""AI Career Coach — FastAPI backend.

Run with:  uvicorn app.main:app --reload
"""

import os
from pathlib import Path

import anthropic
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

load_dotenv()  # pick up ANTHROPIC_API_KEY from .env before importing coach

from . import coach, parsing  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

app = FastAPI(title="AI Career Coach")


def require_api_key():
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise HTTPException(
            status_code=503,
            detail=(
                "No Anthropic API key configured. Copy .env.example to .env, "
                "add your key, and restart the server."
            ),
        )


def llm_error(e: Exception) -> HTTPException:
    if isinstance(e, anthropic.AuthenticationError):
        return HTTPException(401, "Invalid Anthropic API key — check your .env file.")
    if isinstance(e, anthropic.RateLimitError):
        return HTTPException(429, "Rate limited by the Anthropic API — wait a minute and retry.")
    if isinstance(e, anthropic.APIStatusError):
        return HTTPException(502, f"Anthropic API error ({e.status_code}): {e.message}")
    if isinstance(e, anthropic.APIConnectionError):
        return HTTPException(502, "Could not reach the Anthropic API — check your network.")
    return HTTPException(500, f"Unexpected error: {e}")


class AnalyzeRequest(BaseModel):
    resume_text: str
    jd_text: str


class SalaryRequest(BaseModel):
    resume_text: str
    jd_text: str
    location: str = ""


class ChatRequest(BaseModel):
    history: list[dict]  # [{"role": "user"|"assistant", "content": "..."}]
    resume_text: str | None = None


@app.post("/api/parse-resume")
async def parse_resume(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > 10 * 1024 * 1024:
        raise HTTPException(413, "File too large (max 10 MB).")
    try:
        text = parsing.extract_text(file.filename or "resume", data)
    except parsing.UnsupportedFileType as e:
        raise HTTPException(400, str(e))
    return {"text": text, "chars": len(text)}


@app.post("/api/analyze")
def analyze(req: AnalyzeRequest):
    require_api_key()
    _validate_inputs(req.resume_text, req.jd_text)
    try:
        return coach.analyze_gap(req.resume_text, req.jd_text)
    except Exception as e:
        raise llm_error(e)


@app.post("/api/interview-prep")
def interview_prep(req: AnalyzeRequest):
    require_api_key()
    _validate_inputs(req.resume_text, req.jd_text)
    try:
        return {"markdown": coach.interview_prep(req.resume_text, req.jd_text)}
    except Exception as e:
        raise llm_error(e)


@app.post("/api/salary")
def salary(req: SalaryRequest):
    require_api_key()
    _validate_inputs(req.resume_text, req.jd_text)
    try:
        return {"markdown": coach.salary_advice(req.resume_text, req.jd_text, req.location)}
    except Exception as e:
        raise llm_error(e)


@app.post("/api/chat")
def chat(req: ChatRequest):
    require_api_key()
    if not req.history or req.history[-1].get("role") != "user":
        raise HTTPException(400, "history must end with a user message")
    try:
        return {"reply": coach.coach_chat(req.history, req.resume_text)}
    except Exception as e:
        raise llm_error(e)


def _validate_inputs(resume_text: str, jd_text: str):
    if len(resume_text.strip()) < 100:
        raise HTTPException(400, "Resume text is too short — upload your resume first.")
    if len(jd_text.strip()) < 50:
        raise HTTPException(400, "Paste the full job description (at least a few sentences).")


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")


app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
