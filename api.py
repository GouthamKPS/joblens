import logging
import os
import tempfile
import re
from contextlib import asynccontextmanager
from pathlib import Path

import psycopg
from fastapi import APIRouter, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from google.genai import errors as genai_errors
from pydantic import BaseModel, Field

from database import get_connection
from embeddings import get_model
from fit import FitAnalysisError, JobNotFoundError, NoJobTextError, analyze_fit, load_job_chunks
from matching import search_for_profile
from parse_resume import ResumeParseError, ResumeProfile, extract_resume_text, parse_resume_text

MAX_UPLOAD_BYTES = 5 * 1024 * 1024
FRONTEND_DIR = Path(__file__).parent / "frontend"
SNIPPET_CHARS = 400

log = logging.getLogger("joblens")

class Snippet(BaseModel):
    chunk_id: int
    text: str

class SkillEvidence(BaseModel):
    skill: str
    evidence_chunk_id: int
    quote: str

class FitResponse(BaseModel):
    job_id: int
    summary: str
    matched_skills: list[SkillEvidence]
    missing_skills: list[SkillEvidence]
    citations: list[Snippet]

class JobMatch(BaseModel):
    job_id: int
    title: str
    company: str | None
    location: str | None
    url: str | None
    remote_allowed: bool
    score: float
    level_notes: list[str]
    snippet: Snippet
    also_posted_as: list[int]
    fit: FitResponse | None = None

class QueryInfo(BaseModel):
    role: str | None
    query_text: str

class SearchRequest(BaseModel):
    profile: ResumeProfile
    top_k: int = Field(10, ge=1, le=25)

class SearchResponse(BaseModel):
    queries: list[QueryInfo]
    jobs: list[JobMatch]

class FitRequest(BaseModel):
    profile: ResumeProfile

def job_meta(conn, job_ids):
    if not job_ids:
        return {}
    with conn.cursor() as cur:
        cur.execute("select id, url, remote_allowed from jobs where id = any(%s::bigint[])", (job_ids,))
        return {row[0]: (row[1], row[2]) for row in cur.fetchall()}

def clip_to_sentence(text, limit=SNIPPET_CHARS, slack=200):
    """Cuts text to next nearest fullstop"""
    text = text.strip()
    if len(text) <= limit:
        return text
    head = text[:limit].rstrip()
    if head[-1] in ".!?":
        return head
    end = re.search(r"[.!?](?=\s|$)|\n", text[limit:limit + slack])
    if end:
        return text[:limit + end.end()].strip()
    back = max(head.rfind(". "), head.rfind("! "), head.rfind("? "))
    if back >= limit // 2:
        return head[:back + 1]
    return head.rsplit(" ", 1)[0] + "…"

def to_job_match(job, meta):
    url, remote = meta.get(job["job_id"], (None, False))
    chunk = job["evidence"][0]
    return JobMatch(
        job_id=job["job_id"],
        title=job["title"],
        company=job["company_name"],
        location=job["location"],
        url=url,
        remote_allowed=bool(remote),
        score=job["score"],
        level_notes=job["level_note"],
        snippet=Snippet(chunk_id=chunk["chunk_id"], text=clip_to_sentence(chunk["content"].split("\n", 1)[-1])),
        also_posted_as=job["duplicate_job_ids"],
    )

@asynccontextmanager
async def lifespan(app):
    get_model()
    yield

app = FastAPI(title="JobLens API", version="1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

router = APIRouter(prefix="/v1")

@app.get("/health")
def health():
    return {"status": "ok"}

@router.post("/resume/parse", response_model=ResumeProfile)
def parse_resume_endpoint(file: UploadFile = File(...)):
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if not data:
        raise HTTPException(400, "The uploaded file is empty")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "The file is too large.")
    if not data.startswith(b"%PDF-"):
        raise HTTPException(400, "Please upload a PDF file.")

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "resume.pdf")
        with open(path, "wb") as f:
            f.write(data)
        try:
            text = extract_resume_text(path)
        except ResumeParseError as e:
            raise HTTPException(400, str(e))

    try:
        return parse_resume_text(text)
    except (ResumeParseError, genai_errors.APIError):
        log.warning("Resume parsing failed", exc_info=True)
        raise HTTPException(503, "Could not analyse the resume right now. Please try again.")

@router.post("/jobs/search", response_model=SearchResponse)
def search_jobs(req: SearchRequest):
    try:
        with get_connection() as conn:
            queries, jobs = search_for_profile(conn, req.profile, top_k=req.top_k)
            meta = job_meta(conn, [j["job_id"] for j in jobs])
    except ValueError as e:
        raise HTTPException(422, str(e))
    except psycopg.Error:
        log.warning("Database error during search", exc_info=True)
        raise HTTPException(503, "The job database is unavailable. Please try again.")

    return SearchResponse(
        queries=[QueryInfo(role=q["role"], query_text=q["query_text"]) for q in queries],
        jobs=[to_job_match(job, meta) for job in jobs],
    )

@router.post("/jobs/{job_id}/fit", response_model=FitResponse)
def job_fit(job_id: int, req: FitRequest):
    try:
        with get_connection() as conn:
            title, chunks = load_job_chunks(conn, job_id)
    except JobNotFoundError:
        raise HTTPException(404, "Job not found.")
    except NoJobTextError:
        raise HTTPException(422, "This post has no text to analyse.")
    except psycopg.Error:
        log.warning("Database error during fit analysis", exc_info=True)
        raise HTTPException(503, "The job database is unavailable. Pleaes try again.")

    try:
        result = analyze_fit(req.profile, title, chunks)
    except (FitAnalysisError, genai_errors.APIError):
        log.warning("Fit analysis failed", exc_info=True)
        raise HTTPException(503, "Could not analyse this job right now. Please try again.")

    return FitResponse(job_id=job_id, **result)
app.include_router(router)

if FRONTEND_DIR.is_dir():
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")