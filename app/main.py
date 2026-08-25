import logging
from pathlib import Path

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.services.cv_parser import process_cv
from app.services.job_fetcher import fetch_jobs
from app.services.matcher import match_cv_to_jobs
from app.services.recommendations import generate_recommendations
from app.services.agent import run_cv_agent
from app.services.cv_parser import extract_raw_text

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"

app = FastAPI(
    title="AI CV Agent",
    version="2.0.0",
    description="Agent LangChain/LangGraph pour l'analyse de CV, le matching d'offres et les recommandations.",
)

app.mount("/static", StaticFiles(directory=WEB_DIR / "static"), name="static")
templates = Jinja2Templates(directory=WEB_DIR / "templates")


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


# ─────────────────────────────────────────────────────────────────────────────
# Route principale — Agent LangGraph (pipeline complet)
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/api/agent")
async def api_agent(
    cv_file: UploadFile = File(...),
    job_title: str = Form(...),
    country: str = Form(...),
):
    """
    Route principale : exécute l'agent LangGraph complet.
    L'agent raisonne en plusieurs étapes (ReAct) et orchestre :
      parse CV → fetch jobs → score matches → generate recommendations
    """
    try:
        content = await cv_file.read()
        if not content:
            return JSONResponse({"error": "Fichier CV vide."}, status_code=400)

        # Extraction du texte brut (OCR si nécessaire)
        raw_text = extract_raw_text(content, cv_file.filename or "cv.pdf")
        if not raw_text.strip():
            return JSONResponse(
                {"error": "Impossible d'extraire du texte du fichier. Vérifiez le format ou Tesseract."},
                status_code=400,
            )

        result = await run_cv_agent(raw_text, job_title.strip(), country.strip())
        return result

    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    except Exception as e:
        logger.exception("Agent failed")
        return JSONResponse({"error": f"Erreur interne: {e}"}, status_code=500)


# ─────────────────────────────────────────────────────────────────────────────
# Route legacy — Pipeline direct sans agent (rétrocompatibilité)
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/api/match")
async def api_match(
    cv_file: UploadFile = File(...),
    job_title: str = Form(...),
    country: str = Form(...),
):
    """
    Route legacy : pipeline direct sans agent LangGraph.
    Utilise les LCEL chains individuellement (plus rapide, moins de tokens).
    """
    try:
        content = await cv_file.read()
        if not content:
            return JSONResponse({"error": "Fichier CV vide."}, status_code=400)

        cv_data = await process_cv(content, cv_file.filename or "cv.pdf")
        jobs = await fetch_jobs(job_title.strip(), country.strip())
        matches = await match_cv_to_jobs(cv_data, jobs)
        recommendations = await generate_recommendations(
            cv_data, matches, job_title.strip(), country.strip(), jobs
        )

        return {
            "cv": cv_data.model_dump(),
            "matches": [m.model_dump() for m in matches],
            "recommendations": [r.model_dump() for r in recommendations],
            "jobs_fetched": len(jobs),
            "jobs_scored": len(matches),
        }
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    except Exception as e:
        logger.exception("Match failed")
        return JSONResponse({"error": f"Erreur interne: {e}"}, status_code=500)


# ─────────────────────────────────────────────────────────────────────────────
# Health check
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    from app.config import settings
    return {
        "status": "ok",
        "version": "2.0.0",
        "langchain": True,
        "llm_available": bool(settings.openai_api_key),
        "langsmith_tracing": settings.langchain_tracing_v2,
    }
