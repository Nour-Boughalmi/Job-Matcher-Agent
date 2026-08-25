import logging
from typing import Any

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import JsonOutputParser

from app.config import settings
from app.models.cv import CVData
from app.models.job import JobOffer
from app.models.match import MatchResult, Recommendation

logger = logging.getLogger(__name__)

# ── LangChain LCEL chain pour les recommandations ────────────────────────────

_RECOMMEND_SYSTEM = """Tu es un coach carrière expert. Analyse les écarts entre le CV et les offres ciblées.
Génère 5 à 7 recommandations concrètes et actionnables pour améliorer le CV.
Réponds UNIQUEMENT en JSON valide."""

_RECOMMEND_HUMAN = """CV actuel:
Compétences: {skills}
Expériences: {experiences}
Langues: {languages}
Résumé: {summary}

Poste visé: {job_title} ({country})

Top offres analysées:
{jobs_summary}

Écarts principaux détectés dans les scores:
{scores_summary}

Retourne JSON:
{{
  "recommendations": [
    {{
      "category": "compétences|expérience|langue|format|mots-clés",
      "priority": "haute|moyenne|basse",
      "suggestion": "action concrète",
      "rationale": "pourquoi"
    }}
  ]
}}
Génère entre 5 et 7 recommandations."""

_recommend_prompt = ChatPromptTemplate.from_messages([
    ("system", _RECOMMEND_SYSTEM),
    ("human", _RECOMMEND_HUMAN),
])

_json_parser = JsonOutputParser()


def _build_recommend_chain():
    """Construit la LCEL chain de recommandations."""
    llm = ChatOpenAI(
        model=settings.openai_model_recommend,
        temperature=0.4,
        api_key=settings.openai_api_key,
    )
    return _recommend_prompt | llm | _json_parser


def _fallback_recommendations(cv: CVData, job_title: str) -> list[Recommendation]:
    recs = [
        Recommendation(
            category="mots-clés",
            priority="haute",
            suggestion=f"Ajoutez les mots-clés spécifiques au poste « {job_title} » dans votre résumé et vos expériences.",
            rationale="Les ATS filtrent sur les termes exacts du titre visé.",
        ),
        Recommendation(
            category="compétences",
            priority="haute",
            suggestion="Listez vos compétences par catégorie (techniques, outils, soft skills) avec niveau de maîtrise.",
            rationale="Structure claire = meilleure lisibilité pour recruteurs et algorithmes.",
        ),
        Recommendation(
            category="expérience",
            priority="moyenne",
            suggestion="Quantifiez vos réalisations (%, €, délais) dans chaque poste.",
            rationale="Les chiffres rendent votre impact tangible.",
        ),
        Recommendation(
            category="langue",
            priority="moyenne",
            suggestion="Indiquez clairement le niveau CECRL (B2, C1…) pour chaque langue.",
            rationale="Les offres internationales exigent des niveaux explicites.",
        ),
        Recommendation(
            category="format",
            priority="basse",
            suggestion="Limitez le CV à 2 pages max, police unique, sections bien séparées.",
            rationale="Un format épuré améliore la lecture humaine et OCR.",
        ),
    ]
    if len(cv.skills) < 5:
        recs.append(Recommendation(
            category="compétences",
            priority="haute",
            suggestion="Enrichissez la section compétences — visez 8-12 compétences pertinentes pour le secteur.",
            rationale=f"Seulement {len(cv.skills)} compétence(s) détectée(s).",
        ))
    return recs[:7]


async def generate_recommendations(
    cv: CVData,
    matches: list[MatchResult],
    job_title: str,
    country: str,
    jobs: list[JobOffer],
) -> list[Recommendation]:
    if not matches:
        return _fallback_recommendations(cv, job_title)

    job_map = {j.id: j for j in jobs}
    jobs_summary = []
    for m in matches[:5]:
        j = job_map.get(m.job_id)
        if j:
            jobs_summary.append(f"- {j.title} @ {j.company}: exigences clés dans description")

    scores_summary = "\n".join(
        f"- {m.job_title}: global={m.overall_score}, skills={m.sub_scores.skills}, "
        f"exp={m.sub_scores.experience}, lang={m.sub_scores.language}"
        for m in matches[:5]
    )

    if not settings.openai_api_key:
        return _fallback_recommendations(cv, job_title)

    exp_str = "; ".join(f"{e.title} chez {e.company}" for e in cv.experiences[:5])
    lang_str = ", ".join(f"{l.name} ({l.level})" for l in cv.languages)

    try:
        chain = _build_recommend_chain()
        data: dict[str, Any] = chain.invoke({
            "skills": ", ".join(cv.skills),
            "experiences": exp_str or "N/A",
            "languages": lang_str or "N/A",
            "summary": cv.summary[:500],
            "job_title": job_title,
            "country": country,
            "jobs_summary": "\n".join(jobs_summary) or "N/A",
            "scores_summary": scores_summary,
        })
        recs = [Recommendation(**r) for r in data.get("recommendations", [])]
        return recs[:7] if recs else _fallback_recommendations(cv, job_title)
    except Exception as e:
        logger.warning("LangChain recommendations failed: %s", e)
        return _fallback_recommendations(cv, job_title)
