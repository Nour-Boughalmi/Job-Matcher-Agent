import logging
from typing import Any

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import JsonOutputParser

from app.config import settings
from app.models.cv import CVData
from app.models.job import JobOffer
from app.models.match import MatchResult, SubScores
from app.services.embeddings import filter_by_similarity

logger = logging.getLogger(__name__)

# ── LangChain LCEL chain pour le scoring CV/offre ────────────────────────────

_SCORE_SYSTEM = """Tu es un expert RH. Évalue l'adéquation CV/offre.
Réponds UNIQUEMENT en JSON valide."""

_SCORE_HUMAN = """CV (résumé):
Nom: {name}
Compétences: {skills}
Expériences: {experiences}
Langues: {languages}

Offre:
Titre: {title}
Entreprise: {company}
Description: {description}
Exigences: {requirements}

Retourne JSON:
{{
  "overall_score": 0-100,
  "sub_scores": {{"skills": 0-100, "experience": 0-100, "language": 0-100}},
  "summary": "1-2 phrases expliquant le score"
}}"""

_score_prompt = ChatPromptTemplate.from_messages([
    ("system", _SCORE_SYSTEM),
    ("human", _SCORE_HUMAN),
])

_json_parser = JsonOutputParser()


def _build_score_chain():
    """Construit la LCEL chain de scoring."""
    llm = ChatOpenAI(
        model=settings.openai_model_score,
        temperature=0.2,
        api_key=settings.openai_api_key,
    )
    return _score_prompt | llm | _json_parser


def _heuristic_score(cv: CVData, job: JobOffer, similarity: float = 0.0) -> MatchResult:
    """Scoring heuristique granulaire et dynamique sans redondance."""
    import re

    cv_skills = [s.strip().lower() for s in cv.skills if s.strip()]
    job_full_text = f"{job.title} {job.company} {job.description} {job.requirements}".lower()
    job_title_lower = job.title.lower()
    job_req_lower = (job.requirements or "").lower()

    # 1. Compétences (Exactes, Partielles, et Overlap textuel)
    matched_skills = []
    for s in cv_skills:
        if s in job_full_text:
            matched_skills.append(s)
        elif len(s) > 4 and any(s in w or w in s for w in job_full_text.split() if len(w) > 4):
            matched_skills.append(s)
    matched_skills = list(dict.fromkeys(matched_skills))

    # Poids selon l'emplacement du match
    title_matches = [s for s in cv_skills if s in job_title_lower]
    req_matches = [s for s in cv_skills if s in job_req_lower]

    skill_base = (len(matched_skills) / max(len(cv_skills), 1)) * 55.0
    skill_req_bonus = min(25.0, len(req_matches) * 6.0)
    skill_title_bonus = min(20.0, len(title_matches) * 10.0)
    sim_boost = min(15.0, similarity * 35.0)

    # Calcul granulaire du score de compétences (30 à 98)
    skill_score = min(98.0, max(28.0, 30.0 + skill_base + skill_req_bonus + skill_title_bonus + sim_boost))

    # 2. Expérience et Séniorité
    # Estimation des années du candidat
    cand_years = 0
    for exp in cv.experiences:
        dur = exp.duration.lower()
        years_found = re.findall(r"(\d+)\s*(?:an|yr|year)", dur)
        if years_found:
            cand_years += int(years_found[0])
        else:
            cand_years += 2
    if cand_years == 0:
        cand_years = max(1, len(cv.experiences) * 2)

    # Détection des années requises par l'offre
    req_years_match = re.search(r"(\d+)\+?\s*(?:ans|years|années|an)", f"{job.requirements} {job.description}".lower())
    if req_years_match:
        required_years = int(req_years_match.group(1))
    elif any(w in job_title_lower for w in ["lead", "principal", "staff", "head", "architect"]):
        required_years = 7
    elif any(w in job_title_lower for w in ["senior", "expert", "confirmé"]):
        required_years = 5
    elif any(w in job_title_lower for w in ["junior", "stage", "intern", "alternance", "débutant"]):
        required_years = 1
    else:
        required_years = 3

    # Différentiel d'expérience
    diff = cand_years - required_years
    if diff >= 0:
        # Candidat a l'expérience requise (ou plus)
        if required_years <= 1 and cand_years > 5:
            # Légère surqualification
            exp_score = 78.0 + min(12.0, len(cv.experiences) * 2.0)
        else:
            exp_score = min(96.0, 80.0 + min(16.0, diff * 3.5))
    else:
        # Manque d'années pour le poste visé
        penalty = abs(diff) * 12.0
        exp_score = max(30.0, 75.0 - penalty)

    # 3. Langues
    lang_names = {l.name.lower(): (l.level or "").lower() for l in cv.languages}
    lang_score = 78.0
    needs_english = "english" in job_full_text or "anglais" in job_full_text
    needs_french = "français" in job_full_text or "french" in job_full_text

    has_en = any("anglais" in k or "english" in k for k in lang_names)
    has_fr = any("français" in k or "french" in k for k in lang_names)

    if needs_english:
        if has_en:
            en_lvl = next((v for k, v in lang_names.items() if "anglais" in k or "english" in k), "")
            if any(lvl in en_lvl for lvl in ["c2", "c1", "natif", "courant", "bilingue"]):
                lang_score += 16.0
            elif "b2" in en_lvl:
                lang_score += 10.0
            else:
                lang_score += 4.0
        else:
            lang_score -= 15.0

    if needs_french:
        if has_fr:
            lang_score += 6.0

    lang_score = min(100.0, max(45.0, lang_score))

    # 4. Score Global pondéré & différencié
    sim_component = min(100.0, similarity * 120.0)
    overall = round(
        skill_score * 0.45 +
        exp_score * 0.35 +
        lang_score * 0.10 +
        sim_component * 0.10,
        1
    )
    overall = min(99.0, max(18.0, overall))

    # 5. Résumé personnalisé et spécifique
    matched_display = [s.title() for s in matched_skills[:3]]
    if overall >= 75:
        if matched_display:
            summary = f"Forte affinité technique chez {job.company} ({', '.join(matched_display)}). Profil et séniorité ({cand_years} ans) bien adaptés aux attentes."
        else:
            summary = f"Profil globalement très adapté aux besoins de {job.company} pour le poste de {job.title}."
    elif overall >= 55:
        if diff < 0:
            summary = f"Bonne base technique ({', '.join(matched_display) if matched_display else 'compétences connexes'}). Poste chez {job.company} demandant davantage de séniorité ({required_years}+ ans)."
        else:
            summary = f"Correspondance solide avec {job.company} ({', '.join(matched_display) if matched_display else 'stack compatible'}). Quelques exigences spécifiques restent à valider."
    else:
        if diff < -2:
            summary = f"Écart de séniorité pour ce rôle de {job.title} chez {job.company} ({required_years}+ ans attendus vs {cand_years} ans)."
        else:
            summary = f"Correspondance partielle pour {job.title} chez {job.company}. Des compétences cibles du poste ne sont pas explicitement mentionnées dans le CV."

    return MatchResult(
        job_id=job.id,
        job_title=job.title,
        company=job.company,
        location=job.location,
        url=job.url,
        description=job.description,
        requirements=job.requirements,
        salary=job.salary,
        overall_score=overall,
        sub_scores=SubScores(
            skills=round(skill_score, 1),
            experience=round(exp_score, 1),
            language=round(lang_score, 1),
        ),
        summary=summary,
    )


def _llm_score(cv: CVData, job: JobOffer) -> MatchResult:
    """Score via la LCEL chain LangChain."""
    exp_str = "; ".join(f"{e.title} ({e.duration})" for e in cv.experiences[:5])
    lang_str = ", ".join(f"{l.name} ({l.level})" for l in cv.languages)

    chain = _build_score_chain()
    data: dict[str, Any] = chain.invoke({
        "name": cv.full_name,
        "skills": ", ".join(cv.skills[:30]),
        "experiences": exp_str or "N/A",
        "languages": lang_str or "N/A",
        "title": job.title,
        "company": job.company,
        "description": job.description[:2000],
        "requirements": job.requirements[:1000],
    })

    subs = data.get("sub_scores", {})
    return MatchResult(
        job_id=job.id,
        job_title=job.title,
        company=job.company,
        location=job.location,
        url=job.url,
        description=job.description,
        requirements=job.requirements,
        salary=job.salary,
        overall_score=float(data.get("overall_score", 0)),
        sub_scores=SubScores(
            skills=float(subs.get("skills", 0)),
            experience=float(subs.get("experience", 0)),
            language=float(subs.get("language", 0)),
        ),
        summary=data.get("summary", ""),
    )


async def match_cv_to_jobs(cv: CVData, jobs: list[JobOffer]) -> list[MatchResult]:
    if not jobs:
        return []

    cv_text = cv.to_embedding_text()
    job_map = {j.id: j for j in jobs}
    items = [(j.id, j.to_embedding_text()) for j in jobs]

    filtered = filter_by_similarity(cv_text, items)
    if not filtered:
        filtered = sorted(
            [(j.id, 0.0) for j in jobs],
            key=lambda x: x[0],
        )[:settings.embedding_top_k]

    results: list[MatchResult] = []
    use_llm = bool(settings.openai_api_key)

    for job_id, sim in filtered:
        job = job_map[job_id]
        if use_llm:
            try:
                result = _llm_score(cv, job)
            except Exception as e:
                logger.warning("LangChain scoring failed for %s: %s — bascule sur heuristique", job_id, e)
                use_llm = False
                result = _heuristic_score(cv, job, similarity=sim)
        else:
            result = _heuristic_score(cv, job, similarity=sim)
        result.embedding_similarity = round(sim, 3)
        results.append(result)

    results.sort(key=lambda r: r.overall_score, reverse=True)
    return results
