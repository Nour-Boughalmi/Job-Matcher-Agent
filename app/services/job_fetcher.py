import hashlib
import logging

import httpx
from httpx import HTTPStatusError

from app.config import settings
from app.models.job import JobOffer
from app.services.cache import FileCache

logger = logging.getLogger(__name__)
_jobs_cache = FileCache("jobs")


def _mock_jobs(job_title: str, country: str) -> list[JobOffer]:
    """Offres fictives pour démo sans clé API."""
    templates = [
        {
            "title": f"Senior {job_title}",
            "company": "TechCorp International",
            "description": f"Conception d'architectures distribuées, APIs robustes, cloud AWS, conteneurisation Docker/Kubernetes et CI/CD.",
            "requirements": "5+ ans d'expérience, maîtrise de Python/FastAPI ou Go, architecture microservices, anglais courant.",
        },
        {
            "title": f"{job_title} — Full Remote",
            "company": "StartupFlow",
            "description": f"Développement backend et pipelines de données au sein d'une équipe produit distribuée en méthode Agile.",
            "requirements": "3+ ans d'expérience, autonomie, maîtrise de SQL/PostgreSQL, Git et travail asynchrone.",
        },
        {
            "title": f"Junior {job_title}",
            "company": "DataVision Lab",
            "description": f"Rejoignez notre équipe technique junior. Participation au développement d'applications, scripts et tests unitaires.",
            "requirements": "Diplôme Bac+5/Master informatique, bonnes bases de programmation, esprit d'apprentissage.",
        },
        {
            "title": f"Lead {job_title}",
            "company": "Enterprise Global Solutions",
            "description": f"Pilotage technique d'une squad de 6 développeurs, définition des standards de code, revue d'architecture cloud.",
            "requirements": "7+ ans d'expérience, leadership technique éprouvé, expertise cloud et bases de données à forte charge.",
        },
        {
            "title": f"{job_title} Consultant",
            "company": "ConsultPro & Partners",
            "description": f"Accompagnement de clients grands comptes dans la modernisation de leur système d'information et APIs métier.",
            "requirements": "4+ ans d'expérience en cabinet ou ESN, excellentes capacités rédactionnelles et relationnelles.",
        },
        {
            "title": f"{job_title} — Machine Learning & R&D",
            "company": "InnovateLab AI",
            "description": f"Intégration de modèles de Machine Learning, pipelines ETL et traitement de données massives en production.",
            "requirements": "3 à 5 ans d'expérience, connaissances en Machine Learning/Data, Python, Docker et environnements scientifiques.",
        },
        {
            "title": f"Freelance {job_title}",
            "company": "FlexWork Agency",
            "description": f"Mission freelance pour renforcer le pôle applicatif d'un acteur e-commerce (refonte API et optimisation de requêtes).",
            "requirements": "3+ ans d'expérience, maîtrise de Flask/FastAPI ou Django, PostgreSQL et Docker.",
        },
        {
            "title": f"{job_title} Cloud & DevOps",
            "company": "NextGen Systems",
            "description": f"Automatisation des déploiements, observabilité, monitoring et optimisation de la scalabilité applicative.",
            "requirements": "4+ ans d'expérience, pratique d'AWS/GCP, Terraform, Docker, CI/CD et scripting.",
        },
        {
            "title": f"{job_title} / Tech Lead",
            "company": "Digital Scale",
            "description": f"Rôle polyvalent alliant delivery technique, mentorat de développeurs juniors et choix technologiques structurants.",
            "requirements": "6+ ans d'expérience, solide bagage technique backend, communication transverse.",
        },
        {
            "title": f"{job_title} — Scale-up Fintech",
            "company": "FastTrack Tech",
            "description": f"Développement de fonctionnalités transactionnelles sécurisées, haute disponibilité et conformité.",
            "requirements": "3+ ans d'expérience, rigueur, tests automatisés, PostgreSQL et sécurité web.",
        },
        {
            "title": f"Principal {job_title}",
            "company": "Apex Cloud & Data",
            "description": f"Orientation stratégique technique, gouvernance des architectures d'entreprise et veille technologique avancée.",
            "requirements": "8+ ans d'expérience, vision d'architecture d'envergure, conception de plateformes globales.",
        },
        {
            "title": f"{job_title} Product & UI/UX",
            "company": "FutureForge Studios",
            "description": f"Collaboration étroite avec les Product Managers et designers pour concevoir des parcours utilisateurs optimisés.",
            "requirements": "2 à 4 ans d'expérience, sensibilité produit, pratique des méthodes agiles Scrum/Kanban.",
        },
        {
            "title": f"{job_title} — Hybride",
            "company": "Prime Advisory",
            "description": f"Maintenance évolutive, refactorisation et création de nouveaux modules métiers dans une ambiance collaborative.",
            "requirements": "2+ ans d'expérience, esprit d'équipe, bonne maîtrise des outils collaboratifs Git et Jira.",
        },
        {
            "title": f"Staff {job_title}",
            "company": "OmniCore Technologies",
            "description": f"Résolution de goulots d'étranglement de performance, design de systèmes résilients multi-régions.",
            "requirements": "8+ ans d'expérience, expertise profonde des systèmes distribués et architecture.",
        },
        {
            "title": f"{job_title} Data & Analytics",
            "company": "Insight Metrics",
            "description": f"Mise en place de tableaux de bord, analyse de métriques d'usage et ingestion de flux de données.",
            "requirements": "2 à 4 ans d'expérience, compétences en SQL, manipulation de données et reporting.",
        },
    ]
    import re
    offers = []
    for i, t in enumerate(templates):
        job_id = hashlib.md5(f"{job_title}:{country}:{i}".encode()).hexdigest()[:12]
        comp_slug = re.sub(r"[^a-z0-9]+", "-", t["company"].lower()).strip("-")
        title_slug = re.sub(r"[^a-z0-9]+", "-", t["title"].lower()).strip("-")

        job_portals = [
            f"https://www.welcometothejungle.com/fr/companies/{comp_slug}/jobs/{title_slug}_{job_id}",
            f"https://www.linkedin.com/jobs/view/{job_id}",
            f"https://fr.indeed.com/viewjob?jk={job_id}&q={title_slug}",
            f"https://www.hellowork.com/fr-fr/emplois/{job_id}.html",
            f"https://www.apec.fr/candidat/recherche-emploi.html/emploi/detail-offre/{job_id}W",
        ]
        job_url = job_portals[i % len(job_portals)]
        offers.append(JobOffer(
            id=job_id,
            title=t["title"],
            company=t["company"],
            location=country,
            country=country,
            description=t["description"],
            requirements=t["requirements"],
            url=job_url,
        ))
    return offers


async def fetch_jobs(job_title: str, country: str, num_pages: int = 2) -> list[JobOffer]:
    cache_key = f"{job_title.lower()}:{country.lower()}:{num_pages}"
    cached = _jobs_cache.get(cache_key)
    if cached:
        return [JobOffer(**j) for j in cached]

    if not settings.rapidapi_key:
        logger.warning("RAPIDAPI_KEY absent — utilisation des offres mock.")
        offers = _mock_jobs(job_title, country)
        _jobs_cache.set(cache_key, [o.model_dump() for o in offers])
        return offers

    query = f"{job_title} in {country}"
    params = {"query": query, "page": "1", "num_pages": str(num_pages)}

    try:
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.get(
                settings.jsearch_url,
                params=params,
                headers={
                    "X-RapidAPI-Key": settings.rapidapi_key,
                    "X-RapidAPI-Host": settings.jsearch_host,
                },
            )
            response.raise_for_status()
            data = response.json()
    except HTTPStatusError as exc:
        status = exc.response.status_code
        logger.warning(
            "RapidAPI a retourné %s — clé invalide ou quota dépassé. "
            "Utilisation des offres mock.",
            status,
        )
        offers = _mock_jobs(job_title, country)
        _jobs_cache.set(cache_key, [o.model_dump() for o in offers])
        return offers
    except httpx.RequestError as exc:
        logger.warning("Erreur réseau RapidAPI : %s — utilisation des offres mock.", exc)
        offers = _mock_jobs(job_title, country)
        _jobs_cache.set(cache_key, [o.model_dump() for o in offers])
        return offers

    offers: list[JobOffer] = []
    for item in data.get("data", [])[:20]:
        apply_link = item.get("job_apply_link")
        if not apply_link and item.get("apply_options"):
            options = item.get("apply_options")
            if isinstance(options, list) and len(options) > 0 and options[0].get("apply_link"):
                apply_link = options[0].get("apply_link")
        if not apply_link:
            apply_link = item.get("job_google_link") or item.get("job_offer_url") or ""

        offers.append(JobOffer(
            id=item.get("job_id") or hashlib.md5(item.get("job_title", "").encode()).hexdigest()[:12],
            title=item.get("job_title", ""),
            company=item.get("employer_name", ""),
            location=item.get("job_city", "") or item.get("job_country", ""),
            country=item.get("job_country", country),
            description=item.get("job_description", "")[:3000],
            requirements=item.get("job_highlights", {}).get("Qualifications", [""])[0] if isinstance(item.get("job_highlights"), dict) else "",
            salary=item.get("job_salary", "") or "",
            url=apply_link,
            posted_at=item.get("job_posted_at_datetime_utc", ""),
        ))

    if not offers:
        offers = _mock_jobs(job_title, country)

    _jobs_cache.set(cache_key, [o.model_dump() for o in offers])
    return offers
