"""
Agent LangGraph (ReAct) — AI CV Analyzer
=========================================
Orchestre l'analyse complète d'un CV avec 4 outils :
  1. parse_cv        — extrait et structure le CV (texte brut → CVData JSON)
  2. fetch_jobs      — récupère les offres d'emploi depuis JSearch/mock
  3. score_matches   — score les correspondances CV/offre (embeddings + LLM)
  4. recommend       — génère les recommandations d'amélioration du CV

L'agent utilise un LLM (gpt-4o-mini) pour décider de l'ordre et du contexte
d'appel de chaque outil (pattern ReAct : Thought → Action → Observation → …).
"""

import asyncio
import json
import logging
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from app.config import settings
from app.models.cv import CVData
from app.models.job import JobOffer
from app.models.match import MatchResult, Recommendation

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# État partagé de l'agent
# ─────────────────────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    # Données persistées entre les étapes de l'agent
    raw_text: str
    cv_data: dict | None
    jobs: list[dict]
    matches: list[dict]
    recommendations: list[dict]
    job_title: str
    country: str


# ─────────────────────────────────────────────────────────────────────────────
# Outils de l'agent (@tool LangChain)
# ─────────────────────────────────────────────────────────────────────────────

@tool
def tool_parse_cv(raw_text: str) -> str:
    """
    Analyse et structure le texte brut d'un CV.
    Extrait : nom, email, téléphone, résumé, compétences, expériences, formations, langues.
    Retourne un JSON structuré représentant le CV.

    Args:
        raw_text: Le texte brut extrait du CV (PDF/image).
    """
    from app.services.cv_parser import parse_cv_to_json
    from app.services.cache import FileCache

    file_hash = FileCache.string_hash(raw_text)
    cv: CVData = parse_cv_to_json(raw_text, file_hash)
    result = cv.model_dump()
    result.pop("raw_text", None)
    return json.dumps(result, ensure_ascii=False)


@tool
def tool_fetch_jobs(job_title: str, country: str) -> str:
    """
    Recherche les offres d'emploi correspondant au titre et au pays.
    Utilise JSearch API (RapidAPI) ou des offres mock si pas de clé.

    Args:
        job_title: Le titre du poste recherché (ex: "Data Scientist").
        country: Le pays ciblé (ex: "france", "us", "uk").
    """
    from app.services.job_fetcher import fetch_jobs

    jobs: list[JobOffer] = asyncio.get_event_loop().run_until_complete(
        fetch_jobs(job_title, country)
    )
    result = [j.model_dump() for j in jobs]
    return json.dumps(result, ensure_ascii=False)


@tool
def tool_score_matches(cv_json: str, jobs_json: str) -> str:
    """
    Score l'adéquation entre un CV et une liste d'offres d'emploi.
    Utilise d'abord des embeddings TF-IDF pour filtrer, puis un LLM pour scorer.
    Retourne un JSON avec les scores détaillés (compétences, expérience, langue).

    Args:
        cv_json: Le CV structuré en JSON (sortie de tool_parse_cv).
        jobs_json: La liste des offres en JSON (sortie de tool_fetch_jobs).
    """
    from app.services.matcher import match_cv_to_jobs

    cv_data = CVData(**json.loads(cv_json))
    jobs_data = [JobOffer(**j) for j in json.loads(jobs_json)]

    matches: list[MatchResult] = asyncio.get_event_loop().run_until_complete(
        match_cv_to_jobs(cv_data, jobs_data)
    )
    result = [m.model_dump() for m in matches]
    return json.dumps(result, ensure_ascii=False)


@tool
def tool_recommend(cv_json: str, matches_json: str, jobs_json: str, job_title: str, country: str) -> str:
    """
    Génère des recommandations personnalisées pour améliorer le CV.
    Analyse les écarts entre le profil du candidat et les exigences des offres ciblées.
    Retourne 5 à 7 recommandations concrètes avec catégorie et priorité.

    Args:
        cv_json: Le CV structuré en JSON.
        matches_json: Les scores CV/offre en JSON.
        jobs_json: La liste des offres en JSON.
        job_title: Le poste ciblé.
        country: Le pays ciblé.
    """
    from app.services.recommendations import generate_recommendations

    cv_data = CVData(**json.loads(cv_json))
    matches_data = [MatchResult(**m) for m in json.loads(matches_json)]
    jobs_data = [JobOffer(**j) for j in json.loads(jobs_json)]

    recs: list[Recommendation] = asyncio.get_event_loop().run_until_complete(
        generate_recommendations(cv_data, matches_data, job_title, country, jobs_data)
    )
    result = [r.model_dump() for r in recs]
    return json.dumps(result, ensure_ascii=False)


# ─────────────────────────────────────────────────────────────────────────────
# Construction du graphe LangGraph
# ─────────────────────────────────────────────────────────────────────────────

TOOLS = [tool_parse_cv, tool_fetch_jobs, tool_score_matches, tool_recommend]

_AGENT_SYSTEM = """Tu es un agent expert en analyse de CV et matching emploi.

Tu as accès à 4 outils que tu dois utiliser dans cet ordre logique :
1. **tool_parse_cv** — Toujours commencer par structurer le CV
2. **tool_fetch_jobs** — Rechercher les offres adaptées au profil
3. **tool_score_matches** — Scorer l'adéquation CV/offres
4. **tool_recommend** — Générer les recommandations d'amélioration

Utilise chaque outil une fois. Après avoir utilisé les 4 outils, 
fournis un résumé structuré des résultats avec :
- Le profil du candidat (compétences clés, expérience)
- Les 3 meilleures offres avec leur score
- Les recommandations prioritaires pour améliorer le CV

Réponds en français."""


def _build_agent():
    """Construit et compile le graphe LangGraph ReAct."""
    llm = ChatOpenAI(
        model=settings.openai_model_agent,
        temperature=0.1,
        api_key=settings.openai_api_key,
    ).bind_tools(TOOLS)

    tool_node = ToolNode(TOOLS)

    def agent_node(state: AgentState):
        messages = state["messages"]
        response = llm.invoke(messages)
        return {"messages": [response]}

    def should_continue(state: AgentState) -> str:
        last_message = state["messages"][-1]
        if isinstance(last_message, AIMessage) and last_message.tool_calls:
            return "tools"
        return END

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)

    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")

    return graph.compile()


# Instance compilée (lazy singleton)
_compiled_agent = None


def get_agent():
    global _compiled_agent
    if _compiled_agent is None:
        _compiled_agent = _build_agent()
    return _compiled_agent


# ─────────────────────────────────────────────────────────────────────────────
# Point d'entrée principal
# ─────────────────────────────────────────────────────────────────────────────

async def run_cv_agent(
    raw_text: str,
    job_title: str,
    country: str,
) -> dict[str, Any]:
    """
    Exécute l'agent LangGraph complet pour analyser un CV.

    Args:
        raw_text: Texte brut extrait du CV.
        job_title: Titre du poste recherché.
        country: Pays ciblé.

    Returns:
        Dictionnaire avec cv, matches, recommendations, agent_steps et summary.
    """
    if not settings.openai_api_key:
        raise ValueError("OPENAI_API_KEY requis pour utiliser l'agent LangChain.")

    agent = get_agent()

    prompt = (
        f"Analyse ce CV pour le poste de **{job_title}** en **{country}**.\n\n"
        f"Texte du CV :\n{raw_text[:8000]}\n\n"
        f"Procède étape par étape : parse le CV, trouve les offres, score les correspondances, "
        f"puis génère des recommandations d'amélioration."
    )

    initial_state: AgentState = {
        "messages": [HumanMessage(content=prompt)],
        "raw_text": raw_text,
        "cv_data": None,
        "jobs": [],
        "matches": [],
        "recommendations": [],
        "job_title": job_title,
        "country": country,
    }

    logger.info("🤖 Démarrage de l'agent LangGraph pour '%s' en '%s'", job_title, country)

    # Exécuter le graphe (synchrone via thread pool pour FastAPI async)
    loop = asyncio.get_event_loop()
    final_state = await loop.run_in_executor(
        None, lambda: agent.invoke(initial_state)
    )

    # Extraire les résultats depuis les messages ToolMessage
    messages = final_state["messages"]
    cv_data = None
    jobs = []
    matches = []
    recommendations = []
    agent_steps = []

    for msg in messages:
        if isinstance(msg, ToolMessage):
            try:
                parsed = json.loads(msg.content)
                step = {"tool": msg.name, "output_preview": str(msg.content)[:200]}
                agent_steps.append(step)

                if msg.name == "tool_parse_cv":
                    cv_data = parsed
                elif msg.name == "tool_fetch_jobs":
                    jobs = parsed if isinstance(parsed, list) else []
                elif msg.name == "tool_score_matches":
                    matches = parsed if isinstance(parsed, list) else []
                elif msg.name == "tool_recommend":
                    recommendations = parsed if isinstance(parsed, list) else []
            except json.JSONDecodeError:
                logger.warning("Impossible de parser la sortie de l'outil %s", msg.name)

    # Récupérer le résumé final de l'agent
    summary = ""
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and not msg.tool_calls and msg.content:
            summary = msg.content
            break

    logger.info(
        "✅ Agent terminé — %d offres analysées, %d correspondances, %d recommandations",
        len(jobs), len(matches), len(recommendations),
    )

    return {
        "cv": cv_data,
        "matches": matches,
        "recommendations": recommendations,
        "jobs_fetched": len(jobs),
        "jobs_scored": len(matches),
        "agent_steps": agent_steps,
        "agent_summary": summary,
    }
