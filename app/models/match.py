from pydantic import BaseModel, Field


class SubScores(BaseModel):
    skills: float = 0.0
    experience: float = 0.0
    language: float = 0.0


class MatchResult(BaseModel):
    job_id: str
    job_title: str
    company: str
    location: str
    url: str
    description: str = ""
    requirements: str = ""
    salary: str = ""
    overall_score: float = 0.0
    sub_scores: SubScores = Field(default_factory=SubScores)
    embedding_similarity: float = 0.0
    summary: str = ""


class Recommendation(BaseModel):
    category: str
    priority: str
    suggestion: str
    rationale: str = ""
