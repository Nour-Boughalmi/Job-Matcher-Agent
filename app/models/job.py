from pydantic import BaseModel, Field


class JobOffer(BaseModel):
    id: str
    title: str
    company: str = ""
    location: str = ""
    country: str = ""
    description: str = ""
    requirements: str = ""
    salary: str = ""
    url: str = ""
    posted_at: str = ""

    def to_embedding_text(self) -> str:
        return f"{self.title}\n{self.company}\n{self.description}\n{self.requirements}"
