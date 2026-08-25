from pydantic import BaseModel, Field


class Experience(BaseModel):
    title: str = ""
    company: str = ""
    duration: str = ""
    description: str = ""


class Education(BaseModel):
    degree: str = ""
    institution: str = ""
    year: str = ""


class Language(BaseModel):
    name: str = ""
    level: str = ""


class CVData(BaseModel):
    full_name: str = ""
    email: str = ""
    phone: str = ""
    summary: str = ""
    skills: list[str] = Field(default_factory=list)
    experiences: list[Experience] = Field(default_factory=list)
    educations: list[Education] = Field(default_factory=list)
    languages: list[Language] = Field(default_factory=list)
    raw_text: str = ""

    def to_embedding_text(self) -> str:
        parts = [
            self.summary,
            "Skills: " + ", ".join(self.skills),
        ]
        for exp in self.experiences:
            parts.append(f"{exp.title} at {exp.company}: {exp.description}")
        for edu in self.educations:
            parts.append(f"{edu.degree} - {edu.institution}")
        return "\n".join(p for p in parts if p.strip())
