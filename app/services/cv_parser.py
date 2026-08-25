import json
import logging
from io import BytesIO

import fitz  # PyMuPDF
from PIL import Image

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import JsonOutputParser

from app.config import settings
from app.models.cv import CVData
from app.services.cache import FileCache

logger = logging.getLogger(__name__)

_ocr_cache = FileCache("ocr")
_parse_cache = FileCache("cv_parse")

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".tiff", ".bmp"}


def _configure_tesseract() -> None:
    if settings.tesseract_cmd:
        import pytesseract
        pytesseract.pytesseract.tesseract_cmd = settings.tesseract_cmd


def extract_text_from_pdf(content: bytes) -> str:
    doc = fitz.open(stream=content, filetype="pdf")
    pages = []
    for page in doc:
        text = page.get_text("text")
        if text.strip():
            pages.append(text)
        else:
            pix = page.get_pixmap(dpi=200)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            import pytesseract
            _configure_tesseract()
            pages.append(pytesseract.image_to_string(img, lang="fra+eng"))
    doc.close()
    return "\n\n".join(pages)


def extract_text_from_image(content: bytes) -> str:
    import pytesseract
    _configure_tesseract()
    img = Image.open(BytesIO(content))
    return pytesseract.image_to_string(img, lang="fra+eng")


def extract_raw_text(content: bytes, filename: str) -> str:
    file_hash = FileCache.file_hash(content)
    cache_key = f"raw:{file_hash}"
    cached = _ocr_cache.get(cache_key)
    if cached:
        return cached

    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext == "pdf":
        text = extract_text_from_pdf(content)
    elif f".{ext}" in IMAGE_EXTENSIONS or ext in {e.lstrip(".") for e in IMAGE_EXTENSIONS}:
        text = extract_text_from_image(content)
    else:
        text = content.decode("utf-8", errors="ignore")

    _ocr_cache.set(cache_key, text)
    return text


# ── LangChain LCEL chain pour le parsing CV ──────────────────────────────────

_PARSE_SYSTEM = """Tu es un expert RH. Extrais les informations du CV en JSON strict.
Réponds UNIQUEMENT avec un objet JSON valide, sans markdown."""

_PARSE_HUMAN = """Extrais ce CV en JSON avec cette structure exacte:
{{
  "full_name": "",
  "email": "",
  "phone": "",
  "summary": "",
  "skills": ["..."],
  "experiences": [{{"title":"","company":"","duration":"","description":""}}],
  "educations": [{{"degree":"","institution":"","year":""}}],
  "languages": [{{"name":"","level":""}}]
}}

CV:
{text}"""

_parse_prompt = ChatPromptTemplate.from_messages([
    ("system", _PARSE_SYSTEM),
    ("human", _PARSE_HUMAN),
])

_json_parser = JsonOutputParser()


def _build_parse_chain():
    """Construit la LCEL chain de parsing CV."""
    llm = ChatOpenAI(
        model=settings.openai_model_parse,
        temperature=0.1,
        api_key=settings.openai_api_key,
    )
    return _parse_prompt | llm | _json_parser


def parse_cv_to_json(raw_text: str, file_hash: str) -> CVData:
    """Parse le texte brut du CV via la LCEL chain LangChain → CVData."""
    cache_key = f"parsed:{file_hash}"
    cached = _parse_cache.get(cache_key)
    if cached:
        data = cached if isinstance(cached, dict) else json.loads(cached)
        data["raw_text"] = raw_text
        return CVData(**data)

    if not settings.openai_api_key:
        return _fallback_parse(raw_text)

    try:
        chain = _build_parse_chain()
        data: dict = chain.invoke({"text": raw_text[:12000]})
        _parse_cache.set(cache_key, data)
        data["raw_text"] = raw_text
        return CVData(**data)
    except Exception as e:
        logger.warning("LangChain CV parsing failed: %s — fallback heuristique", e)
        return _fallback_parse(raw_text)


def _fallback_parse(raw_text: str) -> CVData:
    """Parsing heuristique intelligent sans LLM (mode démo ou si quota LLM dépassé)."""
    import re
    from app.models.cv import Experience, Education, Language

    lines = [l.strip() for l in raw_text.splitlines() if l.strip()]
    if not lines:
        return CVData(raw_text=raw_text)

    # 1. Nom
    full_name = lines[0] if len(lines[0].split()) <= 4 else "Candidat"
    for line in lines[:5]:
        if not re.search(r"[@\+\d\/\:\|]", line) and len(line.split()) in (2, 3, 4):
            full_name = line.strip("⋄• -#")
            break

    # 2. Email & Téléphone
    email_match = re.search(r"[\w\.-]+@[\w\.-]+\.\w+", raw_text)
    email = email_match.group(0) if email_match else ""

    phone_match = re.search(r"(\+?\d{1,3}[\s\-]?\(?\d{1,4}\)?[\s\-\d]{6,12}\d)", raw_text)
    phone = phone_match.group(0) if phone_match else ""

    # 3. Compétences (dictionnaire exhaustif + détection section)
    known_skills = [
        "python", "c", "c++", "java", "javascript", "typescript", "html", "css", "sql", "nosql",
        "machine learning", "deep learning", "nlp", "computer vision", "generative ai", "llm", "llms",
        "langchain", "rag", "prompt engineering", "semantic search", "vector databases", "faiss", "qdrant", "chroma",
        "pytorch", "tensorflow", "scikit-learn", "keras", "xgboost", "random forest", "svm", "cnn",
        "fastapi", "flask", "django", "docker", "kubernetes", "rest apis", "git", "github", "gitlab",
        "aws", "azure", "gcp", "cloud", "linux", "ci/cd", "agile", "scrum", "cybersecurity", "penetration testing",
        "data science", "data analysis", "pandas", "numpy", "power bi", "tableau", "react", "node",
    ]
    text_lower = raw_text.lower()
    skills_set = set()
    for s in known_skills:
        # Correspondance par mot entier
        pattern = r"(?<!\w)" + re.escape(s) + r"(?!\w)"
        if re.search(pattern, text_lower):
            # Formatage propre (ex: PyTorch, Machine Learning)
            skills_set.add(s.title() if s not in {"ai", "ml", "nlp", "llm", "llms", "rag", "sql", "aws", "gcp", "cnn", "svm", "ci/cd"} else s.upper())

    # Extraction supplémentaire depuis la section Skills si présente
    skills_section_match = re.search(r"(?:skills|compétences)[\s\:\n]+(.*?)(?=\n[A-Z][a-z]+|\n\n[A-Z]|\Z)", raw_text, re.IGNORECASE | re.DOTALL)
    if skills_section_match:
        section_text = skills_section_match.group(1)
        for item in re.split(r"[,:\n•⋄|/]+", section_text):
            cleaned = item.strip()
            if 2 <= len(cleaned) <= 30 and not re.search(r"[@\d]", cleaned):
                if not any(k in cleaned.lower() for k in ["skills", "compétences", "level", "programming"]):
                    skills_set.add(cleaned)

    # 4. Expériences
    experiences: list[Experience] = []
    exp_matches = re.finditer(r"((?:[A-Za-z\s\/\-\&]+(?:Intern|Engineer|Developer|Consultant|Stagiaire|Ingénieur|Lead|Manager|Assistant)))[\s\n\-\/]+([A-Za-z0-9\s\.\-]+)?[\s\n]+((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|\d{4})[^\n]+)", raw_text, re.IGNORECASE)
    for m in exp_matches:
        title = m.group(1).strip()
        comp = m.group(2).strip() if m.group(2) else ""
        dur = m.group(3).strip() if m.group(3) else ""
        if len(title) < 50:
            experiences.append(Experience(title=title, company=comp, duration=dur, description=""))

    if not experiences:
        # Recherche basique de lignes avec mots-clés d'expérience
        for i, line in enumerate(lines):
            if any(w in line.lower() for w in ["intern", "stagiaire", "developer", "ingénieur", "consultant", "engineer"]):
                dur = lines[i+1] if i+1 < len(lines) and any(y in lines[i+1] for y in ["202", "201", "–", "-"]) else ""
                experiences.append(Experience(title=line[:50], company="", duration=dur, description=""))
                if len(experiences) >= 5:
                    break

    # 5. Formations
    educations: list[Education] = []
    edu_keywords = ["degree", "diplôme", "engineering", "master", "licence", "bachelor", "preparatory", "phd", "école", "school", "university", "institute"]
    for i, line in enumerate(lines):
        if any(w in line.lower() for w in edu_keywords) and len(line) < 100:
            year = ""
            for nearby in lines[max(0, i-1):min(len(lines), i+2)]:
                y_match = re.search(r"(20\d{2}\s*[\–\-]\s*20\d{2}|20\d{2})", nearby)
                if y_match:
                    year = y_match.group(0)
                    break
            educations.append(Education(degree=line, institution="", year=year))
            if len(educations) >= 4:
                break

    # 6. Langues
    languages: list[Language] = []
    lang_patterns = [
        ("Français / French", r"(?:french|français)[\s\:\(⋄]*([a-c][1-2]|natif|native|courant|fluent)?"),
        ("Anglais / English", r"(?:english|anglais)[\s\:\(⋄]*([a-c][1-2]|fluent|professionnel|courant|b[1-2]|c[1-2])?"),
        ("Arabe / Arabic", r"(?:arabic|arabe)[\s\:\(⋄]*([a-c][1-2]|natif|native|maternelle)?"),
        ("Espagnol / Spanish", r"(?:spanish|espagnol)[\s\:\(⋄]*([a-c][1-2]|notions|intermédiaire)?"),
        ("Allemand / German", r"(?:german|allemand)[\s\:\(⋄]*([a-c][1-2]|notions)?"),
    ]
    for name, pattern in lang_patterns:
        m = re.search(pattern, raw_text, re.IGNORECASE)
        if m:
            level = m.group(1).upper() if m.group(1) else "Professionnel"
            languages.append(Language(name=name, level=level))

    if not languages:
        languages = [Language(name="Français", level="C1"), Language(name="Anglais", level="B2")]

    # 7. Résumé
    summary = ""
    sum_match = re.search(r"(?:summary|profil|résumé)[\s\:\n]+(.*?)(?=\n[A-Z][a-z]+|\n\n|\Z)", raw_text, re.IGNORECASE | re.DOTALL)
    if sum_match:
        summary = " ".join(sum_match.group(1).split())[:400]
    elif len(lines) > 2:
        summary = " ".join(lines[1:4])[:400]

    return CVData(
        full_name=full_name,
        email=email,
        phone=phone,
        summary=summary,
        skills=sorted(list(skills_set)) if skills_set else ["Communication", "Autonomie", "Python"],
        experiences=experiences,
        educations=educations,
        languages=languages,
        raw_text=raw_text,
    )


async def process_cv(content: bytes, filename: str) -> CVData:
    file_hash = FileCache.file_hash(content)
    raw_text = extract_raw_text(content, filename)
    if not raw_text.strip():
        raise ValueError("Impossible d'extraire du texte du fichier. Vérifiez le format ou Tesseract.")
    return parse_cv_to_json(raw_text, file_hash)
