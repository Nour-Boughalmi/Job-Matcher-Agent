import hashlib
import math
import re
from collections import Counter

import numpy as np

from app.config import settings
from app.services.cache import FileCache

_embed_cache = FileCache("embeddings")

_TOKEN_RE = re.compile(r"[a-zA-ZÀ-ÿ0-9+#.\-]{2,}")


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


def _tfidf_vector(tokens: list[str], idf: dict[str, float]) -> dict[str, float]:
    tf = Counter(tokens)
    total = max(len(tokens), 1)
    vec: dict[str, float] = {}
    for term, count in tf.items():
        if term in idf:
            vec[term] = (count / total) * idf[term]
    return vec


def _build_idf(corpus: list[list[str]]) -> dict[str, float]:
    n = len(corpus)
    df: Counter = Counter()
    for tokens in corpus:
        df.update(set(tokens))
    return {term: math.log((n + 1) / (freq + 1)) + 1 for term, freq in df.items()}


def _dict_to_array(vec: dict[str, float], vocab: list[str]) -> np.ndarray:
    return np.array([vec.get(t, 0.0) for t in vocab], dtype=np.float32)


def embed_text(text: str, corpus: list[str] | None = None) -> list[float]:
    """
    TF-IDF local (gratuit, léger) — suffisant pour pré-filtrer les offres.
    Si corpus fourni, calcule IDF sur l'ensemble ; sinon unigrammes normalisés.
    """
    cache_key = f"emb:{hashlib.sha256(text.encode()).hexdigest()[:32]}"
    cached = _embed_cache.get(cache_key)
    if cached and not corpus:
        return cached

    tokens = _tokenize(text)
    if corpus:
        all_tokenized = [_tokenize(c) for c in corpus]
        idf = _build_idf(all_tokenized + [tokens])
        vocab = sorted(idf.keys())
        vec = _dict_to_array(_tfidf_vector(tokens, idf), vocab)
    else:
        vec = np.array(list(Counter(tokens).values()), dtype=np.float32)
        if vec.size == 0:
            return []

    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    result = vec.tolist()
    if not corpus:
        _embed_cache.set(cache_key, result)
    return result


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b:
        return 0.0
    min_len = min(len(a), len(b))
    va = np.array(a[:min_len])
    vb = np.array(b[:min_len])
    dot = np.dot(va, vb)
    norm = np.linalg.norm(va) * np.linalg.norm(vb)
    if norm == 0:
        return 0.0
    return float(dot / norm)


def filter_by_similarity(
    cv_text: str,
    items: list[tuple[str, str]],
    threshold: float | None = None,
    top_k: int | None = None,
) -> list[tuple[str, float]]:
    """
    items: [(id, text), ...]
    Calcule TF-IDF sur CV + offres ensemble pour un IDF cohérent.
    """
    threshold = threshold if threshold is not None else settings.embedding_threshold
    top_k = top_k if top_k is not None else settings.embedding_top_k

    corpus = [cv_text] + [text for _, text in items]
    all_tokenized = [_tokenize(c) for c in corpus]
    idf = _build_idf(all_tokenized)
    vocab = sorted(idf.keys())

    cv_vec = _dict_to_array(_tfidf_vector(all_tokenized[0], idf), vocab)
    cv_norm = np.linalg.norm(cv_vec)
    if cv_norm > 0:
        cv_vec = cv_vec / cv_norm

    scored = []
    for i, (item_id, _) in enumerate(items):
        job_vec = _dict_to_array(_tfidf_vector(all_tokenized[i + 1], idf), vocab)
        job_norm = np.linalg.norm(job_vec)
        if job_norm > 0:
            job_vec = job_vec / job_norm
        sim = float(np.dot(cv_vec, job_vec))
        scored.append((item_id, sim))

    scored.sort(key=lambda x: x[1], reverse=True)
    above_threshold = [(item_id, sim) for item_id, sim in scored if sim >= threshold]
    if len(above_threshold) >= top_k:
        return above_threshold[:top_k]
    return scored[:top_k]
