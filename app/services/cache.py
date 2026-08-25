import hashlib
import json
import time
from pathlib import Path
from typing import Any

from app.config import settings


class FileCache:
    """Cache fichier avec TTL pour OCR, jobs, embeddings."""

    def __init__(self, namespace: str):
        self.dir = settings.cache_dir / namespace
        self.dir.mkdir(parents=True, exist_ok=True)
        self.ttl = settings.cache_ttl

    @staticmethod
    def _key_hash(key: str) -> str:
        return hashlib.sha256(key.encode()).hexdigest()[:16]

    def _path(self, key: str) -> Path:
        return self.dir / f"{self._key_hash(key)}.json"

    def get(self, key: str) -> Any | None:
        path = self._path(key)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if time.time() - data.get("_ts", 0) > self.ttl:
                path.unlink(missing_ok=True)
                return None
            return data.get("value")
        except (json.JSONDecodeError, OSError):
            return None

    def set(self, key: str, value: Any) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        path = self._path(key)
        payload = {"_ts": time.time(), "value": value}
        path.write_text(json.dumps(payload, ensure_ascii=False, default=str), encoding="utf-8")

    @staticmethod
    def file_hash(content: bytes) -> str:
        return hashlib.sha256(content).hexdigest()

    @staticmethod
    def string_hash(text: str) -> str:
        """Hash d'une chaîne de caractères (utilisé par l'agent pour le texte brut)."""
        return hashlib.sha256(text.encode("utf-8")).hexdigest()
