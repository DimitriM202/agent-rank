"""Client Mistral avec cache disque : chaque appel identique n'est payé qu'une fois.

Le cache est un fichier JSON Lines (`results/llm_cache.jsonl`) : une ligne par
appel, clé = empreinte SHA-256 de la requête. Sans clé d'API, seules les
réponses déjà en cache sont disponibles (sinon `CacheMiss`).
"""
import hashlib
import json
import threading
import time
from pathlib import Path

from pydantic import BaseModel

from .config import CACHE_FILE, EMBED_MODEL


class CacheMiss(Exception):
    """Réponse absente du cache et pas de clé d'API pour l'obtenir."""


def text_of(content) -> str:
    """Texte d'une réponse. Les modèles qui raisonnent renvoient des blocs : on ne garde que le texte."""
    if content is None or isinstance(content, str):
        return content or ""
    return "".join(getattr(c, "text", "") for c in content if getattr(c, "type", None) == "text")


class LLM:
    def __init__(self, api_key: str | None, cache_path: Path = CACHE_FILE, client=None):
        if client is None and api_key:
            from mistralai.client import Mistral

            client = Mistral(api_key=api_key, timeout_ms=120_000)
        self.client = client
        self.cache_path = cache_path
        self.cache: dict[str, object] = {}
        self.used_keys: set[str] = set()  # clés demandées pendant cette exécution
        self.lock = threading.Lock()
        self.api_calls = 0
        self.cache_hits = 0
        self.tokens: dict[str, dict[str, int]] = {}  # jetons réellement facturés, par modèle
        if cache_path.exists():
            for line in cache_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    entry = json.loads(line)
                    self.cache[entry["key"]] = entry["result"]

    # --- cache -------------------------------------------------------------
    def _cached(self, payload: dict, call):
        key = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        with self.lock:
            self.used_keys.add(key)
            if key in self.cache:
                self.cache_hits += 1
                return self.cache[key]
        if self.client is None:
            raise CacheMiss(payload.get("kind", "appel"))
        result = self._with_retry(call)
        with self.lock:
            self.api_calls += 1
            self.cache[key] = result
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "kind": payload["kind"], "result": result}, ensure_ascii=False) + "\n")
        return result

    @staticmethod
    def _with_retry(call, attempts: int = 8):
        """Réessaie en cas de limite de débit (429) ou d'erreur serveur (5xx, y compris Cloudflare 52x)."""
        delay = 2.0
        for attempt in range(attempts):
            try:
                return call()
            except Exception as exc:  # erreurs du SDK : on regarde le code HTTP
                status = getattr(exc, "status_code", None) or getattr(getattr(exc, "raw_response", None), "status_code", None)
                retryable = status == 429 or (status or 0) >= 500 or "timeout" in type(exc).__name__.lower()
                if not retryable or attempt == attempts - 1:
                    raise
                time.sleep(delay)
                delay = min(delay * 2, 60)

    def _count(self, model: str, res) -> None:
        usage = getattr(res, "usage", None)
        with self.lock:
            t = self.tokens.setdefault(model, {"in": 0, "out": 0})
            t["in"] += getattr(usage, "prompt_tokens", 0) or 0
            t["out"] += getattr(usage, "completion_tokens", 0) or 0

    def prune(self) -> int:
        """Réécrit le cache en ne gardant que les réponses demandées pendant cette exécution."""
        lines = self.cache_path.read_text(encoding="utf-8").splitlines()
        kept = [line for line in lines if line.strip() and json.loads(line)["key"] in self.used_keys]
        self.cache_path.write_text("\n".join(kept) + "\n", encoding="utf-8")
        return len(lines) - len(kept)

    # --- appels ------------------------------------------------------------
    def chat(self, model: str, messages: list[dict], temperature: float = 0.2, max_tokens: int = 1200,
             response_format: dict | None = None, reasoning_effort: str | None = None) -> str:
        payload = {"kind": "chat", "model": model, "messages": messages, "temperature": temperature,
                   "max_tokens": max_tokens, "response_format": response_format}
        if reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort

        def call():
            kwargs = dict(model=model, messages=messages, temperature=temperature, max_tokens=max_tokens,
                          random_seed=42)
            if response_format:
                kwargs["response_format"] = response_format
            if reasoning_effort:
                kwargs["reasoning_effort"] = reasoning_effort
            res = self.client.chat.complete(**kwargs)
            self._count(model, res)
            return text_of(res.choices[0].message.content)

        return self._cached(payload, call)

    def chat_json(self, model: str, messages: list[dict], schema: type[BaseModel], max_tokens: int = 6000,
                  reasoning_effort: str | None = None) -> BaseModel:
        """Réponse JSON structurée, validée par un modèle Pydantic."""
        from mistralai.extra.utils.response_format import response_format_from_pydantic_model

        fmt = response_format_from_pydantic_model(schema)
        text = self.chat(model, messages, temperature=0.0, max_tokens=max_tokens, response_format=fmt,
                         reasoning_effort=reasoning_effort)
        return schema.model_validate_json(text)

    def embed(self, texts: list[str]) -> list[list[float]]:
        payload = {"kind": "embed", "model": EMBED_MODEL, "inputs": texts}

        def call():
            res = self.client.embeddings.create(model=EMBED_MODEL, inputs=texts)
            self._count(EMBED_MODEL, res)
            return [[round(x, 6) for x in d.embedding] for d in res.data]

        return self._cached(payload, call)
