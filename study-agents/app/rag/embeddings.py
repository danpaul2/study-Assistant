"""Embedding factory. All providers are wrapped so vectors are unit-length
(=> FAISS squared-L2 distance d maps to cosine similarity 1 - d/2)."""
from __future__ import annotations

import hashlib
import math
import re
from functools import lru_cache

from langchain_core.embeddings import Embeddings

from app.config import get_settings


def _unit(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class NormalizedEmbeddings(Embeddings):
    def __init__(self, base: Embeddings):
        self.base = base

    def embed_documents(self, texts):
        return [_unit(v) for v in self.base.embed_documents(texts)]

    def embed_query(self, text):
        return _unit(self.base.embed_query(text))


_STOP = set("a an the of to in on at by for from with and or is are was were be been being it its this that these those as which who whom "
            "what when where why how do does did has have had not no than then so such can may will would should could into over under "
            "about each other their there they them you your we our i he she his her".split())


class HashEmbeddings(Embeddings):
    """Dependency-free feature-hashing bag-of-words(+bigrams). Offline fallback / tests."""

    def __init__(self, dim: int = 768):
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        words = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP]
        feats = words + [f"{a}_{b}" for a, b in zip(words, words[1:])]
        v = [0.0] * self.dim
        for f in feats:
            h = int(hashlib.md5(f.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0
        return [1 + math.log(x) if x > 0 else 0.0 for x in v]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


@lru_cache
def get_embeddings() -> Embeddings:
    s = get_settings()
    p = s.embedding_provider.lower()
    if p == "hash":
        base: Embeddings = HashEmbeddings()
    elif p == "ollama":
        from langchain_ollama import OllamaEmbeddings
        base = OllamaEmbeddings(model=s.ollama_embedding_model, base_url=s.llm_base_url)
    else:
        from langchain_huggingface import HuggingFaceEmbeddings
        base = HuggingFaceEmbeddings(model_name=s.embedding_model)
    return NormalizedEmbeddings(base)
