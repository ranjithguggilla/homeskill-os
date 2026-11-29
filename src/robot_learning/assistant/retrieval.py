"""Retrievers, from plain keyword search to the hybrid the assistant uses.

- ``grep``: count of query words found in the chunk (what searching the files by hand does);
- ``bm25``: Okapi BM25 over lower-cased word tokens (rank_bm25), the keyword baseline;
- ``bm25_ident``: BM25 over identifier-aware tokens: ``left_knee_joint`` also yields
  ``left``, ``knee`` and ``joint``, ``mj_jacSite`` yields ``jac`` and ``site``, words are
  Porter-stemmed;
- ``dense``: potion-base-8M static embeddings (mean of token vectors) in a FAISS inner-product
  index;
- ``hybrid``: reciprocal-rank fusion of ``bm25_ident`` and ``dense``;
- ``assistant``: ``hybrid`` on a query rewritten with the robot lexicon (joint names, "how far
  can X bend" -> range, "how strong" -> torque limit), plus an exact-entity boost for chunks
  whose title is a named joint, body, site, function or attribute in the query.

The lexicon was written from the dev questions only; the test questions were frozen first.
"""

from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .corpus import Chunk

_WORD = re.compile(r"[A-Za-z0-9_.+-]+")
_STOP = {
    "a",
    "an",
    "the",
    "of",
    "to",
    "in",
    "on",
    "at",
    "for",
    "and",
    "or",
    "is",
    "are",
    "be",
    "by",
    "do",
    "does",
    "what",
    "which",
    "how",
    "why",
    "when",
    "where",
    "who",
    "with",
    "from",
    "as",
    "it",
    "its",
    "this",
    "that",
    "if",
    "i",
    "my",
    "me",
    "can",
    "much",
    "many",
    "there",
    "their",
    "into",
    "about",
    "any",
    "up",
    "so",
    "should",
    "get",
    "gives",
    "give",
}


def plain_tokens(text: str) -> list[str]:
    return [
        t for t in (w.lower().strip(".-+") for w in _WORD.findall(text)) if t and t not in _STOP
    ]


_stemmer = None


def _stem(word: str) -> str:
    global _stemmer
    if _stemmer is None:
        import Stemmer  # PyStemmer

        _stemmer = Stemmer.Stemmer("english")
    return _stemmer.stemWord(word)


def ident_tokens(text: str) -> list[str]:
    out = []
    for raw in _WORD.findall(text):
        w = raw.strip(".-+")
        if not w:
            continue
        low = w.lower()
        if low in _STOP:
            continue
        parts = re.split(r"[_.\-/]", w)
        sub = []
        for p in parts:
            sub += re.findall(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+", p)
        sub = [s.lower() for s in sub if s and s.lower() not in _STOP]
        if len(sub) > 1:
            out.append(low)  # keep the compound identifier too
        out += [_stem(s) for s in sub] if sub else [_stem(low)]
    return out


@dataclass
class Hit:
    chunk: Chunk
    score: float


class Retriever:
    name = "base"

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks

    def scores(self, query: str) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError

    def search(self, query: str, k: int = 10) -> list[Hit]:
        s = self.scores(query)
        order = np.argsort(-s, kind="stable")[:k]
        return [Hit(self.chunks[i], float(s[i])) for i in order]


class GrepRetriever(Retriever):
    name = "grep"

    def __init__(self, chunks):
        super().__init__(chunks)
        self.low = [c.text.lower() for c in chunks]

    def scores(self, query):
        words = set(plain_tokens(query))
        return np.array([sum(w in t for w in words) for t in self.low], dtype=float)


class BM25Retriever(Retriever):
    name = "bm25"

    def __init__(self, chunks, tokenizer=plain_tokens, k1: float = 1.2, b: float = 0.75):
        from rank_bm25 import BM25Okapi

        super().__init__(chunks)
        self.tok = tokenizer
        self.bm25 = BM25Okapi([tokenizer(c.text) or ["_"] for c in chunks], k1=k1, b=b)

    def scores(self, query):
        q = self.tok(query)
        return np.asarray(self.bm25.get_scores(q), dtype=float) if q else np.zeros(len(self.chunks))


class StaticEmbedder:
    """potion-base-8M: WordPiece tokens -> mean of their rows -> L2-normalised 256-d vector."""

    def __init__(self, model_dir: Path):
        from safetensors.numpy import load_file
        from tokenizers import BertWordPieceTokenizer

        tensors = load_file(str(Path(model_dir) / "model.safetensors"))
        self.table = next(iter(tensors.values())).astype(np.float32)
        self.tok = BertWordPieceTokenizer(str(Path(model_dir) / "vocab.txt"), lowercase=True)
        self.dim = self.table.shape[1]

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, enc in enumerate(self.tok.encode_batch(list(texts), add_special_tokens=False)):
            ids = [t for t in enc.ids if t < len(self.table)]
            if ids:
                v = self.table[ids].mean(axis=0)
                out[i] = v / (np.linalg.norm(v) + 1e-12)
        return out


class HashEmbedder:
    """Deterministic offline stand-in with the same interface (CI and tests, no weights)."""

    dim = 256

    def encode(self, texts):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in ident_tokens(t):
                h = int(hashlib.md5(w.encode()).hexdigest()[:8], 16)
                out[i, h % self.dim] += 1.0 if (h >> 8) & 1 else -1.0
            n = np.linalg.norm(out[i])
            if n:
                out[i] /= n
        return out


class DenseRetriever(Retriever):
    name = "dense"

    def __init__(self, chunks, embedder):
        import faiss

        super().__init__(chunks)
        self.emb = embedder
        vecs = embedder.encode([c.text for c in chunks])
        self.index = faiss.IndexFlatIP(vecs.shape[1])
        self.index.add(vecs)

    def scores(self, query):
        qv = self.emb.encode([query])
        sims, idx = self.index.search(qv, len(self.chunks))
        out = np.zeros(len(self.chunks))
        out[idx[0]] = sims[0]
        return out


def rrf(
    score_lists: list[np.ndarray], k: int = 60, weights: list[float] | None = None
) -> np.ndarray:
    weights = weights or [1.0] * len(score_lists)
    total = np.zeros(len(score_lists[0]))
    for w, s in zip(weights, score_lists, strict=True):
        ranks = np.empty(len(s))
        ranks[np.argsort(-s, kind="stable")] = np.arange(1, len(s) + 1)
        total += w / (k + ranks)
    return total


class HybridRetriever(Retriever):
    name = "hybrid"

    def __init__(self, chunks, embedder, weights=(1.0, 1.0)):
        super().__init__(chunks)
        self.sparse = BM25Retriever(chunks, ident_tokens)
        self.dense = DenseRetriever(chunks, embedder)
        self.weights = list(weights)

    def scores(self, query):
        return rrf([self.sparse.scores(query), self.dense.scores(query)], weights=self.weights)


# Robot lexicon: everyday words for parts and properties, mapped to the asset's vocabulary.
PART_WORDS = {
    "knee": "knee",
    "elbow": "elbow",
    "wrist": "wrist",
    "ankle": "ankle",
    "foot": "ankle",
    "hip": "hip",
    "leg": "hip",
    "shoulder": "shoulder",
    "arm": "shoulder",
    "waist": "waist",
    "torso": "waist",
    "thumb": "hand_thumb",
    "index": "hand_index",
    "middle": "hand_middle",
}
MOTION_WORDS = {
    "tilt": "pitch",
    "lean": "pitch",
    "bend": "pitch",
    "nod": "pitch",
    "swing": "roll",
    "sideways": "roll",
    "twist": "yaw",
    "turn": "yaw",
}
PROPERTY_RULES = (
    (r"how far|how much can|degrees|bend|tilt|lean|swing", "range rad deg"),
    (r"torque|strong|weak|motor", "torque limit Nm actuator"),
    (r"heavy|weigh|mass", "total mass kg"),
    (r"how often|step size|timestep|step\b", "timestep"),
    (r"position vector|where in", "qpos index"),
    (r"point|hinge|axis", "axis"),
    (r"attach", "parent rotates body relative to"),
    (r"friction", "friction loss"),
    (r"standing|start|stand\b", "stand keyframe"),
    (r"frame", "frame conventions"),
)


# Short forms people use for API and attribute names.
TERM_ALIASES = {"jacobian": "jac", "integrate": "integratepos", "servo": "position"}
# Words that say which kind of source the question is about.
SOURCE_HINTS = {
    "asset": r"\bg1\b|\brobot\b|_joint|_link|keyframe|pelvis|hands?\b|finger",
    "mujoco_docs": r"mujoco|mjcf|attribute|element|function|\bmj_|\bmju_|sensor|geom|actuator\b",
    "notes": (
        r"project|policy|policies|homestride|incident|hardware|benchmark|training|onnx|vectoris"
    ),
}


class Assistant(Retriever):
    """Hybrid retrieval with lexicon rewriting, source hints and exact-entity boosts."""

    name = "assistant"

    def __init__(
        self,
        chunks,
        embedder,
        entity_boost: float = 0.02,
        anchor_boost: float = 0.02,
        source_boost: float = 0.004,
    ):
        super().__init__(chunks)
        self.hybrid = HybridRetriever(chunks, embedder)
        self.entity_boost = entity_boost
        self.anchor_boost = anchor_boost
        self.source_boost = source_boost
        self.titles = [c.title.lower() for c in chunks]
        self.kinds = np.array([c.kind for c in chunks])
        # anchor parts, e.g. actuator-position-kp -> {actuat, posit, kp}; mj_jacSite -> {jac, site}
        self.anchor_parts = []
        for c in chunks:
            parts = [
                t
                for t in ident_tokens(c.anchor.replace("-", " "))
                if "_" not in t and t not in ("mj", "mju", "mjs", "mjd")
            ]
            self.anchor_parts.append(set(parts))
        names = set()
        for c in chunks:
            if c.kind == "asset" and c.title.endswith("_joint"):
                names.add(c.title)
        self.joint_names = sorted(names)

    def rewrite(self, query: str) -> tuple[str, list[str]]:
        q = query.lower()
        entities = [w for w in re.findall(r"[a-z0-9_]+", q) if "_" in w]
        side = "left" if "left" in q else "right" if "right" in q else None
        part = next((PART_WORDS[w] for w in re.findall(r"[a-z]+", q) if w in PART_WORDS), None)
        motion = next(
            (MOTION_WORDS[w] for w in re.findall(r"[a-z]+", q) if w in MOTION_WORDS), None
        )
        if part and not entities:
            cands = [n for n in self.joint_names if f"{part}_" in n or n.startswith(part)]
            if side:
                cands = [n for n in cands if n.startswith(side)] or cands
            if motion:
                cands = [n for n in cands if motion in n] or cands
            entities += cands[:2] if len(cands) <= 2 else []
        extra = [phrase for pat, phrase in PROPERTY_RULES if re.search(pat, q)]
        return " ".join([query, *entities, *extra]), entities

    def scores(self, query):
        rewritten, entities = self.rewrite(query)
        s = self.hybrid.scores(rewritten)
        for e in entities:
            for i, t in enumerate(self.titles):
                if t == e or t.endswith(e):
                    s[i] += self.entity_boost
        q_terms = set(ident_tokens(rewritten))
        q_terms |= {TERM_ALIASES[t] for t in list(q_terms) if t in TERM_ALIASES}
        for i, parts in enumerate(self.anchor_parts):
            if parts and (len(parts) >= 2 or len(next(iter(parts))) >= 6) and parts <= q_terms:
                s[i] += self.anchor_boost * min(len(parts), 3) / 3
        low = query.lower()
        for kind, pat in SOURCE_HINTS.items():
            if re.search(pat, low):
                s[self.kinds == kind] += self.source_boost
        return s


def build_retrievers(chunks, embedder) -> dict[str, Retriever]:
    return {
        "grep": GrepRetriever(chunks),
        "bm25": BM25Retriever(chunks),
        "bm25_ident": BM25Retriever(chunks, ident_tokens),
        "dense": DenseRetriever(chunks, embedder),
        "hybrid": HybridRetriever(chunks, embedder),
        "assistant": Assistant(chunks, embedder),
    }


def timed_search(r: Retriever, query: str, k: int = 10) -> tuple[list[Hit], float]:
    t0 = time.perf_counter()
    hits = r.search(query, k)
    return hits, time.perf_counter() - t0
