"""Score every retriever on the labelled questions: hit rate, MRR, answers, citations, latency.

python -m robot_learning.assistant.evaluate run --split test --out reports/step5
python -m robot_learning.assistant.evaluate ask "how far can the left knee bend?"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from .answer import extract, load_sheets, structured_lookup
from .corpus import build_corpus, load_corpus, save_corpus
from .retrieval import HashEmbedder, StaticEmbedder, build_retrievers

QUESTIONS = Path(__file__).resolve().parent / "data" / "questions.json"
MODEL_DIR = Path("third_party/potion-base-8M")
POTION_SHA256 = {
    "model.safetensors": "f65d0f325faadc1e121c319e2faa41170d3fa07d8c89abd48ca5358d9a223de2",
    "vocab.txt": "1394523a67ddd404a825428018c0582a6998bcfa044ecbcbf1f4d71adb94c61c",
}
POTION_TARBALL = (
    "https://registry.npmjs.org/counterparts-model-potion/-/counterparts-model-potion-0.1.0.tgz"
)
KS = (1, 3, 5, 10)


def fetch_potion(dest: Path = MODEL_DIR) -> Path:
    """Download the npm tarball that carries the potion files, keep only pinned-hash files."""
    import io
    import tarfile
    import urllib.request

    dest.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(POTION_TARBALL, timeout=60) as r:  # noqa: S310 - fixed URL
        blob = r.read()
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
        for name, want in POTION_SHA256.items():
            data = tar.extractfile(f"package/{name}").read()
            if hashlib.sha256(data).hexdigest() != want:
                raise ValueError(f"{name} hash mismatch")
            (dest / name).write_bytes(data)
    return dest


def embedder(model_dir: Path = MODEL_DIR):
    if (model_dir / "model.safetensors").exists():
        for name, want in POTION_SHA256.items():
            if hashlib.sha256((model_dir / name).read_bytes()).hexdigest() != want:
                raise ValueError(f"{name} hash mismatch")
        return StaticEmbedder(model_dir)
    return HashEmbedder()


def first_gold_rank(hits, gold: set[str]) -> int | None:
    for i, h in enumerate(hits, 1):
        if h.chunk.cite() in gold:
            return i
    return None


def answer_correct(text: str, expected: list[str]) -> bool:
    low = text.lower()
    return all(e.lower() in low for e in expected)


def bootstrap_diff(a: np.ndarray, b: np.ndarray, n: int = 5000, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    d = a[idx].mean(1) - b[idx].mean(1)
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def evaluate(chunks, questions, emb, split: str | None) -> dict:
    qs = [q for q in questions if split in (None, "all") or q["split"] == split]
    t0 = time.perf_counter()
    retrievers = build_retrievers(chunks, emb)
    build_s = time.perf_counter() - t0
    sheets = load_sheets()
    per_q = {name: [] for name in retrievers}
    per_q["structured_lookup"] = []
    for q in qs:
        gold = set(q["gold"])
        for name, r in retrievers.items():
            t = time.perf_counter()
            hits = r.search(q["question"], 10)
            latency = time.perf_counter() - t
            rank = first_gold_rank(hits, gold)
            hint = r.rewrite(q["question"])[0] if hasattr(r, "rewrite") else ""
            ans = extract(q["question"], hits, hint=hint)
            per_q[name].append(
                {
                    "id": q["id"],
                    "category": q["category"],
                    "phrasing": q["phrasing"],
                    "rank": rank,
                    "rr": 1.0 / rank if rank else 0.0,
                    "answer_ok": answer_correct(ans.text, q["answer"]),
                    "citation_ok": bool(ans.citations) and ans.citations[0] in gold,
                    "latency_ms": 1000 * latency,
                    "answer": ans.text[:400],
                    "citations": ans.citations,
                }
            )
        sa = structured_lookup(q["question"], sheets) if sheets else None
        per_q["structured_lookup"].append(
            {
                "id": q["id"],
                "category": q["category"],
                "phrasing": q["phrasing"],
                "rank": None,
                "rr": 0.0,
                "answer_ok": bool(sa) and answer_correct(sa.text, q["answer"]),
                "citation_ok": False,
                "latency_ms": 0.0,
                "answer": sa.text if sa else "",
                "citations": sa.citations if sa else [],
            }
        )
    summary = {}
    for name, rows in per_q.items():

        def agg(rs):
            ranks = [r["rank"] for r in rs]
            out = {"n": len(rs)}
            for k in KS:
                out[f"hit@{k}"] = float(np.mean([bool(x and x <= k) for x in ranks]))
            out["mrr@10"] = float(np.mean([r["rr"] for r in rs]))
            out["answer_accuracy"] = float(np.mean([r["answer_ok"] for r in rs]))
            out["citation_accuracy"] = float(np.mean([r["citation_ok"] for r in rs]))
            out["latency_ms_p50"] = float(np.median([r["latency_ms"] for r in rs]))
            out["latency_ms_p95"] = float(np.percentile([r["latency_ms"] for r in rs], 95))
            return out

        s = {"all": agg(rows)}
        for key in ("category", "phrasing"):
            for v in sorted({r[key] for r in rows}):
                s[f"{key}={v}"] = agg([r for r in rows if r[key] == v])
        summary[name] = s
    base = np.array([r["rr"] for r in per_q["bm25"]])
    base_hit5 = np.array([bool(r["rank"] and r["rank"] <= 5) for r in per_q["bm25"]], dtype=float)
    base_ans = np.array([r["answer_ok"] for r in per_q["bm25"]], dtype=float)
    for name, rows in per_q.items():
        if name in ("bm25", "structured_lookup"):
            continue
        rr = np.array([r["rr"] for r in rows])
        h5 = np.array([bool(r["rank"] and r["rank"] <= 5) for r in rows], dtype=float)
        an = np.array([r["answer_ok"] for r in rows], dtype=float)
        summary[name]["vs_bm25"] = {
            "mrr_diff": float(rr.mean() - base.mean()),
            "mrr_diff_ci95": bootstrap_diff(rr, base),
            "hit5_diff": float(h5.mean() - base_hit5.mean()),
            "hit5_diff_ci95": bootstrap_diff(h5, base_hit5),
            "answer_diff": float(an.mean() - base_ans.mean()),
            "answer_diff_ci95": bootstrap_diff(an, base_ans),
        }
    return {
        "split": split,
        "questions": len(qs),
        "chunks": len(chunks),
        "embedder": type(emb).__name__,
        "index_build_s": build_s,
        "summary": summary,
        "per_question": per_q,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m robot_learning.assistant.evaluate")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--docs", action="store_true", help="also fetch the MuJoCo docs")
    b = sub.add_parser("build")
    b.add_argument("--out", default="reports/step5/corpus.jsonl")
    r = sub.add_parser("run")
    r.add_argument("--split", default="test", choices=["dev", "test", "all"])
    r.add_argument("--corpus", default="reports/step5/corpus.jsonl")
    r.add_argument("--out", default="reports/step5")
    a = sub.add_parser("ask")
    a.add_argument("question")
    a.add_argument("--corpus", default="reports/step5/corpus.jsonl")
    a.add_argument("--retriever", default="assistant")
    args = ap.parse_args(argv)
    if args.cmd == "fetch":
        print(fetch_potion())
        if args.docs:
            from .corpus import fetch_mujoco_docs

            print(fetch_mujoco_docs())
        return 0
    if args.cmd == "build":
        chunks = build_corpus()
        digest = save_corpus(chunks, Path(args.out))
        print(f"{len(chunks)} chunks, sha256 {digest}")
        return 0
    chunks = load_corpus(Path(args.corpus))
    emb = embedder()
    if args.cmd == "ask":
        r = build_retrievers(chunks, emb)[args.retriever]
        hits = r.search(args.question, 10)
        hint = r.rewrite(args.question)[0] if hasattr(r, "rewrite") else ""
        print(extract(args.question, hits, hint=hint).render())
        return 0
    questions = json.loads(QUESTIONS.read_text())
    res = evaluate(chunks, questions, emb, args.split)
    res["corpus_sha256"] = hashlib.sha256(Path(args.corpus).read_bytes()).hexdigest()
    res["questions_sha256"] = hashlib.sha256(QUESTIONS.read_bytes()).hexdigest()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"retrieval_{args.split}.json").write_text(json.dumps(res, indent=1))
    for name, s in res["summary"].items():
        a_ = s["all"]
        print(
            f"{name:18s} hit@1 {a_['hit@1']:.3f} hit@5 {a_['hit@5']:.3f} mrr {a_['mrr@10']:.3f} "
            f"ans {a_['answer_accuracy']:.3f} cite {a_['citation_accuracy']:.3f} "
            f"p50 {a_['latency_ms_p50']:.1f} ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
