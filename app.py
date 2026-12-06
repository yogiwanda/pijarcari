"""
PijarCari — Mesin Pencari Artikel Edukasi Kesehatan Mental & Psikologi
Backend FastAPI untuk perbandingan TF-IDF VSM vs Okapi BM25.
"""

from __future__ import annotations

import json
import math
import pickle
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

BASE_DIR = Path(__file__).resolve().parent
CORPUS_PATH = BASE_DIR / "data" / "corpus.jsonl"
INDEX_PATH = BASE_DIR / "index" / "index.pkl"
STEM_CACHE_PATH = BASE_DIR / "index" / "stem_cache.json"
RESULTS_DIR = BASE_DIR / "results"
WEB_DIR = BASE_DIR / "web"

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
TOKEN_PATTERN = re.compile(r"[a-z]+(?:-[a-z]+)*")

EXTRA_STOPWORDS = {
    "atas", "kamu", "aku", "kalian", "kami", "pijar", "berpijar", "salam",
    "sih", "deh", "nih", "dong", "kok", "kan", "lho", "yuk", "ayo",
}

STEM_OVERRIDE = {
    "mengatasi": "atasi", "diatasi": "atasi", "teratasi": "atasi",
    "atasi": "atasi", "mengatasinya": "atasi", "diatasinya": "atasi",
}

CRISIS_WORDS = [
    "bunuh diri", "mengakhiri hidup", "menyakiti diri", "melukai diri", "self harm",
]

BENCHMARK_QUERIES = [
    ("Q01", "cara mengatasi kecemasan"),
    ("Q02", "ciri ciri depresi"),
    ("Q03", "stres di tempat kerja"),
    ("Q04", "burnout kelelahan kerja"),
    ("Q05", "serangan panik"),
    ("Q06", "gangguan bipolar"),
    ("Q07", "trauma masa kecil"),
    ("Q08", "mengatasi rasa kesepian"),
    ("Q09", "hubungan toxic dengan pasangan"),
    ("Q10", "meningkatkan harga diri"),
    ("Q11", "perundungan atau bullying"),
    ("Q12", "fobia dan rasa takut berlebihan"),
    ("Q13", "anak dengan autisme"),
    ("Q14", "gangguan makan"),
    ("Q15", "baby blues setelah melahirkan"),
    ("Q16", "kecanduan"),
]


class Preprocessor:
    """Pipeline praproses teks bahasa Indonesia yang identik dengan notebook."""

    def __init__(self, cache_path: Path | None = None) -> None:
        self.stemmer = StemmerFactory().create_stemmer()
        self.stopwords = set(StopWordRemoverFactory().get_stop_words()) | EXTRA_STOPWORDS
        self.cache: dict[str, str] = {}
        if cache_path and cache_path.exists():
            self.cache = json.loads(cache_path.read_text(encoding="utf-8"))

    def clean(self, text: str) -> str:
        text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
        return URL_PATTERN.sub(" ", text.lower())

    def tokenize(self, text: str) -> list[str]:
        return TOKEN_PATTERN.findall(self.clean(text))

    def remove_stopwords(self, tokens: list[str]) -> list[str]:
        return [t for t in tokens if t not in self.stopwords and len(t) >= 2]

    def stem_token(self, token: str) -> str:
        if token in STEM_OVERRIDE:
            return STEM_OVERRIDE[token]
        if token not in self.cache:
            self.cache[token] = self.stemmer.stem(token)
        return self.cache[token]

    def process_with_trace(self, text: str) -> dict[str, list[str]]:
        tokens = self.tokenize(text)
        without_stop = self.remove_stopwords(tokens)
        stems = [self.stem_token(t) for t in without_stop]
        terms = [s for s in stems if len(s) >= 2]
        return {
            "tokens": tokens,
            "without_stopwords": without_stop,
            "terms": terms,
        }


class SearchEngine:
    """Mesin pencari TF-IDF VSM dan Okapi BM25 berbasis inverted index."""

    def __init__(self, index: dict[str, Any], preprocessor: Preprocessor, texts: dict[str, str]) -> None:
        self.ix = index
        self.pre = preprocessor
        self.texts = texts

    def score_tfidf(self, query_terms: list[str]) -> dict[int, float]:
        ix, n_docs = self.ix, self.ix["N"]
        query_tf = Counter(t for t in query_terms if t in ix["postings"])
        query_weight = {
            t: (1 + math.log10(c)) * math.log10(n_docs / ix["df"][t])
            for t, c in query_tf.items()
        }
        query_norm = math.sqrt(sum(w * w for w in query_weight.values()))
        if query_norm == 0:
            return {}

        dot: dict[int, float] = {}
        for term, weight in query_weight.items():
            idf = math.log10(n_docs / ix["df"][term])
            for doc_index, count in ix["postings"][term].items():
                dot[doc_index] = dot.get(doc_index, 0.0) + weight * (1 + math.log10(count)) * idf

        return {
            i: s / (ix["norms"][i] * query_norm)
            for i, s in dot.items()
            if ix["norms"][i] > 0
        }

    def score_bm25(self, query_terms: list[str], k1: float = 1.5, b: float = 0.75) -> dict[int, float]:
        ix, n_docs, avgdl = self.ix, self.ix["N"], self.ix["avgdl"]
        scores: dict[int, float] = {}
        for term in set(query_terms):
            if term not in ix["postings"]:
                continue
            df = ix["df"][term]
            idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1)
            for doc_index, tf in ix["postings"][term].items():
                length_norm = 1 - b + b * ix["doc_len"][doc_index] / avgdl
                scores[doc_index] = scores.get(doc_index, 0.0) + (
                    idf * tf * (k1 + 1) / (tf + k1 * length_norm)
                )
        return scores

    def snippet(self, doc_id: str, query: str, width: int = 260) -> str:
        text = self.texts.get(doc_id, "")
        lowered = text.lower()
        position = -1
        for word in self.pre.tokenize(query):
            if word in self.pre.stopwords:
                continue
            found = lowered.find(word[: max(4, len(word) - 2)])
            if found != -1 and (position == -1 or found < position):
                position = found
        start = max(0, max(position, 0) - 65)
        end = min(len(text), start + width)
        piece = text[start:end].strip()
        return ("... " if start > 0 else "") + piece + (" ..." if end < len(text) else "")

    def search(
        self,
        query: str,
        query_terms: list[str],
        method: str = "bm25",
        top_k: int = 5,
        kind: str = "all",
        k1: float = 1.5,
        b: float = 0.75,
    ) -> dict[str, Any]:
        began = time.perf_counter()
        raw_scores = (
            self.score_bm25(query_terms, k1=k1, b=b)
            if method == "bm25"
            else self.score_tfidf(query_terms)
        )

        # Filter berdasarkan jenis dokumen bila dipilih
        if kind in ("artikel", "curhat"):
            filtered = [
                (i, s) for i, s in raw_scores.items() if self.ix["docs"][i]["kind"] == kind
            ]
        else:
            filtered = list(raw_scores.items())

        total_matched = len(filtered)
        ranked = sorted(filtered, key=lambda item: (-item[1], item[0]))[:top_k]

        results = []
        for rank, (doc_index, score) in enumerate(ranked, 1):
            meta = self.ix["docs"][doc_index]
            results.append(
                {
                    "rank": rank,
                    "doc_id": meta["doc_id"],
                    "score": round(score, 4),
                    "title": meta["title"],
                    "url": meta["url"],
                    "date": str(meta["date"])[:10],
                    "kind": meta["kind"],
                    "doc_len": self.ix["doc_len"][doc_index],
                    "snippet": self.snippet(meta["doc_id"], query),
                }
            )

        elapsed_ms = (time.perf_counter() - began) * 1000
        return {
            "method": method,
            "ms": round(elapsed_ms, 2),
            "total_matched": total_matched,
            "results": results,
        }


# --- Muat data & indeks sekali saat startup ---
with open(INDEX_PATH, "rb") as _f:
    INDEX: dict[str, Any] = pickle.load(_f)

CORPUS_DF = pd.read_json(CORPUS_PATH, lines=True, convert_dates=False, dtype=False)
TEXTS: dict[str, str] = dict(zip(CORPUS_DF["doc_id"], CORPUS_DF["text"]))
PREPROCESSOR = Preprocessor(cache_path=STEM_CACHE_PATH)
ENGINE = SearchEngine(INDEX, PREPROCESSOR, TEXTS)


def _load_evaluation_payload() -> dict[str, Any]:
    """Susun ringkasan statistik korpus dan hasil evaluasi dari folder results/."""
    kind_counts = CORPUS_DF["kind"].value_counts().to_dict()
    corpus_stats = {
        "n_docs": int(INDEX["N"]),
        "n_unique_terms": int(len(INDEX["df"])),
        "total_words": int(CORPUS_DF["n_words"].sum()),
        "avg_doc_len": round(float(INDEX["avgdl"]), 1),
        "avg_words": round(float(CORPUS_DF["n_words"].mean()), 1),
        "artikel_count": int(kind_counts.get("artikel", 0)),
        "curhat_count": int(kind_counts.get("curhat", 0)),
        "stopwords_count": int(len(PREPROCESSOR.stopwords)),
    }

    summary_path = RESULTS_DIR / "metrik_rata_rata.csv"
    per_query_path = RESULTS_DIR / "metrik_per_kueri.csv"
    query_map = dict(BENCHMARK_QUERIES)

    summary_rows: list[dict[str, Any]] = []
    per_query_rows: list[dict[str, Any]] = []
    win_loss = {"bm25_wins": 0, "tfidf_wins": 0, "ties": 0, "mean_diff_ap": 0.0, "p_value": None}

    if summary_path.exists():
        sdf = pd.read_csv(summary_path)
        for row in sdf.to_dict(orient="records"):
            summary_rows.append(row)

    if per_query_path.exists():
        edf = pd.read_csv(per_query_path)
        piv_ap = edf.pivot(index="query_id", columns="method", values="ap")
        piv_p10 = edf.pivot(index="query_id", columns="method", values="p10")
        piv_ndcg = edf.pivot(index="query_id", columns="method", values="ndcg10")

        diff = piv_ap["bm25"] - piv_ap["tfidf"]
        win_loss["bm25_wins"] = int((diff > 1e-9).sum())
        win_loss["tfidf_wins"] = int((diff < -1e-9).sum())
        win_loss["ties"] = int((diff.abs() <= 1e-9).sum())
        win_loss["mean_diff_ap"] = round(float(diff.mean()), 4)

        try:
            from scipy.stats import wilcoxon

            if (diff.abs() > 1e-9).sum() >= 1:
                win_loss["p_value"] = round(
                    float(wilcoxon(piv_ap["bm25"], piv_ap["tfidf"]).pvalue), 4
                )
        except ImportError:
            pass

        for qid in piv_ap.index:
            ap_tfidf = round(float(piv_ap.loc[qid, "tfidf"]), 4)
            ap_bm25 = round(float(piv_ap.loc[qid, "bm25"]), 4)
            per_query_rows.append(
                {
                    "query_id": qid,
                    "query": query_map.get(qid, ""),
                    "tfidf_p10": round(float(piv_p10.loc[qid, "tfidf"]), 3),
                    "bm25_p10": round(float(piv_p10.loc[qid, "bm25"]), 3),
                    "tfidf_ap": ap_tfidf,
                    "bm25_ap": ap_bm25,
                    "tfidf_ndcg10": round(float(piv_ndcg.loc[qid, "tfidf"]), 3),
                    "bm25_ndcg10": round(float(piv_ndcg.loc[qid, "bm25"]), 3),
                    "winner": (
                        "bm25"
                        if ap_bm25 > ap_tfidf + 1e-9
                        else ("tfidf" if ap_tfidf > ap_bm25 + 1e-9 else "tie")
                    ),
                }
            )

    return {
        "corpus": corpus_stats,
        "summary": summary_rows,
        "per_query": per_query_rows,
        "win_loss": win_loss,
        "benchmark_queries": [{"id": qid, "text": q} for qid, q in BENCHMARK_QUERIES],
        "charts": [
            {"id": "perbandingan_metrik", "title": "Perbandingan Metrik TF-IDF vs BM25", "url": "/results/perbandingan_metrik.png"},
            {"id": "statistik_korpus", "title": "Sebaran Panjang Dokumen & Tahun Terbit", "url": "/results/statistik_korpus.png"},
            {"id": "zipf", "title": "Hukum Zipf pada Korpus Pijar Psikologi", "url": "/results/zipf.png"},
        ],
    }


EVALUATION_DATA = _load_evaluation_payload()

app = FastAPI(title="PijarCari — Mesin Pencari Kesehatan Mental")
app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")
app.mount("/results", StaticFiles(directory=str(RESULTS_DIR)), name="results")


@app.get("/")
def serve_home() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/search")
def api_search(
    q: str = Query("", max_length=300),
    top_k: int = Query(5, ge=3, le=15),
    kind: str = Query("all", pattern="^(all|artikel|curhat)$"),
    k1: float = Query(1.5, ge=0.1, le=3.5),
    b: float = Query(0.75, ge=0.0, le=1.0),
) -> dict[str, Any]:
    cleaned_query = q.strip()
    trace = PREPROCESSOR.process_with_trace(cleaned_query)
    terms = trace["terms"]

    tfidf_out = ENGINE.search(cleaned_query, terms, method="tfidf", top_k=top_k, kind=kind)
    bm25_out = ENGINE.search(cleaned_query, terms, method="bm25", top_k=top_k, kind=kind, k1=k1, b=b)

    tfidf_ids = {r["doc_id"] for r in tfidf_out["results"]}
    bm25_ids = {r["doc_id"] for r in bm25_out["results"]}
    overlap_ids = sorted(tfidf_ids & bm25_ids)

    crisis_detected = any(word in cleaned_query.lower() for word in CRISIS_WORDS)

    return {
        "query": cleaned_query,
        "top_k": top_k,
        "kind": kind,
        "bm25_params": {"k1": k1, "b": b},
        "preprocessing": trace,
        "highlight_words": [w for w in set(trace["tokens"]) if w not in PREPROCESSOR.stopwords and len(w) >= 3],
        "overlap_count": len(overlap_ids),
        "overlap_ids": overlap_ids,
        "crisis_detected": crisis_detected,
        "tfidf": tfidf_out,
        "bm25": bm25_out,
    }


@app.get("/api/evaluation")
def api_evaluation() -> dict[str, Any]:
    return EVALUATION_DATA


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
