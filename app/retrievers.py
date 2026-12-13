"""The four retrievers of Part D, task 3: (a) dense, (b) BM25, (c) hybrid by reciprocal rank fusion
and (d) the hybrid list re-ranked by a cross-encoder. Each takes a question and returns the best
policies, best first, as a table whose first columns are doc_id and score (at most TOP_K rows).

All of them search the same indexed strings "<doc_id>: <text>" (app/index.py). The dense retriever
needs the Chroma store built by scripts/partD_build_index.py.
"""
import functools
import re

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

from app import index

TOP_K = 10
RRF_K = 60  # the constant k of reciprocal rank fusion
_TOKEN = re.compile(r"[a-z0-9]+")

# The cross-encoder that re-ranks the hybrid top 10, pinned to one hub revision.
RERANK_MODEL_ID = "cross-encoder/ms-marco-MiniLM-L6-v2"
RERANK_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"


def tokenize(text: str) -> list[str]:
    """Lower-case the text and keep runs of letters and digits; everything else separates tokens.
    'ZPOL-GC-04:' becomes ['zpol', 'gc', '04'] (a whitespace split would keep 'zpol-gc-04:' as one
    token that no question contains)."""
    return _TOKEN.findall(text.lower())


@functools.lru_cache(maxsize=1)
def corpus() -> pd.DataFrame:
    return index.load_corpus()


@functools.lru_cache(maxsize=1)
def bm25_index() -> BM25Okapi:
    """BM25 over the tokenised indexed strings (rank-bm25's BM25Okapi, k1 = 1.5, b = 0.75)."""
    return BM25Okapi([tokenize(text) for text in corpus()["indexed"]])


@functools.lru_cache(maxsize=1)
def collection():
    return index.open_collection()


def dense(question: str, k: int = TOP_K) -> pd.DataFrame:
    """(a) Dense retrieval: the k policies with the highest cosine similarity to the question."""
    hits = index.dense_search(collection(), question, n=k)
    return pd.DataFrame({"doc_id": hits["doc_id"], "score": hits["similarity"]})


def bm25(question: str, k: int = TOP_K) -> pd.DataFrame:
    """(b) BM25 keyword retrieval: the (at most) k policies with the highest BM25 score, keeping only
    policies with a positive score. Ties keep the order of the corpus file."""
    scores = bm25_index().get_scores(tokenize(question))
    order = [i for i in np.argsort(-scores, kind="stable") if scores[i] > 0][:k]
    return pd.DataFrame({"doc_id": corpus()["doc_id"].to_numpy()[order], "score": scores[order]})


def hybrid(question: str, k: int = TOP_K, rrf_k: int = RRF_K, first: str = "dense") -> pd.DataFrame:
    """(c) Hybrid retrieval: reciprocal rank fusion of the dense and BM25 top 10.

    score = 1 / (rrf_k + rank from dense) + 1 / (rrf_k + rank from BM25); a policy missing from one
    list gets nothing from that list. Only ranks are used, never the raw scores, so the two very
    different score scales (cosine similarity, BM25) need no conversion.

    Ties (equal scores) keep the order in which the policies first appear: with first="dense" (the rule
    used everywhere) dense's top 10 come first, then the policies only BM25 found. Dense goes first
    because it always returns 10 policies, while BM25 can return none. first="bm25" reverses this and
    exists only to measure how much the results depend on the rule.
    """
    dense_ranks = {doc_id: rank for rank, doc_id in enumerate(dense(question)["doc_id"], start=1)}
    bm25_ranks = {doc_id: rank for rank, doc_id in enumerate(bm25(question)["doc_id"], start=1)}
    if first not in ("dense", "bm25"):
        raise ValueError("first must be 'dense' or 'bm25'")
    lead, other = (dense_ranks, bm25_ranks) if first == "dense" else (bm25_ranks, dense_ranks)
    candidates = list(lead) + [doc_id for doc_id in other if doc_id not in lead]
    fused = pd.DataFrame({
        "doc_id": candidates,
        "score": [sum(1 / (rrf_k + ranks[doc_id]) for ranks in (dense_ranks, bm25_ranks) if doc_id in ranks)
                  for doc_id in candidates],
        "dense_rank": [dense_ranks.get(doc_id) for doc_id in candidates],
        "bm25_rank": [bm25_ranks.get(doc_id) for doc_id in candidates],
    })
    # Rounded before sorting so that equal sums count as ties whatever the order of the additions.
    order = fused["score"].round(12).sort_values(ascending=False, kind="stable").index
    return fused.loc[order].head(k).reset_index(drop=True)


@functools.lru_cache(maxsize=1)
def cross_encoder():
    """Load the cross-encoder once (CPU); later calls reuse it."""
    from huggingface_hub.utils import logging as hub_logging
    from sentence_transformers import CrossEncoder
    from transformers.utils import logging as hf_logging

    hf_logging.set_verbosity_error()  # keep errors, drop the progress bars and notices
    hf_logging.disable_progress_bar()
    hub_logging.set_verbosity_error()
    return CrossEncoder(RERANK_MODEL_ID, revision=RERANK_REVISION, device="cpu")


def rerank(question: str, k: int = TOP_K, first: str = "dense") -> pd.DataFrame:
    """(d) The hybrid top 10, re-ordered by the cross-encoder.

    A cross-encoder reads the question and one policy together and returns a relevance score (higher is
    more relevant). It only re-orders the hybrid list: a policy the hybrid missed cannot come back.
    Ties keep the hybrid order.
    """
    candidates = hybrid(question, k=k, first=first)
    texts = corpus().set_index("doc_id").loc[candidates["doc_id"], "indexed"]
    scores = cross_encoder().predict([(question, text) for text in texts])
    reranked = candidates.rename(columns={"score": "hybrid_score"}).assign(
        hybrid_rank=range(1, len(candidates) + 1), score=scores.astype(float))
    order = reranked["score"].sort_values(ascending=False, kind="stable").index
    return reranked.loc[order].reset_index(drop=True)


def rank_of(doc_id: str, hits: pd.DataFrame) -> int | None:
    """The 1-based rank of doc_id among the hits, or None if it is not there (a miss)."""
    positions = np.flatnonzero(hits["doc_id"].to_numpy() == doc_id)
    return int(positions[0]) + 1 if len(positions) else None
