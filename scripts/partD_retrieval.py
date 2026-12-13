"""Part D, task 3: retrieval strategies and their measurement on the 16 golden questions.

Run from the repository root, after scripts/partD_build_index.py (the dense retriever reads its store):
    PYTHONPATH=. python scripts/partD_retrieval.py

Reads data/golden_set.json and writes the generated tables of section 3 of
reports/partD_support_assistant.md.

It runs the four retrievers of app/retrievers.py, (a) dense, (b) BM25, (c) hybrid by reciprocal rank
fusion and (d) the hybrid top 10 re-ranked by a cross-encoder, and records the rank of each question's
expected policy in their top 10. From that rank table it computes Hit Rate at 3 and Mean Reciprocal
Rank per retriever, and it prints the evidence for the failure analyses. It also measures how much the
hybrid's tie rule matters, and runs an extra check outside the golden set: a question that quotes each
of the 18 policy identifiers. Takes about 15 seconds; the first run also downloads the cross-encoder
(about 90 MB).
"""
import json
import math

import pandas as pd
from rank_bm25 import BM25Okapi

from app import retrievers
from src import reporting

REPORT = "reports/partD_support_assistant.md"
GOLDEN_PATH = "data/golden_set.json"
TOKENIZER_DEMO = 13  # golden question 13 quotes a policy id: "What does ZPOL-GC-04 say?"
FUSION_DEMO = 13  # the worked example of fusion and re-ranking
HIT_AT = 3
RETRIEVERS = ["(a) Dense", "(b) BM25", "(c) Hybrid", "(d) Re-ranked"]
FAILURE_CASES = [1, 5, 8, 13]  # questions analysed in the report (section 3.5)
ID_QUESTION = "What does {doc_id} say?"  # golden question 13's wording, asked for every policy (section 3.6)
IDF_EXAMPLES = ["zpol", "the", "is", "of", "order", "gc"]  # from everywhere to one policy


def load_golden(path: str = GOLDEN_PATH) -> pd.DataFrame:
    with open(path, encoding="utf-8") as f:
        golden = pd.DataFrame(json.load(f))
    golden.insert(0, "#", range(1, len(golden) + 1))
    return golden


def show_rank(rank: int | None) -> str:
    return "miss" if rank is None else str(rank)


def bm25_settings() -> pd.DataFrame:
    """rank-bm25's settings, and the terms whose IDF it floors (they occur in more than half the policies,
    so the plain IDF would be negative; BM25Okapi replaces it with epsilon times the average IDF)."""
    bm = retrievers.bm25_index()
    floor = bm.epsilon * bm.average_idf
    floored = sorted(term for term, idf in bm.idf.items() if idf == floor)
    return pd.DataFrame([
        ("Implementation", "rank-bm25, `BM25Okapi`"),
        ("Tokeniser", "`re.findall(r\"[a-z0-9]+\", text.lower())`"),
        ("k1 (term-frequency saturation)", f"{bm.k1}"),
        ("b (length normalisation)", f"{bm.b}"),
        ("Average document length (tokens)", f"{bm.avgdl:.2f}"),
        ("Distinct terms in the corpus", f"{len(bm.idf)}"),
        ("IDF floor = epsilon x average IDF", f"{bm.epsilon} x {bm.average_idf:.3f} = {floor:.3f}"),
        ("Terms given the floor", ", ".join(floored)),
    ], columns=["Setting", "Value"])


def idf_table() -> pd.DataFrame:
    """How many policies contain each example term, its plain IDF and the IDF BM25Okapi uses."""
    bm = retrievers.bm25_index()
    token_sets = [set(retrievers.tokenize(text)) for text in retrievers.corpus()["indexed"]]
    n_docs = len(token_sets)
    rows = []
    for term in IDF_EXAMPLES:
        n = sum(term in tokens for tokens in token_sets)
        rows.append({"Term": term, "Policies containing it": f"{n} of {n_docs}",
                     "Plain IDF ln((N - n + 0.5) / (n + 0.5))": f"{math.log(n_docs - n + 0.5) - math.log(n + 0.5):.3f}",
                     "IDF used": f"{bm.idf[term]:.3f}"})
    return pd.DataFrame(rows)


def tokenizer_demo(golden: pd.DataFrame) -> pd.DataFrame:
    """Whitespace split against the letter-and-digit tokeniser, on the question that quotes a policy id."""
    row = golden.loc[golden["#"] == TOKENIZER_DEMO].iloc[0]
    question, expected = row["question"], row["expected_doc_id"]
    docs = retrievers.corpus()
    document = docs.loc[docs["doc_id"] == expected, "indexed"].iloc[0]

    def whitespace(text: str) -> list[str]:
        return text.lower().split()

    rows = []
    for name, tokenize in [("Whitespace split", whitespace), ("Letters and digits (used)", retrievers.tokenize)]:
        bm = BM25Okapi([tokenize(text) for text in docs["indexed"]])
        scores = pd.Series(bm.get_scores(tokenize(question)), index=docs["doc_id"])
        positive = scores[scores > 0].sort_values(ascending=False, kind="stable")
        rank = list(positive.index[: retrievers.TOP_K]).index(expected) + 1 if expected in positive.index[: retrievers.TOP_K] else None
        rows.append({"Tokeniser": name, "Question tokens": " ".join(f"`{t}`" for t in tokenize(question)),
                     f"First tokens of {expected}": " ".join(f"`{t}`" for t in tokenize(document)[:4]),
                     f"BM25 score of {expected}": f"{scores[expected]:.3f}", f"Rank of {expected}": show_rank(rank)})
    return pd.DataFrame(rows)


def fusion_settings() -> pd.DataFrame:
    return pd.DataFrame([
        ("(c) Hybrid: inputs", f"the dense top {retrievers.TOP_K} and the BM25 top {retrievers.TOP_K}"),
        ("(c) Hybrid: score", f"1/(k + rank from dense) + 1/(k + rank from BM25), k = {retrievers.RRF_K}; "
                              "nothing from a list the policy is not in"),
        ("(c) Hybrid: ties", "dense's order first, then the policies only BM25 found"),
        ("(d) Re-ranking: model", f"`{retrievers.RERANK_MODEL_ID}` (revision {retrievers.RERANK_REVISION[:7]})"),
        ("(d) Re-ranking: input", "the hybrid top 10; each pair (question, `<doc_id>: <text>`) scored together"),
        ("(d) Re-ranking: ties", "hybrid order"),
    ], columns=["Setting", "Value"])


def show_ranks(values) -> list[str]:
    """Ranks for display: a policy absent from a list shows as '-'."""
    return ["-" if pd.isna(v) else str(int(v)) for v in values]


def fusion_demo(golden: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The hybrid top 10 and its re-ranked order for one question, with the inputs of each score."""
    question = golden.loc[golden["#"] == FUSION_DEMO, "question"].iloc[0]
    fused = retrievers.hybrid(question)
    fused_table = pd.DataFrame({"Hybrid rank": range(1, len(fused) + 1), "doc_id": fused["doc_id"],
                                "Rank from dense": show_ranks(fused["dense_rank"]),
                                "Rank from BM25": show_ranks(fused["bm25_rank"]),
                                "RRF score": [f"{s:.5f}" for s in fused["score"]]})
    reranked = retrievers.rerank(question)
    reranked_table = pd.DataFrame({"Re-ranked rank": range(1, len(reranked) + 1), "doc_id": reranked["doc_id"],
                                   "Hybrid rank": reranked["hybrid_rank"].astype(str),
                                   "Cross-encoder score": [f"{s:.3f}" for s in reranked["score"]]})
    return fused_table, reranked_table


def rank_table(golden: pd.DataFrame) -> pd.DataFrame:
    """For every golden question, the rank of its expected policy in each retriever's top 10."""
    rows = []
    for _, q in golden.iterrows():
        question, expected = q["question"], q["expected_doc_id"]
        rows.append({"#": str(q["#"]), "Question": question, "Expected": expected,
                     "(a) Dense": show_rank(retrievers.rank_of(expected, retrievers.dense(question))),
                     "(b) BM25": show_rank(retrievers.rank_of(expected, retrievers.bm25(question))),
                     "(c) Hybrid": show_rank(retrievers.rank_of(expected, retrievers.hybrid(question))),
                     "(d) Re-ranked": show_rank(retrievers.rank_of(expected, retrievers.rerank(question))),
                     "BM25 policies with a positive score": len(retrievers.bm25(question, k=len(retrievers.corpus())))})
    return pd.DataFrame(rows)


def tie_table(golden: pd.DataFrame) -> pd.DataFrame:
    """Questions where the hybrid's tie rule changes something: the expected policy's rank, or which
    policy is 10th (and so which ten the cross-encoder sees)."""
    rows = []
    for _, q in golden.iterrows():
        question, expected = q["question"], q["expected_doc_id"]
        ranks = {}
        for first in ("dense", "bm25"):
            ranks[f"(c) Hybrid, {first} first"] = show_rank(
                retrievers.rank_of(expected, retrievers.hybrid(question, first=first)))
            ranks[f"(d) Re-ranked, {first} first"] = show_rank(
                retrievers.rank_of(expected, retrievers.rerank(question, first=first)))
        everything = retrievers.hybrid(question, k=2 * retrievers.TOP_K)
        cut = retrievers.TOP_K
        tie_at_cut = len(everything) > cut and round(everything["score"].iloc[cut - 1], 12) == round(
            everything["score"].iloc[cut], 12)
        changed = ranks["(c) Hybrid, dense first"] != ranks["(c) Hybrid, bm25 first"] or \
            ranks["(d) Re-ranked, dense first"] != ranks["(d) Re-ranked, bm25 first"]
        if changed or tie_at_cut:
            rows.append({"#": str(q["#"]), "Expected": expected, **ranks,
                         "Tie at 10th place": "yes" if tie_at_cut else "no"})
    return pd.DataFrame(rows)


def reciprocal_rank(shown: str) -> float:
    """1/rank, or 0 for a miss, from the rank as the rank table shows it."""
    return 0.0 if shown == "miss" else 1 / int(shown)


def metrics_table(ranks: pd.DataFrame, golden: pd.DataFrame) -> pd.DataFrame:
    """Hit Rate at 3 and Mean Reciprocal Rank per retriever, computed from the rank table itself.

    The last row is a sensitivity check, not a fifth retriever: the hybrid with ties broken the other way.
    """
    columns = {name: ranks[name] for name in RETRIEVERS}
    columns["(c) Hybrid, ties BM25 first (check)"] = [
        show_rank(retrievers.rank_of(q["expected_doc_id"], retrievers.hybrid(q["question"], first="bm25")))
        for _, q in golden.iterrows()]
    rows = []
    for name, shown in columns.items():
        shown = pd.Series(list(shown))
        hits = shown.map(lambda s: s != "miss" and int(s) <= HIT_AT)
        rows.append({"Retriever": name, f"Questions with the policy in the top {HIT_AT}": f"{int(hits.sum())} of {len(shown)}",
                     f"Hit Rate at {HIT_AT}": hits.mean(), "Mean Reciprocal Rank": shown.map(reciprocal_rank).mean(),
                     "Misses (not in the top 10)": int((shown == "miss").sum())})
    return pd.DataFrame(rows)


def top_ids(hits: pd.DataFrame, expected: str, n: int = HIT_AT) -> str:
    """The top n policy ids, the expected one in bold."""
    return ", ".join(f"**{d}**" if d == expected else d for d in hits["doc_id"].head(n))


def failure_evidence(golden: pd.DataFrame, ranks: pd.DataFrame) -> pd.DataFrame:
    """For the analysed questions: the words the question shares with its expected policy (what BM25 can
    match) and every retriever's top 3."""
    docs = retrievers.corpus().set_index("doc_id")
    rows = []
    for number in FAILURE_CASES:
        q = golden.loc[golden["#"] == number].iloc[0]
        question, expected = q["question"], q["expected_doc_id"]
        shared = sorted(set(retrievers.tokenize(question)) & set(retrievers.tokenize(docs.loc[expected, "indexed"])))
        row = ranks.loc[ranks["#"] == str(number)].iloc[0]
        rows.append({"#": str(number), "Expected": expected,
                     "Question words in the expected policy": ", ".join(shared) or "none",
                     "Ranks (a, b, c, d)": ", ".join(row[name] for name in RETRIEVERS),
                     "(a) Dense top 3": top_ids(retrievers.dense(question), expected),
                     "(b) BM25 top 3": top_ids(retrievers.bm25(question), expected) or "none",
                     "(c) Hybrid top 3": top_ids(retrievers.hybrid(question), expected),
                     "(d) Re-ranked top 3": top_ids(retrievers.rerank(question), expected)})
    return pd.DataFrame(rows)


def id_check() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every retriever on "What does <doc_id> say?" for all 18 policies: the rank of the quoted policy,
    and a summary per retriever. Not part of the golden set; one of the 18 (ZPOL-GC-04) is question 13."""
    functions = {"(a) Dense": retrievers.dense, "(b) BM25": retrievers.bm25,
                 "(c) Hybrid": retrievers.hybrid, "(d) Re-ranked": retrievers.rerank}
    per_id = pd.DataFrame([
        {"Question": ID_QUESTION.format(doc_id=doc_id),
         **{name: show_rank(retrievers.rank_of(doc_id, fn(ID_QUESTION.format(doc_id=doc_id))))
            for name, fn in functions.items()}}
        for doc_id in retrievers.corpus()["doc_id"]])
    n = len(per_id)
    summary = []
    for name in functions:
        shown = per_id[name]
        summary.append({"Retriever": name, "At rank 1": f"{int((shown == '1').sum())} of {n}",
                        f"In the top {HIT_AT}": f"{int(shown.map(lambda s: s != 'miss' and int(s) <= HIT_AT).sum())} of {n}",
                        "Not in the top 10": f"{int((shown == 'miss').sum())} of {n}",
                        "Mean Reciprocal Rank": shown.map(reciprocal_rank).mean()})
    return pd.DataFrame(summary), per_id


def main() -> None:
    golden = load_golden()
    settings = bm25_settings()
    idf = idf_table()
    tokens = tokenizer_demo(golden)
    ranks = rank_table(golden)
    fusion = fusion_settings()
    fused_demo, reranked_demo = fusion_demo(golden)
    ties = tie_table(golden)
    metrics = metrics_table(ranks, golden)
    evidence = failure_evidence(golden, ranks)
    id_summary, id_ranks = id_check()

    reporting.write_section(REPORT, "retrieval_bm25_settings", reporting.to_markdown(settings))
    reporting.write_section(REPORT, "retrieval_idf", reporting.to_markdown(idf))
    reporting.write_section(REPORT, "retrieval_tokenizer", reporting.to_markdown(tokens))
    reporting.write_section(REPORT, "retrieval_ranks", reporting.to_markdown(ranks))
    reporting.write_section(REPORT, "retrieval_fusion_settings", reporting.to_markdown(fusion))
    reporting.write_section(REPORT, "retrieval_fusion_demo", reporting.to_markdown(fused_demo))
    reporting.write_section(REPORT, "retrieval_rerank_demo", reporting.to_markdown(reranked_demo))
    reporting.write_section(REPORT, "retrieval_ties", reporting.to_markdown(ties))
    reporting.write_section(REPORT, "retrieval_metrics", reporting.to_markdown(metrics, decimals=4))
    reporting.write_section(REPORT, "retrieval_failures", reporting.to_markdown(evidence))
    reporting.write_section(REPORT, "retrieval_id_summary", reporting.to_markdown(id_summary, decimals=4))
    reporting.write_section(REPORT, "retrieval_id_ranks", reporting.to_markdown(id_ranks))

    print(settings.to_string(index=False))
    print()
    print(idf.to_string(index=False))
    print()
    print(tokens.to_string(index=False))
    print()
    print(fusion.to_string(index=False))
    print()
    print(f"question {FUSION_DEMO}: hybrid top 10")
    print(fused_demo.to_string(index=False))
    print()
    print(f"question {FUSION_DEMO}: re-ranked")
    print(reranked_demo.to_string(index=False))
    print()
    print(ranks.drop(columns="Question").to_string(index=False))
    print()
    print(ties.to_string(index=False))
    print()
    print(metrics.to_string(index=False))
    print()
    print(evidence.to_string(index=False))
    print()
    print(id_summary.to_string(index=False))
    print()
    print(id_ranks.to_string(index=False))
    print()
    summary = metrics.set_index("Retriever").loc[RETRIEVERS]
    print(f"FINAL: {len(golden)} golden questions; Hit Rate at {HIT_AT} / MRR: "
          + "; ".join(f"{name} {row[f'Hit Rate at {HIT_AT}']:.4f} / {row['Mean Reciprocal Rank']:.4f}"
                      for name, row in summary.iterrows())
          + "; policy-ID questions in the top 3: "
          + ", ".join(f"{row['Retriever']} {row[f'In the top {HIT_AT}']}" for _, row in id_summary.iterrows()))


if __name__ == "__main__":
    main()
