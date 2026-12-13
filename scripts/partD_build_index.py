"""Part D, task 2: the retrieval corpus and index.

Run from the repository root:
    PYTHONPATH=. python scripts/partD_build_index.py

Reads data/help_center.json and writes the generated tables of section 2 of
reports/partD_support_assistant.md.

It builds the indexed strings "<doc_id>: <text>", measures their lengths and checks that the recursive
splitter leaves every policy whole. Then it embeds the 18 strings, checks the vectors, and (re)builds
the persisted cosine ChromaDB collection in chroma_store/ (not committed: this script rebuilds it with
one command). It finishes with one search restricted by metadata. Takes about 15 seconds; the first run
also downloads the embedding model (about 90 MB) into the Hugging Face cache.
"""
import numpy as np
import pandas as pd

from app import index
from src import reporting

REPORT = "reports/partD_support_assistant.md"
REFERENCE_LONGEST = {"text": 130, "indexed": 142}  # the brief's reference run, in characters
DEMO_CHUNK_SIZE = 60  # a deliberately small chunk size, to show what splitting would do
DEMO_QUERY = "When will I get my money back?"
DEMO_FILTER = {"category": "RF"}  # refund policies only
DEMO_N = 5


def document_table(docs: pd.DataFrame) -> pd.DataFrame:
    """Per policy: lengths, and the number of chunks the splitter makes at chunk size 300."""
    return pd.DataFrame({
        "doc_id": docs["doc_id"], "Category": docs["category"],
        "Text length": docs["text"].str.len(), "Indexed string length": docs["indexed"].str.len(),
        "Chunks (text)": [len(index.split(t)) for t in docs["text"]],
        "Chunks (indexed string)": [len(index.split(t)) for t in docs["indexed"]],
    })


def length_table(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, column, chunks in [("Policy text alone", "Text length", "Chunks (text)"),
                                 ("Indexed string `<doc_id>: <text>`", "Indexed string length", "Chunks (indexed string)")]:
        longest = table.loc[table[column].idxmax()]
        rows.append({"What is measured": name, "Longest (characters)": int(longest[column]),
                     "Longest document": longest["doc_id"], "Chunk size": index.CHUNK_SIZE,
                     "Documents": len(table), "Chunks": int(table[chunks].sum())})
    return pd.DataFrame(rows)


def split_demo(docs: pd.DataFrame) -> pd.DataFrame:
    """The longest indexed string split at a small chunk size: what each piece would still say."""
    longest = docs.loc[docs["indexed"].str.len().idxmax()]
    pieces = index.split(longest["indexed"], chunk_size=DEMO_CHUNK_SIZE)
    return pd.DataFrame({"Chunk": range(1, len(pieces) + 1), "Text of the chunk": pieces,
                         "Carries the doc_id": ["yes" if longest["doc_id"] in p else "no" for p in pieces]})


def store_table(vectors: np.ndarray, reopened, cosine_gap: float) -> pd.DataFrame:
    """The embeddings and the persisted collection, as read back from disk."""
    config = reopened.configuration
    return pd.DataFrame([
        ("Embedding model", f"{index.EMBED_MODEL_ID} (revision {index.EMBED_REVISION[:7]})"),
        ("Vectors", f"{vectors.shape[0]}, of {vectors.shape[1]} numbers each (asserted: {index.EMBED_DIM})"),
        ("Largest distance of a vector's length from 1", f"{index.length_error(vectors):.1e} "
                                                          f"(asserted: at most {index.UNIT_TOLERANCE:.0e})"),
        ("Chroma folder, collection", f"`{index.CHROMA_PATH}/`, `{reopened.name}`"),
        ("Distance space (read back from disk)", config["hnsw"]["space"]),
        ("Embedding function stored with the collection", str(config["embedding_function"])),
        ("Collection count (re-opened from disk)", str(reopened.count())),
        ("Largest gap between 1 - Chroma distance and the dot product of the unit vectors",
         f"{cosine_gap:.1e} (all 18 policies, demo question)"),
    ], columns=["Item", "Value"])


def main() -> None:
    docs = index.load_corpus()

    # Task 2: lengths and chunking.
    documents = document_table(docs)
    lengths = length_table(documents)
    measured = {"text": documents["Text length"].max(), "indexed": documents["Indexed string length"].max()}
    assert measured == REFERENCE_LONGEST, f"longest lengths {measured} differ from the reference run"
    assert (documents[["Chunks (text)", "Chunks (indexed string)"]] == 1).all().all(), "a policy was split"
    demo = split_demo(docs)

    reporting.write_section(REPORT, "index_lengths", reporting.to_markdown(lengths))
    reporting.write_section(REPORT, "index_documents", reporting.to_markdown(documents))
    reporting.write_section(REPORT, "index_split_demo", reporting.to_markdown(demo))

    # Task 2: normalised embeddings, checked, then the persisted cosine collection.
    vectors = index.embed(docs["indexed"])
    assert vectors.shape == (len(docs), index.EMBED_DIM), f"unexpected vector shape {vectors.shape}"
    assert index.length_error(vectors) <= index.UNIT_TOLERANCE, "a vector is not of unit length"
    index.build_collection(docs)
    collection = index.open_collection()  # read back from disk, as the retrievers will
    assert collection.count() == len(docs)
    assert collection.configuration["hnsw"]["space"] == "cosine"

    # With unit vectors, cosine similarity is the dot product; Chroma's 1 - distance must agree with it.
    everything = index.dense_search(collection, DEMO_QUERY, n=len(docs)).set_index("doc_id")
    by_hand = pd.Series(vectors @ index.embed([DEMO_QUERY])[0], index=docs["doc_id"])
    cosine_gap = float((everything["similarity"] - by_hand.reindex(everything.index)).abs().max())
    assert cosine_gap < 1e-5, f"1 - distance differs from the cosine similarity by {cosine_gap}"
    store = store_table(vectors, collection, cosine_gap)

    # Task 2: one search restricted by metadata (refund policies only), next to the same search unrestricted.
    unfiltered = index.dense_search(collection, DEMO_QUERY, n=DEMO_N)
    filtered = index.dense_search(collection, DEMO_QUERY, n=DEMO_N, where=DEMO_FILTER)
    assert (filtered["category"] == DEMO_FILTER["category"]).all()

    reporting.write_section(REPORT, "index_store", reporting.to_markdown(store))
    reporting.write_section(REPORT, "index_query", reporting.to_markdown(unfiltered))
    reporting.write_section(REPORT, "index_query_filtered", reporting.to_markdown(filtered))

    print(lengths.to_string(index=False))
    print()
    print(documents.to_string(index=False))
    print()
    print(f"the longest indexed string split at chunk size {DEMO_CHUNK_SIZE}:")
    print(demo.to_string(index=False))
    print()
    print(store.to_string(index=False))
    print()
    show = ["rank", "doc_id", "category", "distance", "similarity"]
    print(f"query: {DEMO_QUERY!r}, top {DEMO_N}, no filter")
    print(unfiltered[show].to_string(index=False))
    print()
    print(f"query: {DEMO_QUERY!r}, top {DEMO_N}, where={DEMO_FILTER}")
    print(filtered[show].to_string(index=False))
    print()
    print(f"FINAL: {len(docs)} policies; longest text {measured['text']} characters, longest indexed string "
          f"{measured['indexed']}; chunk size {index.CHUNK_SIZE} leaves every policy as one chunk; "
          f"cosine collection '{collection.name}' holds {collection.count()} entries; refund-only query returns "
          f"{', '.join(filtered['doc_id'])}")


if __name__ == "__main__":
    main()
