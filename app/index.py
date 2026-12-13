"""The retrieval corpus and the vector index of Part D (task 2): the 18 help-centre policies.

Every retriever, and the similarity guardrail of task 4, works on the same indexed string,
"<doc_id>: <text>", because customers quote policy identifiers (for example "What does ZPOL-GC-04
say?") and the identifier is part of what they search for.

The index is a ChromaDB collection persisted in chroma_store/ (listed in .gitignore). It is built by
scripts/partD_build_index.py and opened by the retrievers. It uses cosine distance, so a returned
distance d means a cosine similarity of 1 - d.
"""
import functools
import json
import shutil
from pathlib import Path

import chromadb
import numpy as np
import pandas as pd
from chromadb.config import Settings
from langchain_text_splitters import RecursiveCharacterTextSplitter

HELP_CENTER = "data/help_center.json"
CHUNK_SIZE = 300  # characters; the brief's splitter setting

# The sentence-embedding model, the same for documents and queries, pinned to one hub revision.
EMBED_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
EMBED_DIM = 384
UNIT_TOLERANCE = 1e-6  # how far from 1 a vector's length may be

CHROMA_PATH = "chroma_store"
COLLECTION = "help_center"


def category_of(doc_id: str) -> str:
    """The two letters after ZPOL-: 'ZPOL-GC-04' -> 'GC'."""
    prefix, category, number = doc_id.split("-")
    if prefix != "ZPOL" or len(category) != 2 or not number.isdigit():
        raise ValueError(f"unexpected policy id: {doc_id}")
    return category


def indexed_string(doc_id: str, text: str) -> str:
    """What is embedded and searched for one policy: '<doc_id>: <text>'."""
    return f"{doc_id}: {text}"


def load_corpus(path: str = HELP_CENTER) -> pd.DataFrame:
    """One row per policy: doc_id, text, the indexed string and the category."""
    with open(path, encoding="utf-8") as f:
        docs = pd.DataFrame(json.load(f))
    if not docs["doc_id"].is_unique:
        raise ValueError("duplicate doc_id in the help centre")
    docs["indexed"] = [indexed_string(d, t) for d, t in zip(docs["doc_id"], docs["text"])]
    docs["category"] = docs["doc_id"].map(category_of)
    return docs


def split(text: str, chunk_size: int = CHUNK_SIZE) -> list[str]:
    """Split a text with a recursive character splitter: it cuts at paragraph breaks first, then line
    breaks, then spaces, and only as a last resort inside a word, so that each piece fits chunk_size.
    A text no longer than chunk_size comes back whole, as one chunk. No overlap between pieces."""
    return RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=0).split_text(text)


@functools.lru_cache(maxsize=1)
def embedder():
    """Load the sentence-embedding model once (CPU); later calls reuse it."""
    from huggingface_hub.utils import logging as hub_logging
    from sentence_transformers import SentenceTransformer
    from transformers.utils import logging as hf_logging

    hf_logging.set_verbosity_error()  # keep errors, drop the progress bars and notices
    hub_logging.set_verbosity_error()
    hf_logging.disable_progress_bar()
    return SentenceTransformer(EMBED_MODEL_ID, revision=EMBED_REVISION, device="cpu")


def length_error(vectors: np.ndarray) -> float:
    """The largest distance of any vector's length from 1 (computed in float64)."""
    return float(np.abs(np.linalg.norm(vectors.astype(np.float64), axis=1) - 1).max())


def embed(texts) -> np.ndarray:
    """Normalised embeddings, one row of EMBED_DIM numbers per text. Used for documents and queries
    alike. Stops if a vector has the wrong size or is not of unit length."""
    vectors = embedder().encode(list(texts), normalize_embeddings=True, convert_to_numpy=True)
    if vectors.ndim != 2 or vectors.shape[1] != EMBED_DIM:
        raise ValueError(f"expected vectors of {EMBED_DIM} numbers, got shape {vectors.shape}")
    if length_error(vectors) > UNIT_TOLERANCE:
        raise ValueError(f"a vector is not of unit length (off by {length_error(vectors):.2e})")
    return vectors


def client(path: str = CHROMA_PATH):
    """A Chroma client that keeps its data on disk in path. Telemetry is off: nothing leaves the machine."""
    return chromadb.PersistentClient(path=path, settings=Settings(anonymized_telemetry=False))


def build_collection(docs: pd.DataFrame, path: str = CHROMA_PATH):
    """(Re)build the persisted collection: one entry per policy, with its own embedding, the indexed
    string and the metadata {"category": <two letters>}.

    An existing store is deleted first, so every build starts from nothing (deleting only the
    collection would leave its old index files behind on disk). Call it once per process, before any
    client has opened the store. Only a folder that holds Chroma's database file is ever deleted.

    The collection gets no embedding function: it is always given our own vectors, so Chroma's default
    model is never used (or downloaded).
    """
    folder = Path(path)
    if folder.exists():
        if not (folder / "chroma.sqlite3").is_file():
            raise ValueError(f"{folder} exists but is not a Chroma store; not deleting it")
        shutil.rmtree(folder)
    collection = client(path).create_collection(COLLECTION, configuration={"hnsw": {"space": "cosine"}},
                                         embedding_function=None)
    collection.add(ids=list(docs["doc_id"]), embeddings=embed(docs["indexed"]),
                   documents=list(docs["indexed"]),
                   metadatas=[{"category": category} for category in docs["category"]])
    return collection


def open_collection(path: str = CHROMA_PATH):
    """Open the collection that scripts/partD_build_index.py persisted."""
    # Checked first because a Chroma client would silently create an empty store in a missing folder.
    if not (Path(path) / "chroma.sqlite3").is_file():
        raise FileNotFoundError(f"no Chroma store in {path}/: run scripts/partD_build_index.py first")
    return client(path).get_collection(COLLECTION, embedding_function=None)


def dense_search(collection, question: str, n: int = 10, where: dict | None = None) -> pd.DataFrame:
    """The n policies closest to the question by cosine similarity, best first.

    where restricts the search by metadata, for example {"category": "RF"} for refund policies only.
    Chroma returns a cosine distance d; the similarity is 1 - d.
    """
    result = collection.query(query_embeddings=embed([question]), n_results=n, where=where,
                              include=["distances", "documents", "metadatas"])
    distances = np.array(result["distances"][0], dtype=np.float64)
    return pd.DataFrame({"rank": range(1, len(distances) + 1), "doc_id": result["ids"][0],
                         "category": [m["category"] for m in result["metadatas"][0]],
                         "distance": distances, "similarity": 1 - distances,
                         "document": result["documents"][0]})
