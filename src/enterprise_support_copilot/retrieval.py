"""Dense retrieval over the Chroma index, plus neighbor expansion into a context string (ported from the notebook)."""
from functools import lru_cache

from . import config


@lru_cache(maxsize=1)
def get_vector_store():
    import torch
    from langchain_chroma import Chroma
    from langchain_huggingface.embeddings import HuggingFaceEmbeddings

    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL, model_kwargs={"device": device},
                                       encode_kwargs={"normalize_embeddings": True})
    vs = Chroma(collection_name=config.COLLECTION, embedding_function=embeddings,
                persist_directory=str(config.CHROMA_DIR))
    if vs._collection.count() == 0:
        raise RuntimeError(f"Collection {config.COLLECTION!r} in {config.CHROMA_DIR} is empty. Build the index first.")
    return vs


def neighbors(vs, hit, before=1, after=1):
    """Chunks of the hit's article around the hit, in document order (the hit included)."""
    r = vs.get(where={"doc_id": hit.metadata["doc_id"]}, include=["documents", "metadatas"])
    chunks = sorted(zip(r["metadatas"], r["documents"]), key=lambda x: x[0]["start_index"])
    pos = next((i for i, (m, _) in enumerate(chunks) if m["start_index"] == hit.metadata["start_index"]), None)
    if pos is None:                                   # offset not found: fall back to the hit alone
        return [(hit.metadata, hit.page_content)]
    return chunks[max(0, pos - before): pos + after + 1]


def build_context(vs, hits, before=1, after=1, max_chars=3000):
    """Expand each hit with its neighbors, merge overlapping chunks per article, return (context, retrieved_ids).
    Articles are ordered by their best-ranked hit; retrieved_ids are the de-duplicated article ids in rank order."""
    articles, seen = {}, set()
    for hit in hits:
        for m, text in neighbors(vs, hit, before, after):
            key = (m["doc_id"], m["start_index"])
            if key in seen:
                continue
            seen.add(key)
            articles.setdefault(m["doc_id"], {"title": m["title"], "chunks": []})["chunks"].append((m["start_index"], text))

    context = ""
    for n, art in enumerate(articles.values(), start=1):
        art["chunks"].sort()
        body = "\n".join(t.split("\n", 1)[1] if "\n" in t else t for _, t in art["chunks"])   # drop repeated title
        block = f"[{n}] {art['title']}\n{body}\n\n"
        if len(context) + len(block) > max_chars:
            context += block[: max(0, max_chars - len(context))]
            break
        context += block

    retrieved_ids = list(dict.fromkeys(h.metadata["doc_id"] for h in hits))
    return context.strip(), retrieved_ids


def retrieve(query: str, vs=None):
    """Top-K chunks for `query`, expanded into a context. Returns (context, retrieved_ids)."""
    vs = vs or get_vector_store()
    hits = vs.similarity_search(query, k=config.K)
    return build_context(vs, hits, before=config.BEFORE, after=config.AFTER, max_chars=config.MAX_CONTEXT_CHARS)
