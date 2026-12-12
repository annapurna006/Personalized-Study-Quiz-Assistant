"""Step 6: ChromaDB storage. We compute embeddings ourselves and hand them to Chroma."""
import chromadb

from config import settings
from rag import embeddings

_clients: dict = {}


def _client():
    path = str(settings.chroma_dir)
    if path not in _clients:
        settings.chroma_dir.mkdir(parents=True, exist_ok=True)
        _clients[path] = chromadb.PersistentClient(path=path)
    return _clients[path]


def collection():
    return _client().get_or_create_collection(
        name="study_" + embeddings.backend_tag(),
        metadata={"hnsw:space": "cosine"},
        embedding_function=None,
    )


def add_chunks(chunks, vectors) -> None:
    col = collection()
    col.upsert(
        ids=[c.chunk_id for c in chunks],
        documents=[c.text for c in chunks],
        embeddings=vectors,
        metadatas=[{"doc_name": c.doc_name, "page": c.page, "section": c.section,
                    "doc_type": c.doc_type, "index": c.index} for c in chunks],
    )


def delete_document(doc_name: str) -> None:
    collection().delete(where={"doc_name": doc_name})


def count() -> int:
    return collection().count()


def _flatten(res_ids, res_docs, res_meta, res_dist=None):
    rows = []
    for i, cid in enumerate(res_ids):
        row = {"chunk_id": cid, "text": res_docs[i], **res_meta[i]}
        if res_dist is not None:
            row["distance"] = res_dist[i]
        rows.append(row)
    return rows


def query(vector, n: int, where=None) -> list[dict]:
    col = collection()
    total = col.count()
    if total == 0:
        return []
    kwargs = {"query_embeddings": [vector], "n_results": min(n, total),
              "include": ["documents", "metadatas", "distances"]}
    if where:
        kwargs["where"] = where
    res = col.query(**kwargs)
    return _flatten(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0])


def list_chunks(doc_type=None, doc_name=None) -> list[dict]:
    """All stored chunks (ordered by document, page, position). Used by the Planning Agent."""
    conds = []
    if doc_type:
        conds.append({"doc_type": doc_type})
    if doc_name:
        conds.append({"doc_name": doc_name})
    where = None if not conds else (conds[0] if len(conds) == 1 else {"$and": conds})
    kwargs = {"include": ["documents", "metadatas"]}
    if where:
        kwargs["where"] = where
    res = collection().get(**kwargs)
    rows = _flatten(res["ids"], res["documents"], res["metadatas"])
    rows.sort(key=lambda r: (r["doc_name"], r["page"], r["index"]))
    return rows


def has_page(doc_name: str, page: int) -> bool:
    res = collection().get(where={"$and": [{"doc_name": doc_name}, {"page": page}]}, limit=1)
    return len(res["ids"]) > 0


def reset() -> None:
    client = _client()
    for col in client.list_collections():
        name = col if isinstance(col, str) else col.name
        client.delete_collection(name)
