"""Public retrieval interface: retrieve(query) -> top-k relevant chunks."""
from pipeline.embedder import embed_texts
from pipeline.vector_store import VectorStore


def retrieve(query, top_k=5):
    query_vector = embed_texts([query])[0]
    store = VectorStore()
    results = store.query(query_vector, top_k=top_k)

    ids = results.get("ids", [[]])[0]
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    chunks = []
    for chunk_id, text, metadata, distance in zip(ids, documents, metadatas, distances):
        chunks.append(
            {
                "id": chunk_id,
                "text": text,
                "title": metadata.get("title"),
                "source": metadata.get("source"),
                "url": metadata.get("url"),
                "published_at": metadata.get("published_at"),
                "sentiment_label": metadata.get("sentiment_label"),
                "sentiment_score": metadata.get("sentiment_score"),
                "distance": distance,  # lower = more similar
            }
        )
    return chunks
