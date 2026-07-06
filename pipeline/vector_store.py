"""ChromaDB wrapper: upsert chunks and query by similarity."""
import os

import chromadb

DB_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "chroma_store"
)
COLLECTION_NAME = "financial_news"


class VectorStore:
    def __init__(self):
        self._client = chromadb.PersistentClient(path=DB_DIR)
        self._collection = self._client.get_or_create_collection(COLLECTION_NAME)

    def existing_ids(self, ids):
        """Returns the subset of `ids` already present in the collection."""
        if not ids:
            return set()
        result = self._collection.get(ids=ids)
        return set(result.get("ids", []))

    def upsert(self, chunks, vectors):
        self._collection.upsert(
            ids=[c["id"] for c in chunks],
            embeddings=vectors,
            documents=[c["text"] for c in chunks],
            metadatas=[c["metadata"] for c in chunks],
        )

    def query(self, query_vector, top_k=5):
        return self._collection.query(query_embeddings=[query_vector], n_results=top_k)

    def get_all(self):
        """Return all stored items with embeddings, documents, and metadatas."""
        return self._collection.get(include=["embeddings", "documents", "metadatas"])

    def upsert_raw(self, ids, embeddings, documents, metadatas):
        """Upsert pre-built items (used for backfill/rescore operations)."""
        self._collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )

    def count(self):
        return self._collection.count()
