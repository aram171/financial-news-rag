"""Embed text chunks via the OpenAI embeddings API."""
import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

MODEL = "text-embedding-3-small"
BATCH_SIZE = 100

_client = None


def _get_client():
    global _client
    if _client is None:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY not set — check your .env file")
        _client = OpenAI(api_key=api_key)
    return _client


def embed_texts(texts):
    """Returns a list of embedding vectors, one per input text, preserving order."""
    if not texts:
        return []
    client = _get_client()
    vectors = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        response = client.embeddings.create(model=MODEL, input=batch)
        vectors.extend(item.embedding for item in response.data)
    return vectors
