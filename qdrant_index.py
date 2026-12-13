"""Step 2.5 (part 1): create the Qdrant collection for book chunks.

Usage:
    python qdrant_index.py

Uploading embeddings (2.4–2.5) is added later, after OpenAI credits are available.
Qdrant runs in Docker:
    docker run -d --name uirendin-qdrant -p 6333:6333 -p 6334:6334
        -v uirendin_qdrant_storage:/qdrant/storage --restart unless-stopped qdrant/qdrant
"""
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

QDRANT_URL = "http://localhost:6333"
COLLECTION = "book_chunks"
VECTOR_SIZE = 3072  # text-embedding-3-large


def create_collection(client):
    if client.collection_exists(COLLECTION):
        print(f"collection '{COLLECTION}' already exists")
        return
    client.create_collection(
        collection_name=COLLECTION,
        vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
    )
    print(f"collection '{COLLECTION}' created")


def main():
    client = QdrantClient(url=QDRANT_URL)
    create_collection(client)
    info = client.get_collection(COLLECTION)
    print(f"vector size: {info.config.params.vectors.size}, points: {info.points_count}")


if __name__ == "__main__":
    main()
