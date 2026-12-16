"""Steps 2.4–2.5: embed chunks with OpenAI and upload them to Qdrant.

Usage:
    python -m indexing.qdrant_index data/chunks.jsonl

Creates the collection if needed, embeds embed_text of every chunk with
text-embedding-3-large and upserts points (id = uuid5 of chunk id, so re-running
overwrites the same points instead of adding duplicates). Points of chunks that
no longer exist are deleted.

Qdrant runs in Docker:
    docker run -d --name uirendin-qdrant -p 6333:6333 -p 6334:6334
        -v uirendin_qdrant_storage:/qdrant/storage --restart unless-stopped qdrant/qdrant
"""
import json
import sys
import uuid

from dotenv import load_dotenv
from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointIdsList, PointStruct, VectorParams

QDRANT_URL = "http://localhost:6333"
COLLECTION = "book_chunks"
EMBED_MODEL = "text-embedding-3-large"
VECTOR_SIZE = 3072  # text-embedding-3-large
BATCH = 64


def create_collection(client):
    if client.collection_exists(COLLECTION):
        print(f"collection '{COLLECTION}' already exists")
        return
    client.create_collection(
        collection_name=COLLECTION,
        vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
    )
    print(f"collection '{COLLECTION}' created")


def point_id(chunk_id):
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"uirendin/{chunk_id}"))


def embed(openai_client, texts):
    resp = openai_client.embeddings.create(model=EMBED_MODEL, input=texts)
    return [d.embedding for d in resp.data]


def upload(openai_client, qdrant, chunks):
    for start in range(0, len(chunks), BATCH):
        batch = chunks[start:start + BATCH]
        vectors = embed(openai_client, [c["embed_text"] for c in batch])
        points = [
            PointStruct(id=point_id(c["id"]), vector=v, payload=c)
            for c, v in zip(batch, vectors)
        ]
        qdrant.upsert(collection_name=COLLECTION, points=points)
        print(f"uploaded {start + len(batch)}/{len(chunks)}")


def delete_stale(qdrant, chunks):
    """Remove points whose chunk is gone from chunks.jsonl."""
    keep = {point_id(c["id"]) for c in chunks}
    stale, offset = [], None
    while True:
        points, offset = qdrant.scroll(COLLECTION, limit=1000, offset=offset,
                                       with_payload=False, with_vectors=False)
        stale += [p.id for p in points if str(p.id) not in keep]
        if offset is None:
            break
    if stale:
        qdrant.delete(COLLECTION, points_selector=PointIdsList(points=stale))
    print(f"stale points removed: {len(stale)}")


def main(chunks_path):
    load_dotenv(".env")
    with open(chunks_path, encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]
    qdrant = QdrantClient(url=QDRANT_URL)
    create_collection(qdrant)
    upload(OpenAI(), qdrant, chunks)
    delete_stale(qdrant, chunks)
    info = qdrant.get_collection(COLLECTION)
    print(f"points in collection: {info.points_count} (chunks: {len(chunks)})")


if __name__ == "__main__":
    main(sys.argv[1])
