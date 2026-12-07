"""Parse -> chunk -> embed -> upsert into Qdrant, and write data/chunks.jsonl (used for BM25).

Usage: python -m documind.ingestion.index
"""

from __future__ import annotations

import json

from documind.config import get_settings
from documind.ingestion.chunking import chunk_document
from documind.ingestion.parse import html_to_text


def main() -> None:
    from qdrant_client import QdrantClient, models
    from sentence_transformers import SentenceTransformer
    from tqdm import tqdm

    s = get_settings()
    all_chunks = []
    for html_path in sorted(s.raw_dir.glob("*.html")):
        meta = json.loads(html_path.with_suffix(".json").read_text())
        text = html_to_text(html_path.read_text(encoding="utf-8", errors="ignore"))
        chunks = chunk_document(html_path.stem, text, meta, s.chunk_words, s.chunk_overlap)
        print(f"{html_path.stem}: {len(chunks)} chunks")
        all_chunks.extend(chunks)

    s.chunks_path.parent.mkdir(parents=True, exist_ok=True)
    with s.chunks_path.open("w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(json.dumps(c.to_dict()) + "\n")

    model = SentenceTransformer(s.embed_model)
    dim = model.get_sentence_embedding_dimension()
    client = QdrantClient(url=s.qdrant_url) if s.qdrant_url else QdrantClient(path=str(s.data_dir / "qdrant"))
    client.recreate_collection(
        s.collection, vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE)
    )
    batch = 64
    for i in tqdm(range(0, len(all_chunks), batch), desc="embedding"):
        part = all_chunks[i : i + batch]
        vecs = model.encode([c.text for c in part], normalize_embeddings=True)
        client.upsert(
            s.collection,
            points=[
                models.PointStruct(id=c.id, vector=v.tolist(), payload=c.metadata)
                for c, v in zip(part, vecs, strict=True)
            ],
        )
    print(f"Indexed {len(all_chunks)} chunks into '{s.collection}'.")


if __name__ == "__main__":
    main()
