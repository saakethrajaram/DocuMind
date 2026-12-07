"""Structure-aware chunking: split on 10-K 'Item X' headings, then sliding word windows.

Word-based sizes are a cheap proxy for tokens (~1.3 tokens/word). Chunk ids are deterministic
(uuid5 of doc_id + position) so re-indexing is idempotent.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import asdict, dataclass, field

ITEM_RE = re.compile(r"(?im)^\s*(item\s+\d+[abc]?)\s*[.:\-–—]?\s*(.{0,80})$")
NAMESPACE = uuid.UUID("6f1c2f1e-0000-4000-8000-00000000d0c1")


@dataclass
class Chunk:
    id: str
    text: str
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def split_sections(text: str, min_words: int = 40) -> list[tuple[str, str]]:
    """Return [(section_label, body)]. Falls back to a single 'Document' section."""
    matches = list(ITEM_RE.finditer(text))
    if not matches:
        return [("Document", text)]
    sections = []
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[m.end() : end].strip()
        if len(body.split()) >= min_words:  # drops table-of-contents stubs
            label = f"{m.group(1).title()} {m.group(2).strip()}".strip()
            sections.append((label, body))
    return sections or [("Document", text)]


def window_words(text: str, size: int, overlap: int) -> list[str]:
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    words = text.split()
    if not words:
        return []
    step = size - overlap
    out = []
    for start in range(0, len(words), step):
        out.append(" ".join(words[start : start + size]))
        if start + size >= len(words):
            break
    return out


def chunk_document(doc_id: str, text: str, metadata: dict, size: int = 350, overlap: int = 60) -> list[Chunk]:
    chunks: list[Chunk] = []
    for section, body in split_sections(text):
        for piece in window_words(body, size, overlap):
            n = len(chunks)
            # Contextual enrichment: prefix each chunk with where it came from.
            header = f"[{metadata.get('company', doc_id)} | {section}]"
            chunks.append(
                Chunk(
                    id=str(uuid.uuid5(NAMESPACE, f"{doc_id}:{n}")),
                    text=f"{header}\n{piece}",
                    metadata={**metadata, "doc_id": doc_id, "section": section, "chunk_index": n},
                )
            )
    return chunks
