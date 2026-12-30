"""Chunking happens ONCE, at ingestion time, on TEXT. It never happens on vectors."""
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    seq: int
    section: str
    text: str


def split_sections(markdown: str) -> list[tuple[str, str]]:
    """Split on markdown headings so a chunk never mixes two topics."""
    sections, heading, lines = [], "", []
    for line in markdown.splitlines():
        match = re.match(r"^#{1,6}\s+(.*)", line)
        if match:
            sections.append((heading, "\n".join(lines).strip()))
            heading, lines = match.group(1).strip(), []
        else:
            lines.append(line)
    sections.append((heading, "\n".join(lines).strip()))
    return [(h, body) for h, body in sections if body]


def word_spans(text: str) -> list[tuple[int, int]]:
    return [match.span() for match in re.finditer(r"\S+", text)]


def chunk_document(
    markdown: str, max_tokens: int = 256, overlap: int = 40, spans=word_spans
) -> list[Chunk]:
    """Split by heading, tokenize, then cut long sections into overlapping token windows.

    spans(text) returns the (start, end) character span of every token. Workers pass the
    embedding model's own tokenizer, because its limit is counted in its own tokens.
    """
    if not 0 <= overlap < max_tokens:
        raise ValueError("overlap must be >= 0 and smaller than max_tokens")
    chunks = []
    for heading, body in split_sections(markdown):
        tokens = spans(body)
        start = 0
        while tokens:
            window = tokens[start : start + max_tokens]
            chunks.append(Chunk(len(chunks), heading, body[window[0][0] : window[-1][1]]))
            if start + max_tokens >= len(tokens):
                break
            start += max_tokens - overlap
    return chunks


def embedding_text(title: str, chunk: Chunk) -> str:
    """Prefix title and heading: a bare chunk often does not say what it is about."""
    return f"{title} | {chunk.section}\n{chunk.text}"
