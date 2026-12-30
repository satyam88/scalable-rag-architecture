"""Chunking happens ONCE, at ingestion time, on TEXT. It never happens on vectors.

Two LangChain splitters, one after the other:
  1. MarkdownHeaderTextSplitter: a chunk never mixes two sections.
  2. RecursiveCharacterTextSplitter: long sections are cut at the best boundary that fits,
     in this order: paragraph, line, sentence, word, character.
"""
import re
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

HEADERS = [("#" * level, f"h{level}") for level in range(1, 7)]
SEPARATORS = ["\n\n", "\n", ". ", " ", ""]
# MarkdownHeaderTextSplitter drops blank lines and indentation, which breaks code, YAML and
# nested lists. This marker protects them during the split and is removed right after it.
KEEP = "\u2420"


@dataclass(frozen=True)
class Chunk:
    seq: int
    section: str
    text: str


def count_words(text: str) -> int:
    return len(text.split())


@lru_cache(maxsize=8)
def _recursive(max_tokens: int, overlap: int, count: Callable) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        separators=SEPARATORS, keep_separator="end",
        chunk_size=max_tokens, chunk_overlap=overlap, length_function=count)


def split_sections(markdown: str) -> list[tuple[str, str]]:
    """Return (closest heading, text) for every section that has text."""
    protected = re.sub(r"^(?=[ ]|$)", KEEP, markdown.expandtabs(4), flags=re.MULTILINE)
    splitter = MarkdownHeaderTextSplitter(HEADERS, strip_headers=True)
    sections = []
    for doc in splitter.split_text(protected):
        body = doc.page_content.replace(KEEP, "").strip("\n").rstrip()
        if body:
            heading = doc.metadata[max(doc.metadata)] if doc.metadata else ""
            sections.append((heading, body))
    return sections


def chunk_document(
    markdown: str, max_tokens: int = 256, overlap: int = 40, count: Callable = count_words
) -> list[Chunk]:
    """count(text) returns the number of tokens. Workers pass the embedding model's own
    tokenizer, because the model's limit is counted in its own tokens."""
    if not 0 <= overlap < max_tokens:
        raise ValueError("overlap must be >= 0 and smaller than max_tokens")
    splitter = _recursive(max_tokens, overlap, count)
    pieces = [(h, text) for h, body in split_sections(markdown)
              for text in splitter.split_text(body)]
    return [Chunk(seq, heading, text) for seq, (heading, text) in enumerate(pieces)]


def embedding_text(title: str, chunk: Chunk) -> str:
    """Prefix title and heading: a bare chunk often does not say what it is about."""
    return f"{title} | {chunk.section}\n{chunk.text}"
