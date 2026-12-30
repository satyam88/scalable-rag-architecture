"""Local ONNX models. Loaded lazily and once per process."""
from functools import lru_cache

from fastembed import SparseTextEmbedding, TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from qdrant_client.models import SparseVector
from tokenizers import Tokenizer

from rag import config


@lru_cache(maxsize=1)
def _dense() -> TextEmbedding:
    return TextEmbedding(config.DENSE_MODEL, cache_dir=config.MODEL_CACHE)


@lru_cache(maxsize=1)
def _sparse() -> SparseTextEmbedding:
    return SparseTextEmbedding(config.SPARSE_MODEL, cache_dir=config.MODEL_CACHE)


@lru_cache(maxsize=1)
def _reranker() -> TextCrossEncoder:
    return TextCrossEncoder(config.RERANK_MODEL, cache_dir=config.MODEL_CACHE)


@lru_cache(maxsize=1)
def _tokenizer() -> Tokenizer:
    # A copy without the 512-token truncation, otherwise long documents lose their tail.
    tokenizer = Tokenizer.from_str(_dense().model.tokenizer.to_str())
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer


def token_spans(text: str) -> list[tuple[int, int]]:
    return _tokenizer().encode(text, add_special_tokens=False).offsets


def _to_sparse(embedding) -> SparseVector:
    return SparseVector(indices=embedding.indices.tolist(), values=embedding.values.tolist())


def embed_passages(texts: list[str]) -> tuple[list[list[float]], list[SparseVector]]:
    dense = [v.tolist() for v in _dense().embed(texts, batch_size=32)]
    sparse = [_to_sparse(v) for v in _sparse().embed(texts)]
    return dense, sparse


def embed_query(text: str) -> tuple[list[float], SparseVector]:
    dense = next(iter(_dense().query_embed(text))).tolist()
    return dense, _to_sparse(next(iter(_sparse().query_embed(text))))


def rerank(query: str, texts: list[str]) -> list[float]:
    return list(_reranker().rerank(query, texts)) if texts else []


def warm_up() -> None:
    """Also run at image build time, which bakes the model files into the image."""
    embed_passages(["warm up"])
    embed_query("warm up")
    rerank("warm up", ["warm up"])


if __name__ == "__main__":
    warm_up()
