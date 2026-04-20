"""
Multi-modal RAG System Package.
Provides text and image extraction, indexing, retrieval, and response generation.
"""

from .indexer import Indexer
from .retriever import Retriever
from .generator import Generator
from .extractors import PDFExtractor, VideoExtractor
from .config import (
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    TOP_K_TEXT,
    TOP_K_IMAGE,
    GEMINI_MODEL,
    EMBEDDING_MODEL,
    WHISPER_MODEL,
)

__all__ = [
    "Indexer",
    "Retriever",
    "Generator",
    "PDFExtractor",
    "VideoExtractor",
    "CHUNK_SIZE",
    "CHUNK_OVERLAP",
    "TOP_K_TEXT",
    "TOP_K_IMAGE",
    "GEMINI_MODEL",
    "EMBEDDING_MODEL",
    "WHISPER_MODEL",
]
