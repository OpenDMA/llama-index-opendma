"""LlamaIndex retrievers for OpenDMA."""

from __future__ import annotations

from llama_index.retrievers.opendma.base import (
    AlfrescoRetriever,
    DocumentumRetriever,
    FileNetP8Retriever,
    MatchMode,
    OnBaseRetriever,
    OpenDMARetriever,
)

__version__ = "0.3.0.dev1"

__all__ = [
    "AlfrescoRetriever",
    "DocumentumRetriever",
    "FileNetP8Retriever",
    "MatchMode",
    "OnBaseRetriever",
    "OpenDMARetriever",
]
