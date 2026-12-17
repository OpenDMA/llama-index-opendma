"""OpenDMA retrievers for LlamaIndex."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from enum import Enum
from html import escape as escape_xml_text
from typing import Any, ClassVar

from llama_index.core import Settings
from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.callbacks import CallbackManager
from llama_index.core.ingestion import arun_transformations, run_transformations
from llama_index.core.readers.base import BaseReader
from llama_index.core.schema import (
    BaseNode,
    NodeWithScore,
    QueryBundle,
    QueryType,
    TransformComponent,
)
from llama_index.readers.opendma import AlfrescoReader, OpenDMAReader


class MatchMode(str, Enum):
    """Full-text matching semantics, subject to repository text analysis."""

    ANY = "any"
    ALL = "all"
    PHRASE = "phrase"


class ChunkFilter(str, Enum):
    """Text matching used to filter transformed chunks."""

    NONE = "none"
    ANY = "any"
    ALL = "all"
    PHRASE = "phrase"


class ChunkRanking(str, Enum):
    """Ranking applied to filtered chunks within each repository batch."""

    NONE = "none"
    BM25 = "bm25"


@dataclass
class OpenDMAQueryBundle(QueryBundle):
    """LlamaIndex query bundle with a separate chunk post-processing query."""

    chunk_query: str | None = None
    correlation_id: str | None = None


class OpenDMARetriever(BaseRetriever):
    """Retrieve LlamaIndex nodes from OpenDMA search results.

    An explicit ``query_language`` passes the input string through unchanged as
    the OpenDMA query. With ``query_language=None``, vendor-specific subclasses
    construct safe repository-specific queries from natural-language input.

    ``match_mode`` defaults to ``MatchMode.ANY`` and controls specialized
    full-text retrievers only; raw query passthrough ignores it.
    """

    def __init__(
        self,
        endpoint: str,
        username: str | None = None,
        password: str | None = None,
        repository_id: str | None = None,
        query_language: str | None = None,
        file_extractor_per_mimetype: dict[str, BaseReader] | None = None,
        transformations: list[TransformComponent] | None = None,
        similarity_top_k: int = 5,
        include_no_content: bool = False,
        include_unhandled_content: bool = False,
        raise_on_error: bool = False,
        metadata_fn: Any | None = None,
        callback_manager: CallbackManager | None = None,
        object_map: dict[Any, Any] | None = None,
        objects: list[Any] | None = None,
        verbose: bool = False,
        match_mode: MatchMode = MatchMode.ANY,
        chunk_filter: ChunkFilter = ChunkFilter.ANY,
        chunk_ranking: ChunkRanking = ChunkRanking.NONE,
        ranking_batch_size: int = 20,
        *,
        access_token: str | None = None,
        token_provider: Callable[[bool], str] | None = None,
        correlation_id: str | None = None,
    ) -> None:
        """Initialise the OpenDMA retriever.

        For OAuth, omit username and password and supply either access_token or
        a synchronous token_provider. The reader forwards these options to the
        remote client, which handles token renewal.
        """
        if similarity_top_k <= 0:
            raise ValueError("similarity_top_k must be greater than 0")
        chunk_ranking = ChunkRanking(chunk_ranking)
        if chunk_ranking != ChunkRanking.NONE and ranking_batch_size <= 0:
            raise ValueError("ranking_batch_size must be greater than 0 when ranking is enabled")

        super().__init__(
            callback_manager=callback_manager,
            object_map=object_map,
            objects=objects,
            verbose=verbose,
        )

        if repository_id is None:
            raise ValueError("repository_id must be specified")
        self.endpoint = endpoint
        self.username = username
        self.password = password
        self.access_token = access_token
        self.token_provider = token_provider
        self.correlation_id = correlation_id
        self.repository_id = repository_id
        self.query_language = query_language
        self.match_mode = MatchMode(match_mode)
        self.chunk_filter = ChunkFilter(chunk_filter)
        self.chunk_ranking = chunk_ranking
        self.ranking_batch_size = ranking_batch_size
        self.file_extractor_per_mimetype = file_extractor_per_mimetype
        self.transformations = transformations
        self.similarity_top_k = similarity_top_k
        self.include_no_content = include_no_content
        self.include_unhandled_content = include_unhandled_content
        self.raise_on_error = raise_on_error
        self.metadata_fn = metadata_fn

    def retrieve(
        self,
        str_or_query_bundle: QueryType,
        *,
        chunk_query: str | None = None,
        correlation_id: str | None = None,
    ) -> list[NodeWithScore]:
        """Retrieve nodes, optionally using separate text for chunk post-processing."""
        return super().retrieve(
            self._query_bundle_with_options(str_or_query_bundle, chunk_query, correlation_id)
        )

    async def aretrieve(
        self,
        str_or_query_bundle: QueryType,
        *,
        chunk_query: str | None = None,
        correlation_id: str | None = None,
    ) -> list[NodeWithScore]:
        """Asynchronously retrieve nodes with optional chunk post-processing text."""
        return await super().aretrieve(
            self._query_bundle_with_options(str_or_query_bundle, chunk_query, correlation_id)
        )

    def _query_bundle_with_options(
        self,
        query: QueryType,
        chunk_query: str | None,
        correlation_id: str | None,
    ) -> QueryType:
        if chunk_query is None and correlation_id is None:
            return query
        if isinstance(query, OpenDMAQueryBundle):
            return replace(
                query,
                chunk_query=chunk_query if chunk_query is not None else query.chunk_query,
                correlation_id=(
                    correlation_id if correlation_id is not None else query.correlation_id
                ),
            )
        if isinstance(query, str):
            return OpenDMAQueryBundle(
                query_str=query, chunk_query=chunk_query, correlation_id=correlation_id
            )
        return OpenDMAQueryBundle(
            query_str=query.query_str,
            image_path=query.image_path,
            custom_embedding_strs=query.custom_embedding_strs,
            embedding=query.embedding,
            chunk_query=chunk_query,
            correlation_id=correlation_id,
        )

    _build_query_language: ClassVar[str | None] = None

    def _build_query(self, query: str) -> str:  # noqa: ARG002
        """Build the OpenDMA query from the retriever input."""
        raise NotImplementedError(
            "This retriever does not know how to create a query string from the input. "
            "Set query_language to pass a raw query through unchanged."
        )

    def _prepare_query(self, query: str) -> tuple[str, str]:
        if self.query_language is not None:
            return query, self.query_language

        built_query = self._build_query(query)
        if self._build_query_language is None:
            raise NotImplementedError("This retriever does not define a generated query language")
        return built_query, self._build_query_language

    def _get_transformations(self) -> list[TransformComponent]:
        if self.transformations is not None:
            return self.transformations
        return [Settings.node_parser]

    def _create_reader(self, query: str, query_language: str) -> OpenDMAReader:
        return OpenDMAReader(
            endpoint=self.endpoint,
            username=self.username,
            password=self.password,
            access_token=self.access_token,
            token_provider=self.token_provider,
            correlation_id=self.correlation_id,
            repository_id=self.repository_id,
            query=query,
            query_language=query_language,
            file_extractor_per_mimetype=self.file_extractor_per_mimetype,
            include_no_content=self.include_no_content,
            include_unhandled_content=self.include_unhandled_content,
            raise_on_error=self.raise_on_error,
            metadata_fn=self.metadata_fn,
        )

    def _nodes_from_document(self, document: BaseNode) -> list[BaseNode]:
        nodes = run_transformations(
            [document],
            self._get_transformations(),
            show_progress=False,
        )
        return list(nodes)

    def _nodes_from_documents(self, documents: Sequence[BaseNode]) -> list[BaseNode]:
        return [node for document in documents for node in self._nodes_from_document(document)]

    async def _anodes_from_document(self, document: BaseNode) -> list[BaseNode]:
        nodes = await arun_transformations(
            [document],
            self._get_transformations(),
            show_progress=False,
        )
        return list(nodes)

    async def _anodes_from_documents(self, documents: Sequence[BaseNode]) -> list[BaseNode]:
        nodes: list[BaseNode] = []
        for document in documents:
            nodes.extend(await self._anodes_from_document(document))
        return nodes

    def _post_processing_tokens(self, query_bundle: QueryBundle) -> list[str]:
        if self.chunk_filter == ChunkFilter.NONE and self.chunk_ranking == ChunkRanking.NONE:
            return []

        chunk_query = (
            query_bundle.chunk_query if isinstance(query_bundle, OpenDMAQueryBundle) else None
        )
        if chunk_query is None and self.query_language is None:
            chunk_query = query_bundle.query_str
        if chunk_query is None:
            raise ValueError(
                "chunk_query is required for raw-query retrieval when chunk filtering "
                "or ranking is enabled"
            )
        tokens = _tokenize(chunk_query)
        if not tokens:
            raise ValueError("chunk_query must contain at least one word")
        return tokens

    def _filter_nodes(self, nodes: list[BaseNode], query_tokens: list[str]) -> list[BaseNode]:
        if self.chunk_filter == ChunkFilter.NONE:
            return nodes

        filtered: list[BaseNode] = []
        query_token_set = set(query_tokens)
        for node in nodes:
            content_tokens = _tokenize(node.get_content())
            if self.chunk_filter == ChunkFilter.ANY:
                matches = bool(query_token_set.intersection(content_tokens))
            elif self.chunk_filter == ChunkFilter.ALL:
                matches = query_token_set.issubset(content_tokens)
            else:
                matches = _contains_phrase(content_tokens, query_tokens)
            if matches:
                filtered.append(node)
        return filtered

    def _rank_nodes(self, nodes: list[BaseNode], query_tokens: list[str]) -> list[BaseNode]:
        if self.chunk_ranking == ChunkRanking.NONE or len(nodes) < 2:
            return nodes

        corpus = [_tokenize(node.get_content()) for node in nodes]
        if not any(corpus):
            return nodes

        from rank_bm25 import BM25Okapi

        scores = BM25Okapi(corpus).get_scores(query_tokens)
        ranked_indexes = sorted(range(len(nodes)), key=lambda index: scores[index], reverse=True)
        return [nodes[index] for index in ranked_indexes]

    def _consume_batch(
        self,
        batch: list[BaseNode],
        query_tokens: list[str],
        results: list[NodeWithScore],
    ) -> None:
        remaining = self.similarity_top_k - len(results)
        results.extend(
            NodeWithScore(node=node, score=None)
            for node in self._rank_nodes(batch, query_tokens)[:remaining]
        )

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        reader = self._create_reader(*self._prepare_query(query_bundle.query_str))
        if isinstance(query_bundle, OpenDMAQueryBundle) and query_bundle.correlation_id is not None:
            reader.correlation_id = query_bundle.correlation_id
        query_tokens = self._post_processing_tokens(query_bundle)
        results: list[NodeWithScore] = []
        groups = reader.iter_data(include_empty=True)
        try:
            if self.chunk_ranking == ChunkRanking.NONE:
                for documents in groups:
                    nodes = self._filter_nodes(self._nodes_from_documents(documents), query_tokens)
                    for node in nodes:
                        results.append(NodeWithScore(node=node, score=None))
                        if len(results) >= self.similarity_top_k:
                            return results
                return results

            batch: list[BaseNode] = []
            batch_document_count = 0
            for documents in groups:
                batch.extend(
                    self._filter_nodes(self._nodes_from_documents(documents), query_tokens)
                )
                batch_document_count += 1
                if batch_document_count >= self.ranking_batch_size:
                    self._consume_batch(batch, query_tokens, results)
                    if len(results) >= self.similarity_top_k:
                        return results
                    batch = []
                    batch_document_count = 0
            if batch:
                self._consume_batch(batch, query_tokens, results)
            return results
        finally:
            groups.close()

    async def _aretrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        reader = self._create_reader(*self._prepare_query(query_bundle.query_str))
        if isinstance(query_bundle, OpenDMAQueryBundle) and query_bundle.correlation_id is not None:
            reader.correlation_id = query_bundle.correlation_id
        query_tokens = self._post_processing_tokens(query_bundle)
        results: list[NodeWithScore] = []
        groups = reader.aiter_data(include_empty=True)
        try:
            if self.chunk_ranking == ChunkRanking.NONE:
                async for documents in groups:
                    nodes = self._filter_nodes(
                        await self._anodes_from_documents(documents), query_tokens
                    )
                    for node in nodes:
                        results.append(NodeWithScore(node=node, score=None))
                        if len(results) >= self.similarity_top_k:
                            return results
                return results

            batch: list[BaseNode] = []
            batch_document_count = 0
            async for documents in groups:
                batch.extend(
                    self._filter_nodes(await self._anodes_from_documents(documents), query_tokens)
                )
                batch_document_count += 1
                if batch_document_count >= self.ranking_batch_size:
                    self._consume_batch(batch, query_tokens, results)
                    if len(results) >= self.similarity_top_k:
                        return results
                    batch = []
                    batch_document_count = 0
            if batch:
                self._consume_batch(batch, query_tokens, results)
            return results
        finally:
            await groups.aclose()


class AlfrescoRetriever(OpenDMARetriever):
    """Retrieve LlamaIndex nodes from Alfresco via OpenDMA AFTS full-text search.

    The input string is converted into a safe Alfresco AFTS ``TEXT`` query. When
    ``sites`` is set, retrieval is restricted to the matching Alfresco site
    short names.
    """

    def __init__(
        self,
        endpoint: str,
        username: str | None = None,
        password: str | None = None,
        repository_id: str = "Alfresco",
        query_language: str | None = None,
        sites: list[str] | None = None,
        file_extractor_per_mimetype: dict[str, BaseReader] | None = None,
        transformations: list[TransformComponent] | None = None,
        similarity_top_k: int = 5,
        include_no_content: bool = False,
        include_unhandled_content: bool = False,
        raise_on_error: bool = False,
        metadata_fn: Any | None = None,
        callback_manager: CallbackManager | None = None,
        object_map: dict[Any, Any] | None = None,
        objects: list[Any] | None = None,
        verbose: bool = False,
        match_mode: MatchMode = MatchMode.ANY,
        chunk_filter: ChunkFilter = ChunkFilter.ANY,
        chunk_ranking: ChunkRanking = ChunkRanking.NONE,
        ranking_batch_size: int = 20,
        *,
        access_token: str | None = None,
        token_provider: Callable[[bool], str] | None = None,
        correlation_id: str | None = None,
    ) -> None:
        """Initialise the Alfresco retriever."""
        if sites is not None:
            for site in sites:
                AlfrescoReader._validate_site_name(site)

        super().__init__(
            endpoint=endpoint,
            username=username,
            password=password,
            access_token=access_token,
            token_provider=token_provider,
            correlation_id=correlation_id,
            repository_id=repository_id,
            query_language=query_language,
            file_extractor_per_mimetype=file_extractor_per_mimetype,
            transformations=transformations,
            similarity_top_k=similarity_top_k,
            include_no_content=include_no_content,
            include_unhandled_content=include_unhandled_content,
            raise_on_error=raise_on_error,
            metadata_fn=metadata_fn,
            callback_manager=callback_manager,
            object_map=object_map,
            objects=objects,
            verbose=verbose,
            match_mode=match_mode,
            chunk_filter=chunk_filter,
            chunk_ranking=chunk_ranking,
            ranking_batch_size=ranking_batch_size,
        )
        self.sites = sites

    _build_query_language: ClassVar[str] = "alfresco:afts"

    def _build_query(self, query: str) -> str:
        normalized_query = re.sub(r"\s+", " ", query).strip()
        if not normalized_query:
            raise ValueError("query must not be empty")

        if self.match_mode == MatchMode.PHRASE:
            afts_query = f'TEXT:"{self._escape_afts_phrase(normalized_query)}"'
        else:
            operator = " OR " if self.match_mode == MatchMode.ANY else " AND "
            terms = [f'TEXT:"{self._escape_afts_phrase(word)}"' for word in _split_words(query)]
            afts_query = "(" + operator.join(terms) + ")"
        if self.sites:
            site_filters = [f'SITE:"{site}"' for site in self.sites]
            afts_query += " AND (" + " OR ".join(site_filters) + ")"

        return afts_query

    def _escape_afts_phrase(self, value: str) -> str:
        return value.replace("\\", "\\\\").replace('"', '\\"')


class FileNetP8Retriever(OpenDMARetriever):
    """Retrieve LlamaIndex nodes from FileNet P8 via OpenDMA full-text SQL search.

    The input is matched using ``match_mode`` in a FileNet P8 content search query.
    """

    def __init__(
        self,
        endpoint: str,
        username: str | None = None,
        password: str | None = None,
        repository_id: str | None = None,
        query_language: str | None = None,
        file_extractor_per_mimetype: dict[str, BaseReader] | None = None,
        transformations: list[TransformComponent] | None = None,
        similarity_top_k: int = 5,
        include_no_content: bool = False,
        include_unhandled_content: bool = False,
        raise_on_error: bool = False,
        metadata_fn: Any | None = None,
        callback_manager: CallbackManager | None = None,
        object_map: dict[Any, Any] | None = None,
        objects: list[Any] | None = None,
        verbose: bool = False,
        match_mode: MatchMode = MatchMode.ANY,
        chunk_filter: ChunkFilter = ChunkFilter.ANY,
        chunk_ranking: ChunkRanking = ChunkRanking.NONE,
        ranking_batch_size: int = 20,
        *,
        access_token: str | None = None,
        token_provider: Callable[[bool], str] | None = None,
        correlation_id: str | None = None,
    ) -> None:
        """Initialise the FileNet P8 retriever."""
        super().__init__(
            endpoint=endpoint,
            username=username,
            password=password,
            access_token=access_token,
            token_provider=token_provider,
            correlation_id=correlation_id,
            repository_id=repository_id,
            query_language=query_language,
            file_extractor_per_mimetype=file_extractor_per_mimetype,
            transformations=transformations,
            similarity_top_k=similarity_top_k,
            include_no_content=include_no_content,
            include_unhandled_content=include_unhandled_content,
            raise_on_error=raise_on_error,
            metadata_fn=metadata_fn,
            callback_manager=callback_manager,
            object_map=object_map,
            objects=objects,
            verbose=verbose,
            match_mode=match_mode,
            chunk_filter=chunk_filter,
            chunk_ranking=chunk_ranking,
            ranking_batch_size=ranking_batch_size,
        )

    _build_query_language: ClassVar[str] = "filenetp8:sql"

    def _build_query(self, query: str) -> str:
        words = _split_words(query)
        if not words:
            raise ValueError("query must not be empty")

        if self.match_mode == MatchMode.PHRASE:
            phrase = "".join(
                f"\\{character}" if character in '*?"\\' else character
                for character in " ".join(words)
            )
            content_query = f'"{phrase}"'
        else:
            operator = " OR " if self.match_mode == MatchMode.ANY else " AND "
            content_query = operator.join(self._escape_content_search_word(word) for word in words)
        content_query = self._escape_sql_string_literal(content_query)
        return (
            "SELECT d.This FROM Document d "
            "INNER JOIN ContentSearch cs ON d.This = cs.QueriedObject "
            f"WHERE CONTAINS(d.*, '{content_query}')"
        )

    def _escape_content_search_word(self, value: str) -> str:
        special_characters = frozenset("*?:^()[]{}@\\~")
        return "".join(
            f"\\{character}" if character in special_characters else character
            for character in value
        )

    def _escape_sql_string_literal(self, value: str) -> str:
        return value.replace("'", "''")


class DocumentumRetriever(OpenDMARetriever):
    """Retrieve LlamaIndex nodes from Documentum via OpenDMA DQL full-text search.

    The input is matched using ``match_mode`` in a DQL ``SEARCH DOCUMENT CONTAINS`` clause.
    """

    def __init__(
        self,
        endpoint: str,
        username: str | None = None,
        password: str | None = None,
        repository_id: str | None = None,
        query_language: str | None = None,
        file_extractor_per_mimetype: dict[str, BaseReader] | None = None,
        transformations: list[TransformComponent] | None = None,
        similarity_top_k: int = 5,
        include_no_content: bool = False,
        include_unhandled_content: bool = False,
        raise_on_error: bool = False,
        metadata_fn: Any | None = None,
        callback_manager: CallbackManager | None = None,
        object_map: dict[Any, Any] | None = None,
        objects: list[Any] | None = None,
        verbose: bool = False,
        match_mode: MatchMode = MatchMode.ANY,
        chunk_filter: ChunkFilter = ChunkFilter.ANY,
        chunk_ranking: ChunkRanking = ChunkRanking.NONE,
        ranking_batch_size: int = 20,
        *,
        access_token: str | None = None,
        token_provider: Callable[[bool], str] | None = None,
        correlation_id: str | None = None,
    ) -> None:
        """Initialise the Documentum retriever."""
        super().__init__(
            endpoint=endpoint,
            username=username,
            password=password,
            access_token=access_token,
            token_provider=token_provider,
            correlation_id=correlation_id,
            repository_id=repository_id,
            query_language=query_language,
            file_extractor_per_mimetype=file_extractor_per_mimetype,
            transformations=transformations,
            similarity_top_k=similarity_top_k,
            include_no_content=include_no_content,
            include_unhandled_content=include_unhandled_content,
            raise_on_error=raise_on_error,
            metadata_fn=metadata_fn,
            callback_manager=callback_manager,
            object_map=object_map,
            objects=objects,
            verbose=verbose,
            match_mode=match_mode,
            chunk_filter=chunk_filter,
            chunk_ranking=chunk_ranking,
            ranking_batch_size=ranking_batch_size,
        )

    _build_query_language: ClassVar[str] = "dctm:dql"

    def _build_query(self, query: str) -> str:
        words = _split_words(query)
        if not words:
            raise ValueError("query must not be empty")

        if self.match_mode == MatchMode.PHRASE:
            phrase = _quote_search_phrase(" ".join(words))
            content_query = f"'{self._escape_dql_string_literal(phrase)}'"
        else:
            operator = " OR " if self.match_mode == MatchMode.ANY else " AND "
            content_query = operator.join(
                f"'{self._escape_dql_string_literal(word)}'" for word in words
            )
        return f"SELECT * FROM dm_document SEARCH DOCUMENT CONTAINS {content_query}"

    def _escape_dql_string_literal(self, value: str) -> str:
        return value.replace("'", "''")


class OnBaseRetriever(OpenDMARetriever):
    """Retrieve LlamaIndex nodes from OnBase via OpenDMA DocumentQuery search.

    The input is matched using ``match_mode`` in the ``FullTextSearchString`` element.
    Single and double quotes are removed from the input. ANY and ALL quote
    each keyword; PHRASE quotes the entire input.
    """

    def __init__(
        self,
        endpoint: str,
        username: str | None = None,
        password: str | None = None,
        repository_id: str | None = None,
        query_language: str | None = None,
        file_extractor_per_mimetype: dict[str, BaseReader] | None = None,
        transformations: list[TransformComponent] | None = None,
        similarity_top_k: int = 5,
        include_no_content: bool = False,
        include_unhandled_content: bool = False,
        raise_on_error: bool = False,
        metadata_fn: Any | None = None,
        callback_manager: CallbackManager | None = None,
        object_map: dict[Any, Any] | None = None,
        objects: list[Any] | None = None,
        verbose: bool = False,
        match_mode: MatchMode = MatchMode.ANY,
        chunk_filter: ChunkFilter = ChunkFilter.ANY,
        chunk_ranking: ChunkRanking = ChunkRanking.NONE,
        ranking_batch_size: int = 20,
        *,
        access_token: str | None = None,
        token_provider: Callable[[bool], str] | None = None,
        correlation_id: str | None = None,
    ) -> None:
        """Initialise the OnBase retriever."""
        super().__init__(
            endpoint=endpoint,
            username=username,
            password=password,
            access_token=access_token,
            token_provider=token_provider,
            correlation_id=correlation_id,
            repository_id=repository_id,
            query_language=query_language,
            file_extractor_per_mimetype=file_extractor_per_mimetype,
            transformations=transformations,
            similarity_top_k=similarity_top_k,
            include_no_content=include_no_content,
            include_unhandled_content=include_unhandled_content,
            raise_on_error=raise_on_error,
            metadata_fn=metadata_fn,
            callback_manager=callback_manager,
            object_map=object_map,
            objects=objects,
            verbose=verbose,
            match_mode=match_mode,
            chunk_filter=chunk_filter,
            chunk_ranking=chunk_ranking,
            ranking_batch_size=ranking_batch_size,
        )

    _build_query_language: ClassVar[str] = "onbase:DocumentQuery"

    def _build_query(self, query: str) -> str:
        words = _split_words(query.replace('"', "").replace("'", ""))
        if not words:
            raise ValueError("query must not be empty")

        if self.match_mode == MatchMode.PHRASE:
            content_query = _quote_search_phrase(" ".join(words))
        else:
            operator = " OR " if self.match_mode == MatchMode.ANY else " AND "
            content_query = operator.join(f'"{word}"' for word in words)
        full_text_query = escape_xml_text(content_query, quote=False)
        return (
            "<DocumentQuery>"
            '<CustomQueries isList="true"></CustomQueries>'
            '<DateRanges isList="true"></DateRanges>'
            '<DisplayField isList="true"></DisplayField>'
            "<Distinct>false</Distinct>"
            '<DocumentRanges isList="true"></DocumentRanges>'
            "<DocumentTypeGroups></DocumentTypeGroups>"
            "<DocumentTypes></DocumentTypes>"
            f"<FullTextSearchString>{full_text_query}</FullTextSearchString>"
            "<NoteTypes></NoteTypes>"
            '<QueryKeywords isList="true"></QueryKeywords>'
            '<QueryRecords isList="true"></QueryRecords>'
            '<SortBy isList="true"></SortBy>'
            "<TextSearchType>2</TextSearchType>"
            "</DocumentQuery>"
        )


def _split_words(query: str) -> list[str]:
    return re.sub(r"\s+", " ", query).strip().split()


def _tokenize(value: str) -> list[str]:
    return re.findall(r"\w+", value.casefold(), flags=re.UNICODE)


def _contains_phrase(content_tokens: list[str], query_tokens: list[str]) -> bool:
    phrase_length = len(query_tokens)
    return any(
        content_tokens[index : index + phrase_length] == query_tokens
        for index in range(len(content_tokens) - phrase_length + 1)
    )


def _quote_search_phrase(value: str) -> str:
    # These search grammars do not provide a verified escape for embedded quotes.
    if '"' in value:
        raise ValueError("Phrase searches on this platform cannot contain double quotes")
    return f'"{value}"'
