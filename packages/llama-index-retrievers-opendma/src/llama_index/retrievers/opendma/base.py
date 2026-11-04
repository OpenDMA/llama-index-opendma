"""OpenDMA retrievers for LlamaIndex."""

from __future__ import annotations

import re
from enum import Enum
from html import escape as escape_xml_text
from typing import Any, ClassVar

from llama_index.core import Settings
from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.callbacks import CallbackManager
from llama_index.core.ingestion import arun_transformations, run_transformations
from llama_index.core.readers.base import BaseReader
from llama_index.core.schema import BaseNode, NodeWithScore, QueryBundle, TransformComponent
from llama_index.readers.opendma import AlfrescoReader, OpenDMAReader


class MatchMode(str, Enum):
    """Full-text matching semantics, subject to repository text analysis."""

    ANY = "any"
    ALL = "all"
    PHRASE = "phrase"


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
        username: str,
        password: str,
        repository_id: str,
        query_language: str | None = None,
        file_extractor_per_mimetype: dict[str, BaseReader] | None = None,
        transformations: list[TransformComponent] | None = None,
        similarity_top_k: int | None = None,
        include_no_content: bool = False,
        include_unhandled_content: bool = False,
        raise_on_error: bool = False,
        metadata_fn: Any | None = None,
        callback_manager: CallbackManager | None = None,
        object_map: dict[Any, Any] | None = None,
        objects: list[Any] | None = None,
        verbose: bool = False,
        match_mode: MatchMode = MatchMode.ANY,
    ) -> None:
        """Initialise the OpenDMA retriever."""
        if similarity_top_k is not None and similarity_top_k <= 0:
            raise ValueError("similarity_top_k must be greater than 0")

        super().__init__(
            callback_manager=callback_manager,
            object_map=object_map,
            objects=objects,
            verbose=verbose,
        )

        self.endpoint = endpoint
        self.username = username
        self.password = password
        self.repository_id = repository_id
        self.query_language = query_language
        self.match_mode = MatchMode(match_mode)
        self.file_extractor_per_mimetype = file_extractor_per_mimetype
        self.transformations = transformations
        self.similarity_top_k = similarity_top_k
        self.include_no_content = include_no_content
        self.include_unhandled_content = include_unhandled_content
        self.raise_on_error = raise_on_error
        self.metadata_fn = metadata_fn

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

    async def _anodes_from_document(self, document: BaseNode) -> list[BaseNode]:
        nodes = await arun_transformations(
            [document],
            self._get_transformations(),
            show_progress=False,
        )
        return list(nodes)

    def _limit_nodes(self, nodes: list[NodeWithScore]) -> list[NodeWithScore]:
        if self.similarity_top_k is None:
            return nodes
        return nodes[: self.similarity_top_k]

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        reader = self._create_reader(*self._prepare_query(query_bundle.query_str))

        nodes_with_score: list[NodeWithScore] = []
        for document in reader.lazy_load_data():
            for node in self._nodes_from_document(document):
                nodes_with_score.append(NodeWithScore(node=node, score=None))
                if (
                    self.similarity_top_k is not None
                    and len(nodes_with_score) >= self.similarity_top_k
                ):
                    return nodes_with_score
        return nodes_with_score

    async def _aretrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        reader = self._create_reader(*self._prepare_query(query_bundle.query_str))

        nodes_with_score: list[NodeWithScore] = []
        documents = await reader.alazy_load_data()
        for document in documents:
            for node in await self._anodes_from_document(document):
                nodes_with_score.append(NodeWithScore(node=node, score=None))
                if (
                    self.similarity_top_k is not None
                    and len(nodes_with_score) >= self.similarity_top_k
                ):
                    return nodes_with_score
        return nodes_with_score


class AlfrescoRetriever(OpenDMARetriever):
    """Retrieve LlamaIndex nodes from Alfresco via OpenDMA AFTS full-text search.

    The input string is converted into a safe Alfresco AFTS ``TEXT`` query. When
    ``sites`` is set, retrieval is restricted to the matching Alfresco site
    short names.
    """

    def __init__(
        self,
        endpoint: str,
        username: str,
        password: str,
        repository_id: str = "Alfresco",
        query_language: str | None = None,
        sites: list[str] | None = None,
        file_extractor_per_mimetype: dict[str, BaseReader] | None = None,
        transformations: list[TransformComponent] | None = None,
        similarity_top_k: int | None = None,
        include_no_content: bool = False,
        include_unhandled_content: bool = False,
        raise_on_error: bool = False,
        metadata_fn: Any | None = None,
        callback_manager: CallbackManager | None = None,
        object_map: dict[Any, Any] | None = None,
        objects: list[Any] | None = None,
        verbose: bool = False,
        match_mode: MatchMode = MatchMode.ANY,
    ) -> None:
        """Initialise the Alfresco retriever."""
        if sites is not None:
            for site in sites:
                AlfrescoReader._validate_site_name(site)

        super().__init__(
            endpoint=endpoint,
            username=username,
            password=password,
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
        username: str,
        password: str,
        repository_id: str,
        query_language: str | None = None,
        file_extractor_per_mimetype: dict[str, BaseReader] | None = None,
        transformations: list[TransformComponent] | None = None,
        similarity_top_k: int | None = None,
        include_no_content: bool = False,
        include_unhandled_content: bool = False,
        raise_on_error: bool = False,
        metadata_fn: Any | None = None,
        callback_manager: CallbackManager | None = None,
        object_map: dict[Any, Any] | None = None,
        objects: list[Any] | None = None,
        verbose: bool = False,
        match_mode: MatchMode = MatchMode.ANY,
    ) -> None:
        """Initialise the FileNet P8 retriever."""
        super().__init__(
            endpoint=endpoint,
            username=username,
            password=password,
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
        username: str,
        password: str,
        repository_id: str,
        query_language: str | None = None,
        file_extractor_per_mimetype: dict[str, BaseReader] | None = None,
        transformations: list[TransformComponent] | None = None,
        similarity_top_k: int | None = None,
        include_no_content: bool = False,
        include_unhandled_content: bool = False,
        raise_on_error: bool = False,
        metadata_fn: Any | None = None,
        callback_manager: CallbackManager | None = None,
        object_map: dict[Any, Any] | None = None,
        objects: list[Any] | None = None,
        verbose: bool = False,
        match_mode: MatchMode = MatchMode.ANY,
    ) -> None:
        """Initialise the Documentum retriever."""
        super().__init__(
            endpoint=endpoint,
            username=username,
            password=password,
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
        username: str,
        password: str,
        repository_id: str,
        query_language: str | None = None,
        file_extractor_per_mimetype: dict[str, BaseReader] | None = None,
        transformations: list[TransformComponent] | None = None,
        similarity_top_k: int | None = None,
        include_no_content: bool = False,
        include_unhandled_content: bool = False,
        raise_on_error: bool = False,
        metadata_fn: Any | None = None,
        callback_manager: CallbackManager | None = None,
        object_map: dict[Any, Any] | None = None,
        objects: list[Any] | None = None,
        verbose: bool = False,
        match_mode: MatchMode = MatchMode.ANY,
    ) -> None:
        """Initialise the OnBase retriever."""
        super().__init__(
            endpoint=endpoint,
            username=username,
            password=password,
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


def _quote_search_phrase(value: str) -> str:
    # These search grammars do not provide a verified escape for embedded quotes.
    if '"' in value:
        raise ValueError("Phrase searches on this platform cannot contain double quotes")
    return f'"{value}"'
