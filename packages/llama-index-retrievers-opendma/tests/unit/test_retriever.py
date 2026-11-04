"""Unit tests for OpenDMA retrievers."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterable
from typing import Any
from xml.etree import ElementTree

import pytest
from llama_index.core.schema import (
    BaseNode,
    Document,
    NodeWithScore,
    QueryBundle,
    TextNode,
    TransformComponent,
)
from llama_index.retrievers.opendma import (
    AlfrescoRetriever,
    ChunkFilter,
    ChunkRanking,
    DocumentumRetriever,
    FileNetP8Retriever,
    MatchMode,
    OnBaseRetriever,
    OpenDMAQueryBundle,
    OpenDMARetriever,
)


class RecordingReader:
    """Reader test double that records document consumption."""

    def __init__(self, retriever: Any) -> None:
        self.retriever = retriever

    def lazy_load_data(self) -> Iterable[Document]:
        for documents in self.iter_data():
            yield from documents

    def iter_data(
        self,
        show_progress: bool = False,  # noqa: ARG002
        include_empty: bool = False,  # noqa: ARG002
    ) -> Iterable[list[Document]]:
        for index in range(self.retriever.document_count):
            document = Document(
                text="result" if self.retriever.document_count == 1 else f"result {index}",
                id_=f"document-{index}",
            )
            self.retriever.yielded_documents += 1
            yield [document]

    async def alazy_load_data(self) -> Iterable[Document]:
        return self.lazy_load_data()

    async def aiter_data(
        self,
        show_progress: bool = False,  # noqa: ARG002
        include_empty: bool = False,  # noqa: ARG002
    ) -> AsyncIterator[list[Document]]:
        for documents in self.iter_data():
            yield documents


class RecordingOpenDMARetriever(OpenDMARetriever):
    """Retriever test double that records the query passed to reader creation."""

    created_query: str | None
    created_query_language: str | None
    document_count: int
    yielded_documents: int

    def __init__(self, *args: Any, document_count: int = 1, **kwargs: Any) -> None:
        kwargs.setdefault("chunk_filter", ChunkFilter.NONE)
        super().__init__(*args, **kwargs)
        self.created_query = None
        self.created_query_language = None
        self.document_count = document_count
        self.yielded_documents = 0

    def _create_reader(self, query: str, query_language: str) -> RecordingReader:  # type: ignore[override]
        self.created_query = query
        self.created_query_language = query_language
        return RecordingReader(self)


class RecordingAlfrescoRetriever(AlfrescoRetriever):
    """Alfresco retriever test double that records the generated AFTS query."""

    created_query: str | None
    created_query_language: str | None
    document_count: int
    yielded_documents: int

    def __init__(self, *args: Any, document_count: int = 1, **kwargs: Any) -> None:
        kwargs.setdefault("chunk_filter", ChunkFilter.NONE)
        super().__init__(*args, **kwargs)
        self.created_query = None
        self.created_query_language = None
        self.document_count = document_count
        self.yielded_documents = 0

    def _create_reader(self, query: str, query_language: str) -> RecordingReader:  # type: ignore[override]
        self.created_query = query
        self.created_query_language = query_language
        return RecordingReader(self)


class RecordingFileNetP8Retriever(FileNetP8Retriever):
    """FileNet P8 retriever test double that records the generated SQL query."""

    created_query: str | None
    created_query_language: str | None
    document_count: int
    yielded_documents: int

    def __init__(self, *args: Any, document_count: int = 1, **kwargs: Any) -> None:
        kwargs.setdefault("chunk_filter", ChunkFilter.NONE)
        super().__init__(*args, **kwargs)
        self.created_query = None
        self.created_query_language = None
        self.document_count = document_count
        self.yielded_documents = 0

    def _create_reader(self, query: str, query_language: str) -> RecordingReader:  # type: ignore[override]
        self.created_query = query
        self.created_query_language = query_language
        return RecordingReader(self)


class RecordingDocumentumRetriever(DocumentumRetriever):
    """Documentum retriever test double that records the generated DQL query."""

    created_query: str | None
    created_query_language: str | None
    document_count: int
    yielded_documents: int

    def __init__(self, *args: Any, document_count: int = 1, **kwargs: Any) -> None:
        kwargs.setdefault("chunk_filter", ChunkFilter.NONE)
        super().__init__(*args, **kwargs)
        self.created_query = None
        self.created_query_language = None
        self.document_count = document_count
        self.yielded_documents = 0

    def _create_reader(self, query: str, query_language: str) -> RecordingReader:  # type: ignore[override]
        self.created_query = query
        self.created_query_language = query_language
        return RecordingReader(self)


class RecordingOnBaseRetriever(OnBaseRetriever):
    """OnBase retriever test double that records the generated XML query."""

    created_query: str | None
    created_query_language: str | None
    document_count: int
    yielded_documents: int

    def __init__(self, *args: Any, document_count: int = 1, **kwargs: Any) -> None:
        kwargs.setdefault("chunk_filter", ChunkFilter.NONE)
        super().__init__(*args, **kwargs)
        self.created_query = None
        self.created_query_language = None
        self.document_count = document_count
        self.yielded_documents = 0

    def _create_reader(self, query: str, query_language: str) -> RecordingReader:  # type: ignore[override]
        self.created_query = query
        self.created_query_language = query_language
        return RecordingReader(self)


class GroupedRecordingReader:
    """Reader test double that preserves configured source-document groups."""

    def __init__(self, retriever: Any) -> None:
        self.retriever = retriever

    def iter_data(
        self,
        show_progress: bool = False,  # noqa: ARG002
        include_empty: bool = False,  # noqa: ARG002
    ) -> Iterable[list[Document]]:
        for group_index, group in enumerate(self.retriever.document_groups):
            self.retriever.yielded_groups += 1
            yield [
                Document(text=content, id_=f"document-{group_index}-{node_index}")
                for node_index, content in enumerate(group)
            ]

    async def aiter_data(
        self,
        show_progress: bool = False,  # noqa: ARG002
        include_empty: bool = False,  # noqa: ARG002
    ) -> AsyncIterator[list[Document]]:
        for documents in self.iter_data():
            yield documents


class GroupedRecordingRetriever(OpenDMARetriever):
    """Retriever test double with explicit OpenDMA source-document groups."""

    def __init__(
        self,
        *args: Any,
        document_groups: list[list[str]],
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.document_groups = document_groups
        self.yielded_groups = 0

    def _create_reader(  # type: ignore[override]
        self,
        query: str,  # noqa: ARG002
        query_language: str,  # noqa: ARG002
    ) -> GroupedRecordingReader:
        return GroupedRecordingReader(self)


class GeneratedGroupedRecordingRetriever(GroupedRecordingRetriever):
    """Grouped retriever that builds a repository query from natural language."""

    _build_query_language = "test:generated"

    def _build_query(self, query: str) -> str:
        return f"generated:{query}"


class SplitFirstDocument(TransformComponent):
    """Test transformation that splits the first document into two nodes."""

    def __call__(self, nodes: list[BaseNode], **_: Any) -> list[BaseNode]:  # type: ignore[override]
        node = nodes[0]
        text = node.get_content()
        return [
            TextNode(text=f"{text} chunk 0", id_=f"{node.node_id}-chunk-0"),
            TextNode(text=f"{text} chunk 1", id_=f"{node.node_id}-chunk-1"),
        ]


def node_texts(nodes: list[NodeWithScore]) -> list[str]:
    return [node.node.get_content() for node in nodes]


@pytest.mark.parametrize(
    ("retriever_type", "expected"),
    [
        (
            RecordingAlfrescoRetriever,
            {
                MatchMode.ANY: '(TEXT:"website" OR TEXT:"design")',
                MatchMode.ALL: '(TEXT:"website" AND TEXT:"design")',
                MatchMode.PHRASE: 'TEXT:"website design"',
            },
        ),
        (
            RecordingFileNetP8Retriever,
            {
                MatchMode.ANY: "CONTAINS(d.*, 'website OR design')",
                MatchMode.ALL: "CONTAINS(d.*, 'website AND design')",
                MatchMode.PHRASE: """CONTAINS(d.*, '"website design"')""",
            },
        ),
        (
            RecordingDocumentumRetriever,
            {
                MatchMode.ANY: "CONTAINS 'website' OR 'design'",
                MatchMode.ALL: "CONTAINS 'website' AND 'design'",
                MatchMode.PHRASE: """CONTAINS '"website design"'""",
            },
        ),
        (
            RecordingOnBaseRetriever,
            {
                MatchMode.ANY: '"website" OR "design"',
                MatchMode.ALL: '"website" AND "design"',
                MatchMode.PHRASE: '"website design"',
            },
        ),
    ],
)
@pytest.mark.parametrize("match_mode", list(MatchMode))
def test_matching_modes_in_sync_and_async_search(
    retriever_type: Any, expected: dict[MatchMode, str], match_mode: MatchMode
) -> None:
    retriever = retriever_type(
        endpoint="http://localhost/opendma",
        username="ignored",
        password="ignored",
        repository_id="test",
        match_mode=match_mode,
        transformations=[],
    )
    documents = retriever.retrieve("  website\t design\n")
    query = retriever.created_query
    if isinstance(retriever, OnBaseRetriever):
        assert (
            ElementTree.fromstring(query).findtext("FullTextSearchString") == expected[match_mode]
        )
    else:
        assert expected[match_mode] in query
    assert node_texts(asyncio.run(retriever.aretrieve("  website\t design\n"))) == node_texts(
        documents
    )
    assert retriever.created_query == query


def test_documentum_phrase_rejects_embedded_quotes() -> None:
    retriever = RecordingDocumentumRetriever(
        endpoint="http://localhost/opendma",
        username="ignored",
        password="ignored",
        repository_id="test",
        match_mode=MatchMode.PHRASE,
        transformations=[],
    )
    with pytest.raises(ValueError):
        retriever.retrieve('website "design"')
    assert retriever.created_query is None


def test_filenet_phrase_escapes_search_syntax_and_sql() -> None:
    retriever = RecordingFileNetP8Retriever(
        endpoint="http://localhost/opendma",
        username="ignored",
        password="ignored",
        repository_id="test",
        match_mode=MatchMode.PHRASE,
        transformations=[],
    )
    retriever.retrieve("""owner's "design"?""")
    assert """'"owner''s \\"design\\"\\?"'""" in (retriever.created_query or "")


def test_documentum_phrase_escapes_apostrophes() -> None:
    retriever = RecordingDocumentumRetriever(
        endpoint="http://localhost/opendma",
        username="ignored",
        password="ignored",
        repository_id="test",
        match_mode=MatchMode.PHRASE,
        transformations=[],
    )
    retriever.retrieve("owner's design")
    assert """CONTAINS '"owner''s design"'""" in (retriever.created_query or "")


def test_onbase_phrase_preserves_text_through_xml_encoding() -> None:
    retriever = RecordingOnBaseRetriever(
        endpoint="http://localhost/opendma",
        username="ignored",
        password="ignored",
        repository_id="test",
        match_mode=MatchMode.PHRASE,
        transformations=[],
    )
    retriever.retrieve("research & <development>")
    root = ElementTree.fromstring(retriever.created_query or "")
    assert root.findtext("FullTextSearchString") == '"research & <development>"'


@pytest.mark.parametrize("match_mode", list(MatchMode))
@pytest.mark.parametrize(
    ("query", "terms"),
    [
        ("research OR development", ["research", "OR", "development"]),
        ("research AND development", ["research", "AND", "development"]),
        ("research NOT development", ["research", "NOT", "development"]),
        ('"website design"', ["website", "design"]),
        ("""owner's "website" design""", ["owners", "website", "design"]),
        ("research & <development>", ["research", "&", "<development>"]),
    ],
)
def test_onbase_quotes_filtered_input(match_mode: MatchMode, query: str, terms: list[str]) -> None:
    retriever = RecordingOnBaseRetriever(
        endpoint="http://localhost/opendma",
        username="ignored",
        password="ignored",
        repository_id="OnBase",
        transformations=[],
        match_mode=match_mode,
    )
    retriever.retrieve(query)
    root = ElementTree.fromstring(retriever.created_query or "")
    if match_mode == MatchMode.PHRASE:
        expected = '"' + " ".join(terms) + '"'
    else:
        operator = " OR " if match_mode == MatchMode.ANY else " AND "
        expected = operator.join(f'"{term}"' for term in terms)
    assert root.findtext("FullTextSearchString") == expected


@pytest.mark.parametrize("match_mode", list(MatchMode))
@pytest.mark.parametrize("query", ["  \n\t  ", """ ' "" ' """])
def test_onbase_rejects_empty_filtered_input(match_mode: MatchMode, query: str) -> None:
    retriever = RecordingOnBaseRetriever(
        endpoint="http://localhost/opendma",
        username="ignored",
        password="ignored",
        repository_id="OnBase",
        match_mode=match_mode,
    )
    with pytest.raises(ValueError, match="query must not be empty"):
        retriever.retrieve(query)
    assert retriever.created_query is None


@pytest.mark.parametrize(
    "retriever_type",
    [OpenDMARetriever, AlfrescoRetriever, FileNetP8Retriever, DocumentumRetriever, OnBaseRetriever],
)
def test_match_mode_validation(retriever_type: type[OpenDMARetriever]) -> None:
    kwargs: dict[str, Any] = {
        "endpoint": "http://localhost/opendma",
        "username": "ignored",
        "password": "ignored",
        "repository_id": "test",
        "query_language": "test:query",
    }
    assert retriever_type(**kwargs).match_mode == MatchMode.ANY
    for mode in MatchMode:
        assert retriever_type(**kwargs, match_mode=mode.value).match_mode == mode  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        retriever_type(**kwargs, match_mode="invalid")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("retriever_type", "platform_language"),
    [
        (RecordingOpenDMARetriever, "custom:query"),
        (RecordingAlfrescoRetriever, "alfresco:afts"),
        (RecordingFileNetP8Retriever, "filenetp8:sql"),
        (RecordingDocumentumRetriever, "dctm:dql"),
        (RecordingOnBaseRetriever, "onbase:DocumentQuery"),
    ],
)
@pytest.mark.parametrize("use_custom_language", [False, True])
def test_explicit_language_preserves_raw_query(
    retriever_type: Any,
    platform_language: str,
    use_custom_language: bool,
) -> None:
    selected_language = "custom:query" if use_custom_language else platform_language
    options = {"sites": ["swsdp"]} if retriever_type is RecordingAlfrescoRetriever else {}
    retriever = retriever_type(
        endpoint="http://localhost/opendma",
        username="ignored",
        password="ignored",
        repository_id="test",
        query_language=selected_language,
        match_mode=MatchMode.PHRASE,
        transformations=[],
        **options,
    )
    raw_query = """  SELECT *\nWHERE title = 'a "quoted" value'  """

    sync_nodes = retriever.retrieve(raw_query)
    assert retriever.created_query == raw_query
    assert retriever.created_query_language == selected_language

    async_nodes = asyncio.run(retriever.aretrieve(raw_query))
    assert node_texts(async_nodes) == node_texts(sync_nodes)
    assert retriever.created_query == raw_query
    assert retriever.created_query_language == selected_language


@pytest.mark.parametrize(
    ("retriever_type", "platform_language"),
    [
        (RecordingAlfrescoRetriever, "alfresco:afts"),
        (RecordingFileNetP8Retriever, "filenetp8:sql"),
        (RecordingDocumentumRetriever, "dctm:dql"),
        (RecordingOnBaseRetriever, "onbase:DocumentQuery"),
    ],
)
def test_generated_query_uses_platform_language(
    retriever_type: Any,
    platform_language: str,
) -> None:
    retriever = retriever_type(
        endpoint="http://localhost/opendma",
        username="ignored",
        password="ignored",
        repository_id="test",
        transformations=[],
    )

    retriever.retrieve("website design")
    assert retriever.created_query != "website design"
    assert retriever.created_query_language == platform_language

    asyncio.run(retriever.aretrieve("website design"))
    assert retriever.created_query_language == platform_language


def test_generic_retriever_requires_query_language_on_retrieval() -> None:
    retriever = RecordingOpenDMARetriever(
        endpoint="http://localhost/opendma",
        username="ignored",
        password="ignored",
        repository_id="test",
    )

    with pytest.raises(NotImplementedError, match="does not know how to create"):
        retriever.retrieve("website design")
    with pytest.raises(NotImplementedError, match="does not know how to create"):
        asyncio.run(retriever.aretrieve("website design"))
    assert retriever.created_query is None
    assert retriever.created_query_language is None


class TestChunkPostProcessing:
    """Test filtering, ranking, and source-document batching."""

    @pytest.mark.parametrize(
        ("chunk_filter", "expected"),
        [
            (ChunkFilter.NONE, ["Catalog only", "DOG and cat", "A dog cat"]),
            (ChunkFilter.ANY, ["DOG and cat", "A dog cat"]),
            (ChunkFilter.ALL, ["DOG and cat", "A dog cat"]),
            (ChunkFilter.PHRASE, ["A dog cat"]),
        ],
    )
    def test_filter_modes_use_casefolded_word_tokens(
        self,
        chunk_filter: ChunkFilter,
        expected: list[str],
    ) -> None:
        retriever = GroupedRecordingRetriever(
            endpoint="http://localhost/opendma",
            username="ignored",
            password="ignored",
            repository_id="test",
            query_language="test:raw",
            transformations=[],
            chunk_filter=chunk_filter,
            document_groups=[["Catalog only", "DOG and cat", "A dog cat"]],
            similarity_top_k=5,
        )

        nodes = retriever.retrieve("raw query", chunk_query="dog cat")

        assert node_texts(nodes) == expected

    def test_default_filter_is_any(self) -> None:
        retriever = GeneratedGroupedRecordingRetriever(
            endpoint="http://localhost/opendma",
            username="ignored",
            password="ignored",
            repository_id="test",
            transformations=[],
            document_groups=[["alpha match", "unrelated"]],
        )

        assert node_texts(retriever.retrieve("alpha")) == ["alpha match"]

    @pytest.mark.parametrize("chunk_filter", list(ChunkFilter))
    def test_filtering_has_sync_async_parity(self, chunk_filter: ChunkFilter) -> None:
        def create_retriever() -> GroupedRecordingRetriever:
            return GroupedRecordingRetriever(
                endpoint="http://localhost/opendma",
                username="ignored",
                password="ignored",
                repository_id="test",
                query_language="test:raw",
                transformations=[],
                chunk_filter=chunk_filter,
                document_groups=[["alpha beta", "beta alpha", "alphabet"]],
                similarity_top_k=5,
            )

        sync_nodes = create_retriever().retrieve("raw", chunk_query="alpha beta")
        async_nodes = asyncio.run(create_retriever().aretrieve("raw", chunk_query="alpha beta"))

        assert node_texts(async_nodes) == node_texts(sync_nodes)

    @pytest.mark.parametrize(
        ("chunk_filter", "chunk_ranking"),
        [
            (ChunkFilter.ANY, ChunkRanking.NONE),
            (ChunkFilter.NONE, ChunkRanking.BM25),
        ],
    )
    def test_raw_query_requires_chunk_query_for_post_processing(
        self,
        chunk_filter: ChunkFilter,
        chunk_ranking: ChunkRanking,
    ) -> None:
        retriever = GroupedRecordingRetriever(
            endpoint="http://localhost/opendma",
            username="ignored",
            password="ignored",
            repository_id="test",
            query_language="test:raw",
            transformations=[],
            chunk_filter=chunk_filter,
            chunk_ranking=chunk_ranking,
            document_groups=[["alpha"]],
        )

        with pytest.raises(ValueError, match="chunk_query is required"):
            retriever.retrieve("SELECT something")

    def test_raw_query_needs_no_chunk_query_when_post_processing_is_disabled(self) -> None:
        retriever = GroupedRecordingRetriever(
            endpoint="http://localhost/opendma",
            username="ignored",
            password="ignored",
            repository_id="test",
            query_language="test:raw",
            transformations=[],
            chunk_filter=ChunkFilter.NONE,
            chunk_ranking=ChunkRanking.NONE,
            document_groups=[["alpha"]],
        )

        assert node_texts(retriever.retrieve("SELECT something")) == ["alpha"]

    def test_generated_query_uses_original_input_for_filtering(self) -> None:
        retriever = GeneratedGroupedRecordingRetriever(
            endpoint="http://localhost/opendma",
            username="ignored",
            password="ignored",
            repository_id="test",
            transformations=[],
            chunk_filter=ChunkFilter.ALL,
            document_groups=[["website localisation", "generated test query"]],
        )

        nodes = retriever.retrieve("website localisation")

        assert node_texts(nodes) == ["website localisation"]

    def test_chunk_query_overrides_generated_input(self) -> None:
        retriever = GeneratedGroupedRecordingRetriever(
            endpoint="http://localhost/opendma",
            username="ignored",
            password="ignored",
            repository_id="test",
            transformations=[],
            chunk_filter=ChunkFilter.ALL,
            document_groups=[["website localisation", "contract details"]],
        )

        nodes = retriever.retrieve("website localisation", chunk_query="contract")

        assert node_texts(nodes) == ["contract details"]

    def test_query_engine_can_supply_chunk_query_in_query_bundle(self) -> None:
        retriever = GroupedRecordingRetriever(
            endpoint="http://localhost/opendma",
            username="ignored",
            password="ignored",
            repository_id="test",
            query_language="test:raw",
            transformations=[],
            document_groups=[["contract details", "website localisation"]],
        )

        nodes = retriever.retrieve(
            OpenDMAQueryBundle(query_str="SELECT something", chunk_query="contract")
        )

        assert node_texts(nodes) == ["contract details"]

    def test_bm25_ranks_chunks_within_repository_batch(self) -> None:
        retriever = GroupedRecordingRetriever(
            endpoint="http://localhost/opendma",
            username="ignored",
            password="ignored",
            repository_id="test",
            query_language="test:raw",
            transformations=[],
            chunk_filter=ChunkFilter.ANY,
            chunk_ranking=ChunkRanking.BM25,
            ranking_batch_size=2,
            document_groups=[
                ["alpha unrelated words", "alpha beta beta beta"],
                ["beta only"],
                ["alpha beta from a later repository document"],
            ],
            similarity_top_k=2,
        )

        nodes = retriever.retrieve("raw", chunk_query="alpha beta")

        assert node_texts(nodes) == ["alpha beta beta beta", "beta only"]
        assert retriever.yielded_groups == 2
        assert all(node.score is None for node in nodes)

    def test_bm25_ranking_has_sync_async_parity(self) -> None:
        def create_retriever() -> GroupedRecordingRetriever:
            return GroupedRecordingRetriever(
                endpoint="http://localhost/opendma",
                username="ignored",
                password="ignored",
                repository_id="test",
                query_language="test:raw",
                transformations=[],
                chunk_filter=ChunkFilter.ANY,
                chunk_ranking=ChunkRanking.BM25,
                ranking_batch_size=2,
                document_groups=[
                    ["alpha unrelated words", "alpha beta beta beta"],
                    ["beta only"],
                ],
                similarity_top_k=2,
            )

        sync_nodes = create_retriever().retrieve("raw", chunk_query="alpha beta")
        async_nodes = asyncio.run(create_retriever().aretrieve("raw", chunk_query="alpha beta"))

        assert node_texts(async_nodes) == node_texts(sync_nodes)

    def test_ranking_continues_with_next_batch_until_top_k_is_reached(self) -> None:
        retriever = GroupedRecordingRetriever(
            endpoint="http://localhost/opendma",
            username="ignored",
            password="ignored",
            repository_id="test",
            query_language="test:raw",
            transformations=[],
            chunk_filter=ChunkFilter.ALL,
            chunk_ranking=ChunkRanking.BM25,
            ranking_batch_size=2,
            document_groups=[
                ["alpha only"],
                [],
                ["alpha beta first"],
                ["alpha beta second"],
            ],
            similarity_top_k=2,
        )

        nodes = retriever.retrieve("raw", chunk_query="alpha beta")

        assert node_texts(nodes) == ["alpha beta first", "alpha beta second"]
        assert retriever.yielded_groups == 4

    def test_ranking_flushes_final_partial_batch(self) -> None:
        retriever = GroupedRecordingRetriever(
            endpoint="http://localhost/opendma",
            username="ignored",
            password="ignored",
            repository_id="test",
            query_language="test:raw",
            transformations=[],
            chunk_filter=ChunkFilter.ANY,
            chunk_ranking=ChunkRanking.BM25,
            ranking_batch_size=5,
            document_groups=[["alpha short"], ["alpha alpha relevant"]],
            similarity_top_k=2,
        )

        nodes = retriever.retrieve("raw", chunk_query="alpha")

        assert len(nodes) == 2
        assert retriever.yielded_groups == 2

    @pytest.mark.parametrize("ranking_batch_size", [0, -1])
    def test_ranking_rejects_non_positive_batch_size(self, ranking_batch_size: int) -> None:
        with pytest.raises(ValueError, match="ranking_batch_size must be greater than 0"):
            GroupedRecordingRetriever(
                endpoint="http://localhost/opendma",
                username="ignored",
                password="ignored",
                repository_id="test",
                query_language="test:raw",
                chunk_ranking=ChunkRanking.BM25,
                ranking_batch_size=ranking_batch_size,
                document_groups=[],
            )


class TestOpenDMARetriever:
    """Test cases for OpenDMARetriever."""

    @pytest.mark.parametrize("match_mode", list(MatchMode))
    def test_retrieve_passes_query_through_unchanged(self, match_mode: MatchMode) -> None:
        retriever = RecordingOpenDMARetriever(
            endpoint="http://localhost:8080/opendma",
            username="ignored",
            password="ignored",
            repository_id="sample-repo",
            query_language="test:test-query-language",
            match_mode=match_mode,
            transformations=[],
        )

        nodes = retriever.retrieve("test-raw input")

        assert node_texts(nodes) == ["result"]
        assert retriever.created_query == "test-raw input"

    def test_retrieve_accepts_query_bundle(self) -> None:
        retriever = RecordingOpenDMARetriever(
            endpoint="http://localhost:8080/opendma",
            username="ignored",
            password="ignored",
            repository_id="sample-repo",
            query_language="test:test-query-language",
            transformations=[],
        )

        retriever.retrieve(QueryBundle("test-query-bundle input"))

        assert retriever.created_query == "test-query-bundle input"

    def test_retrieve_returns_all_available_nodes_below_default_limit(self) -> None:
        retriever = RecordingOpenDMARetriever(
            endpoint="http://localhost:8080/opendma",
            username="ignored",
            password="ignored",
            repository_id="sample-repo",
            query_language="test:test-query-language",
            transformations=[],
            document_count=3,
        )

        nodes = retriever.retrieve("test-raw input")

        assert node_texts(nodes) == ["result 0", "result 1", "result 2"]
        assert retriever.yielded_documents == 3

    def test_retrieve_defaults_similarity_top_k_to_five(self) -> None:
        retriever = RecordingOpenDMARetriever(
            endpoint="http://localhost:8080/opendma",
            username="ignored",
            password="ignored",
            repository_id="sample-repo",
            query_language="test:test-query-language",
            transformations=[],
            document_count=7,
        )

        nodes = retriever.retrieve("test-raw input")

        assert len(nodes) == 5
        assert retriever.yielded_documents == 5

    def test_retrieve_respects_similarity_top_k(self) -> None:
        retriever = RecordingOpenDMARetriever(
            endpoint="http://localhost:8080/opendma",
            username="ignored",
            password="ignored",
            repository_id="sample-repo",
            query_language="test:test-query-language",
            transformations=[],
            similarity_top_k=2,
            document_count=5,
        )

        nodes = retriever.retrieve("test-raw input")

        assert node_texts(nodes) == ["result 0", "result 1"]
        assert retriever.yielded_documents == 2

    def test_retrieve_applies_similarity_top_k_after_transformations(self) -> None:
        retriever = RecordingOpenDMARetriever(
            endpoint="http://localhost:8080/opendma",
            username="ignored",
            password="ignored",
            repository_id="sample-repo",
            query_language="test:test-query-language",
            transformations=[SplitFirstDocument()],
            similarity_top_k=1,
            document_count=2,
        )

        nodes = retriever.retrieve("test-raw input")

        assert node_texts(nodes) == ["result 0 chunk 0"]
        assert retriever.yielded_documents == 1

    def test_aretrieve_respects_similarity_top_k(self) -> None:
        retriever = RecordingOpenDMARetriever(
            endpoint="http://localhost:8080/opendma",
            username="ignored",
            password="ignored",
            repository_id="sample-repo",
            query_language="test:test-query-language",
            transformations=[],
            similarity_top_k=2,
            document_count=5,
        )

        nodes = asyncio.run(retriever.aretrieve("test-raw input"))

        assert node_texts(nodes) == ["result 0", "result 1"]
        assert retriever.yielded_documents == 2

    @pytest.mark.parametrize("similarity_top_k", [0, -1])
    def test_init_rejects_non_positive_similarity_top_k(self, similarity_top_k: int) -> None:
        with pytest.raises(ValueError, match="similarity_top_k must be greater than 0"):
            RecordingOpenDMARetriever(
                endpoint="http://localhost:8080/opendma",
                username="ignored",
                password="ignored",
                repository_id="sample-repo",
                query_language="test:test-query-language",
                similarity_top_k=similarity_top_k,
            )

    def test_retrieve_returns_node_with_score(self) -> None:
        retriever = RecordingOpenDMARetriever(
            endpoint="http://localhost:8080/opendma",
            username="ignored",
            password="ignored",
            repository_id="sample-repo",
            query_language="test:test-query-language",
            transformations=[],
        )

        nodes = retriever.retrieve("test-raw input")

        assert isinstance(nodes[0], NodeWithScore)
        assert nodes[0].score is None


class TestAlfrescoRetriever:
    """Test cases for AlfrescoRetriever."""

    def test_retrieve_builds_afts_full_text_query(self) -> None:
        retriever = RecordingAlfrescoRetriever(
            endpoint="http://localhost:7070/opendma/alf",
            username="admin",
            password="admin",
            transformations=[],
        )

        retriever.retrieve("website design")

        assert retriever.repository_id == "Alfresco"
        assert retriever.query_language is None
        assert retriever.created_query_language == "alfresco:afts"
        assert retriever.created_query == '(TEXT:"website" OR TEXT:"design")'

    def test_retrieve_respects_inherited_similarity_top_k(self) -> None:
        retriever = RecordingAlfrescoRetriever(
            endpoint="http://localhost:7070/opendma/alf",
            username="admin",
            password="admin",
            transformations=[],
            similarity_top_k=1,
            document_count=3,
        )

        nodes = retriever.retrieve("website design")

        assert node_texts(nodes) == ["result 0"]
        assert retriever.yielded_documents == 1

    def test_retrieve_escapes_afts_phrase(self) -> None:
        retriever = RecordingAlfrescoRetriever(
            endpoint="http://localhost:7070/opendma/alf",
            username="admin",
            password="admin",
            transformations=[],
            match_mode=MatchMode.PHRASE,
        )

        retriever.retrieve(r'website "design" \ localisation')

        assert retriever.created_query == r'TEXT:"website \"design\" \\ localisation"'

    @pytest.mark.parametrize(
        ("match_mode", "expression"),
        [
            (MatchMode.ANY, '(TEXT:"website" OR TEXT:"design")'),
            (MatchMode.ALL, '(TEXT:"website" AND TEXT:"design")'),
            (MatchMode.PHRASE, 'TEXT:"website design"'),
        ],
    )
    def test_retrieve_adds_site_filter(self, match_mode: MatchMode, expression: str) -> None:
        retriever = RecordingAlfrescoRetriever(
            endpoint="http://localhost:7070/opendma/alf",
            username="admin",
            password="admin",
            transformations=[],
            sites=["swsdp", "engineering"],
            match_mode=match_mode,
        )

        retriever.retrieve("website design")

        assert retriever.created_query == (expression + ' AND (SITE:"swsdp" OR SITE:"engineering")')

    def test_retrieve_rejects_empty_query(self) -> None:
        retriever = RecordingAlfrescoRetriever(
            endpoint="http://localhost:7070/opendma/alf",
            username="admin",
            password="admin",
            transformations=[],
        )

        with pytest.raises(ValueError, match="query must not be empty"):
            retriever.retrieve("  \n\t  ")

    @pytest.mark.parametrize("character", ['"', "*", "\\", ">", "<", "?", "/", ":", "|"])
    def test_init_rejects_site_names_with_forbidden_characters(self, character: str) -> None:
        with pytest.raises(ValueError, match="Alfresco site names cannot contain"):
            RecordingAlfrescoRetriever(
                endpoint="http://localhost:7070/opendma/alf",
                username="admin",
                password="admin",
                sites=[f"site{character}name"],
            )

    @pytest.mark.parametrize(
        ("site_name", "message"),
        [
            ("site.", "end with a period"),
            ("site ", "end with a space"),
        ],
    )
    def test_init_rejects_site_names_with_invalid_endings(
        self,
        site_name: str,
        message: str,
    ) -> None:
        with pytest.raises(ValueError, match=message):
            RecordingAlfrescoRetriever(
                endpoint="http://localhost:7070/opendma/alf",
                username="admin",
                password="admin",
                sites=[site_name],
            )


class TestFileNetP8Retriever:
    """Test cases for FileNetP8Retriever."""

    def test_retrieve_builds_content_search_query(self) -> None:
        retriever = RecordingFileNetP8Retriever(
            endpoint="http://localhost:8080/opendma/filenet",
            username="admin",
            password="admin",
            repository_id="FileNetP8",
            transformations=[],
        )

        retriever.retrieve("foo bar")

        assert retriever.query_language is None
        assert retriever.created_query_language == "filenetp8:sql"
        assert retriever.created_query == (
            "SELECT d.This FROM Document d "
            "INNER JOIN ContentSearch cs ON d.This = cs.QueriedObject "
            "WHERE CONTAINS(d.*, 'foo OR bar')"
        )

    def test_retrieve_escapes_content_query_and_sql_literal(self) -> None:
        retriever = RecordingFileNetP8Retriever(
            endpoint="http://localhost:8080/opendma/filenet",
            username="admin",
            password="admin",
            repository_id="FileNetP8",
            transformations=[],
        )

        retriever.retrieve("owner's name?")

        assert retriever.created_query == (
            "SELECT d.This FROM Document d "
            "INNER JOIN ContentSearch cs ON d.This = cs.QueriedObject "
            "WHERE CONTAINS(d.*, 'owner''s OR name\\?')"
        )

    def test_retrieve_rejects_empty_query(self) -> None:
        retriever = RecordingFileNetP8Retriever(
            endpoint="http://localhost:8080/opendma/filenet",
            username="admin",
            password="admin",
            repository_id="FileNetP8",
            transformations=[],
        )

        with pytest.raises(ValueError, match="query must not be empty"):
            retriever.retrieve("  \n\t  ")


class TestDocumentumRetriever:
    """Test cases for DocumentumRetriever."""

    def test_retrieve_builds_dql_full_text_query(self) -> None:
        retriever = RecordingDocumentumRetriever(
            endpoint="http://localhost:8080/opendma/documentum",
            username="admin",
            password="admin",
            repository_id="Documentum",
            transformations=[],
        )

        retriever.retrieve("foo bar")

        assert retriever.query_language is None
        assert retriever.created_query_language == "dctm:dql"
        assert retriever.created_query == (
            "SELECT * FROM dm_document SEARCH DOCUMENT CONTAINS 'foo' OR 'bar'"
        )

    def test_retrieve_escapes_dql_string_literals(self) -> None:
        retriever = RecordingDocumentumRetriever(
            endpoint="http://localhost:8080/opendma/documentum",
            username="admin",
            password="admin",
            repository_id="Documentum",
            transformations=[],
        )

        retriever.retrieve("owner's name")

        assert retriever.created_query == (
            "SELECT * FROM dm_document SEARCH DOCUMENT CONTAINS 'owner''s' OR 'name'"
        )

    def test_retrieve_rejects_empty_query(self) -> None:
        retriever = RecordingDocumentumRetriever(
            endpoint="http://localhost:8080/opendma/documentum",
            username="admin",
            password="admin",
            repository_id="Documentum",
            transformations=[],
        )

        with pytest.raises(ValueError, match="query must not be empty"):
            retriever.retrieve("  \n\t  ")


class TestOnBaseRetriever:
    """Test cases for OnBaseRetriever."""

    def test_retrieve_builds_document_query_xml(self) -> None:
        retriever = RecordingOnBaseRetriever(
            endpoint="http://localhost:8080/opendma/onbase",
            username="admin",
            password="admin",
            repository_id="OnBase",
            transformations=[],
        )

        retriever.retrieve("foo bar")

        assert retriever.query_language is None
        assert retriever.created_query_language == "onbase:DocumentQuery"
        assert '<FullTextSearchString>"foo" OR "bar"</FullTextSearchString>' in (
            retriever.created_query or ""
        )
        assert "<TextSearchType>2</TextSearchType>" in (retriever.created_query or "")

    def test_retrieve_xml_escapes_full_text_search_string(self) -> None:
        retriever = RecordingOnBaseRetriever(
            endpoint="http://localhost:8080/opendma/onbase",
            username="admin",
            password="admin",
            repository_id="OnBase",
            transformations=[],
        )

        retriever.retrieve("<test foo bar")

        assert '<FullTextSearchString>"&lt;test" OR "foo" OR "bar"</FullTextSearchString>' in (
            retriever.created_query or ""
        )

    def test_retrieve_rejects_empty_query(self) -> None:
        retriever = RecordingOnBaseRetriever(
            endpoint="http://localhost:8080/opendma/onbase",
            username="admin",
            password="admin",
            repository_id="OnBase",
            transformations=[],
        )

        with pytest.raises(ValueError, match="query must not be empty"):
            retriever.retrieve("  \n\t  ")
