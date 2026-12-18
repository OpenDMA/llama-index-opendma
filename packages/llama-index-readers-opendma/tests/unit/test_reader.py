"""Unit tests for OpenDMAReader."""

from __future__ import annotations

import asyncio
from io import BytesIO
from pathlib import Path
from typing import Any
from unittest.mock import Mock, call

import pytest
from llama_index.core.readers.base import BaseReader
from llama_index.core.schema import Document
from llama_index.readers.opendma import AlfrescoReader, OpenDMAReader
from opendma.api import OdmaDataContentElement, OdmaDocument, OdmaFolder, OdmaId, OdmaQName


@pytest.mark.parametrize("reader_class", [OpenDMAReader, AlfrescoReader])
@pytest.mark.parametrize("asynchronous", [False, True])
def test_reads_document_and_recursive_folder_paths(
    monkeypatch: pytest.MonkeyPatch,
    reader_class: type[OpenDMAReader],
    asynchronous: bool,
) -> None:
    document_path = "/Finance/Résumé 100%.txt"
    folder_path = "/Finance/Policy & Review"

    def make_document(object_id: str) -> Mock:
        document = Mock(spec=OdmaDocument)
        document.get_id.return_value = OdmaId(object_id)
        document.get_odma_class.return_value.get_qname.return_value = OdmaQName.from_string(
            "opendma:Document"
        )
        document.get_odma_class.return_value.get_properties.return_value = []
        element = Mock(spec=OdmaDataContentElement)
        element.get_content_type.return_value = "text/plain"
        element.get_file_name.return_value = f"{object_id}.txt"
        element.get_content.return_value.get_stream.return_value = BytesIO(object_id.encode())
        document.get_primary_content_element.return_value = element
        return document

    subfolder = Mock(spec=OdmaFolder)
    subfolder.get_containees.return_value = [make_document("nested")]
    subfolder.get_sub_folders.return_value = []
    folder = Mock(spec=OdmaFolder)
    folder.get_containees.return_value = []
    folder.get_sub_folders.return_value = [subfolder]
    session = Mock()
    session.get_object_by_path.side_effect = [make_document("by-path"), folder]
    reader = reader_class(
        endpoint="http://localhost/opendma",
        repository_id="repo",
        document_paths=[document_path],
        folder_paths=[folder_path],
        recursive=True,
        raise_on_error=True,
    )
    monkeypatch.setattr(reader, "_create_session", lambda: session)

    async def read_groups() -> list[Document]:
        return [document async for group in reader.aiter_data() for document in group]

    documents = asyncio.run(read_groups()) if asynchronous else reader.load_data()

    assert [doc.text for doc in documents] == ["by-path", "nested"]
    assert [doc.metadata["opendma_id"] for doc in documents] == ["by-path", "nested"]
    session.get_object.assert_not_called()
    assert session.get_object_by_path.call_args_list == [
        call(OdmaId("repo"), document_path, None),
        call(OdmaId("repo"), folder_path, None),
    ]
    session.close.assert_called_once_with()


class BinaryReader(BaseReader):
    def load_data(
        self,
        file: Path,
        extra_info: dict[str, Any] | None = None,
        **_: Any,
    ) -> list[Document]:
        return [
            Document(
                text=file.read_bytes().decode("utf-8"),
                metadata={
                    "reader": "binary",
                    "file_name": file.name,
                    "file_size": file.stat().st_size,
                    **(extra_info or {}),
                },
            )
        ]


class DefaultBinaryReader(BinaryReader):
    pass


class TrackingSession:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class SourceDocument:
    def __init__(self, index: int) -> None:
        self.index = index

    def get_id(self) -> str:
        return str(self.index)


class TestOpenDMAReader:
    """Test cases for pure OpenDMAReader behavior."""

    def test_init_requires_source_selector(self) -> None:
        with pytest.raises(ValueError, match="Must provide at least one"):
            OpenDMAReader(
                endpoint="http://localhost:8080/opendma",
                username="admin",
                password="admin",
                repository_id="sample-repo",
            )

    def test_init_with_query_without_language_raises(self) -> None:
        with pytest.raises(ValueError, match="query_language must be specified"):
            OpenDMAReader(
                endpoint="http://localhost:8080/opendma",
                username="admin",
                password="admin",
                repository_id="sample-repo",
                query="SELECT * FROM opendma:Document",
            )

    def test_init_normalizes_file_extractor_mime_types(self) -> None:
        extractor = BinaryReader()

        reader = OpenDMAReader(
            endpoint="http://localhost:8080/opendma",
            username="admin",
            password="admin",
            repository_id="sample-repo",
            document_ids=["document"],
            file_extractor_per_mimetype={" Application/PDF ; charset=binary ": extractor},
        )

        assert reader.file_extractor_per_mimetype == {"application/pdf": extractor}

    def test_content_suffix_prefers_file_name_extension(self) -> None:
        assert OpenDMAReader._content_suffix("application/pdf", "contract.custom") == ".custom"

    def test_content_suffix_falls_back_to_mime_type(self) -> None:
        assert OpenDMAReader._content_suffix("application/pdf", None) == ".pdf"

    def test_document_id_uses_repository_and_document_id(self) -> None:
        document_id = OpenDMAReader._document_id(
            {"repository_id": "sample-repo", "opendma_id": "hello-world-document"}
        )

        assert document_id == "opendma://sample-repo/hello-world-document"

    @pytest.mark.parametrize(
        "mime_type",
        [
            "text/plain",
            "text/custom",
            "application/json",
            "application/xml",
        ],
    )
    def test_is_text_mime_type_accepts_textual_types(self, mime_type: str) -> None:
        assert OpenDMAReader._is_text_mime_type(mime_type) is True

    def test_is_text_mime_type_rejects_binary_types(self) -> None:
        assert OpenDMAReader._is_text_mime_type("application/pdf") is False

    def test_has_file_extractor_uses_user_mapping(self) -> None:
        reader = OpenDMAReader(
            endpoint="http://localhost:8080/opendma",
            username="admin",
            password="admin",
            repository_id="sample-repo",
            document_ids=["document"],
            file_extractor_per_mimetype={"application/pdf": BinaryReader()},
        )

        assert reader._has_file_extractor("application/pdf") is True

    def test_get_file_extractor_lazily_instantiates_default(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(
            OpenDMAReader,
            "supported_mimetype_fn",
            staticmethod(lambda: {"application/pdf": DefaultBinaryReader}),
        )
        reader = OpenDMAReader(
            endpoint="http://localhost:8080/opendma",
            username="admin",
            password="admin",
            repository_id="sample-repo",
            document_ids=["document"],
        )

        extractor = reader._get_file_extractor("application/pdf")

        assert isinstance(extractor, DefaultBinaryReader)
        assert reader.file_extractor_per_mimetype["application/pdf"] is extractor

    def test_user_extractor_overrides_default(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(
            OpenDMAReader,
            "supported_mimetype_fn",
            staticmethod(lambda: {"application/pdf": DefaultBinaryReader}),
        )
        user_extractor = BinaryReader()
        reader = OpenDMAReader(
            endpoint="http://localhost:8080/opendma",
            username="admin",
            password="admin",
            repository_id="sample-repo",
            document_ids=["document"],
            file_extractor_per_mimetype={"application/pdf": user_extractor},
        )

        extractor = reader._get_file_extractor("application/pdf")

        assert extractor is user_extractor

    def test_documents_from_extractor_drops_file_metadata(self) -> None:
        reader = OpenDMAReader(
            endpoint="http://localhost:8080/opendma",
            username="admin",
            password="admin",
            repository_id="sample-repo",
            document_ids=["document"],
            file_extractor_per_mimetype={"application/pdf": BinaryReader()},
        )

        documents = reader._documents_from_extractor(
            b"binary text",
            "application/pdf",
            {"repository_id": "sample-repo", "opendma_id": "document"},
            "document.pdf",
        )

        assert documents[0].metadata["reader"] == "binary"
        assert "file_name" not in documents[0].metadata
        assert "file_size" not in documents[0].metadata

    def test_iter_data_streams_and_optionally_preserves_empty_groups(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        reader = OpenDMAReader(
            endpoint="http://localhost:8080/opendma",
            username="admin",
            password="admin",
            repository_id="sample-repo",
            document_ids=["document"],
        )
        session = TrackingSession()
        consumed: list[int] = []

        def iter_sources(_: Any) -> Any:
            for index in range(2):
                consumed.append(index)
                yield SourceDocument(index)

        monkeypatch.setattr(reader, "_create_session", lambda: session)
        monkeypatch.setattr(reader, "_iter_opendma_documents", iter_sources)
        monkeypatch.setattr(
            reader,
            "_transform_document",
            lambda source: [] if source.index == 0 else [Document(text="second")],
        )

        groups = reader.iter_data(include_empty=True)
        assert next(groups) == []
        assert consumed == [0]
        assert [document.text for document in next(groups)] == ["second"]
        groups.close()
        assert session.closed is True

    def test_aiter_data_preserves_groups_and_closes_session(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        reader = OpenDMAReader(
            endpoint="http://localhost:8080/opendma",
            username="admin",
            password="admin",
            repository_id="sample-repo",
            document_ids=["document"],
        )
        session = TrackingSession()
        monkeypatch.setattr(reader, "_create_session", lambda: session)
        monkeypatch.setattr(
            reader,
            "_iter_opendma_documents",
            lambda _: iter([SourceDocument(0), SourceDocument(1)]),
        )
        monkeypatch.setattr(
            reader,
            "_transform_document",
            lambda source: [] if source.index == 0 else [Document(text="second")],
        )

        async def collect() -> list[list[Document]]:
            return [group async for group in reader.aiter_data(include_empty=True)]

        groups = asyncio.run(collect())

        assert groups[0] == []
        assert [document.text for document in groups[1]] == ["second"]
        assert session.closed is True


class TestAlfrescoReader:
    """Test cases for pure AlfrescoReader behavior."""

    def test_init_accepts_valid_site_names(self) -> None:
        reader = AlfrescoReader(
            endpoint="http://localhost:7070/opendma/alf",
            username="admin",
            password="admin",
            sites=["swsdp", "engineering-site"],
        )

        assert reader.repository_id == "Alfresco"
        assert reader.query_language == "alfresco:afts"
        assert reader.sites == ["swsdp", "engineering-site"]

    def test_init_requires_source_selector(self) -> None:
        with pytest.raises(ValueError, match="Must provide at least one"):
            AlfrescoReader(
                endpoint="http://localhost:7070/opendma/alf",
                username="admin",
                password="admin",
            )

    @pytest.mark.parametrize("character", ['"', "*", "\\", ">", "<", "?", "/", ":", "|"])
    def test_init_rejects_site_names_with_forbidden_characters(self, character: str) -> None:
        with pytest.raises(ValueError, match="Alfresco site names cannot contain"):
            AlfrescoReader(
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
            AlfrescoReader(
                endpoint="http://localhost:7070/opendma/alf",
                username="admin",
                password="admin",
                sites=[site_name],
            )
