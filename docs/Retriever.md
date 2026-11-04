# OpenDMA Retriever

An OpenDMA Retriever performs a search in an ECM repository through
OpenDMA and converts the content and metadata into LlamaIndex
`NodeWithScore` objects.

Every returned `NodeWithScore` wraps a LlamaIndex node containing:

- text extracted from the repository document
- `metadata`: OpenDMA metadata, repository-specific metadata, and integration metadata

For a short project overview, see the project [README](../README.md).

Guided LlamaIndex application tutorials are documented in
[tutorials/README.md](tutorials/README.md).

## Installation

Install OpenDMA and te OpenDMA Retrievers for LlamaIndex from PyPI:

```bash
pip install llama-index-retrievers-opendma
```

## Basic Usage

Create an `OpenDMARetriever` with the OpenDMA REST endpoint, credentials,
repository ID, and query language.

The generic `OpenDMARetriever` passes the input string through unchanged as
the OpenDMA query. This keeps repository-specific query syntax explicit.

```python
from llama_index.retrievers.opendma import OpenDMARetriever

retriever = OpenDMARetriever(
    endpoint="http://localhost:8080/opendma",
    username="admin",
    password="admin",
    repository_id="Alfresco",
    query_language="alfresco:cmis",
)

nodes = retriever.retrieve("SELECT * FROM cmis:document")
```

Retrievers use the same [content-state](./Reader.md#content-states)
options as readers:

```python
retriever = OpenDMARetriever(
    ...,
    query_language="opendma:sfts",
    include_no_content=True,
    include_unhandled_content=True,
)
```

Use `similarity_top_k` to limit how many LlamaIndex `NodeWithScore`
objects are returned:

```python
retriever = OpenDMARetriever(
    ...,
    query_language="opendma:sfts",
    similarity_top_k=5,
)
```

The limit applies after LlamaIndex transformations have converted documents
into nodes. If transformations split a repository document into several nodes,
each node counts as one returned LlamaIndex `NodeWithScore`. Once the limit is
reached, the retriever stops consuming additional OpenDMA search results.

## Options

Required constructor arguments:

- `endpoint`: OpenDMA REST service endpoint
- `username`: username for authentication
- `password`: password for authentication
- `repository_id`: ID of the OpenDMA repository

Optional arguments:

- `query_language`: defaults to `None` for platform-specific query construction.
  Set a language to pass the input query through unchanged. The generic
  `OpenDMARetriever` requires an explicit language when retrieving.
- `include_no_content`: include documents without content as empty documents
- `include_unhandled_content`: include documents with unsupported MIME types as
  empty documents
- `file_extractor_per_mimetype`: MIME-type mapped LlamaIndex readers for binary
  content
- `transformations`: LlamaIndex transformations used to turn documents into
  nodes
- `similarity_top_k`: maximum number of LlamaIndex `NodeWithScore` objects to
  return
- `match_mode`: `MatchMode.ANY` (default), `MatchMode.ALL`, or
  `MatchMode.PHRASE`; applies to the specialized full-text retrievers only
- `raise_on_error`: raise exceptions while retrieving or transforming individual
  documents instead of continuing
- `metadata_fn`: optional callable for adding custom metadata
- `callback_manager`: optional LlamaIndex callback manager
- `verbose`: enable verbose retriever output

## Query Languages

With `query_language=None` (the default), specialized retrievers construct a
full-text query using their fixed platform language. The generic
`OpenDMARetriever` cannot construct queries and raises `NotImplementedError`
on retrieval unless an explicit language is configured.

Setting `query_language` selects raw-query mode on every retriever, including
specialized ones. The query is passed through unchanged using that language;
`match_mode` and generated query restrictions such as Alfresco `sites` are not
applied. Include any restrictions directly in the raw query.

Existing callers that explicitly set the platform's language while supplying
plain search text should remove that argument to retain query construction.

## Matching Modes

All specialized retrievers accept a `MatchMode` enum for generated queries
(`query_language=None`):

```python
from llama_index.retrievers.opendma import AlfrescoRetriever, MatchMode

retriever = AlfrescoRetriever(
    endpoint="http://localhost:7070/opendma/alf",
    username="admin",
    password="admin",
    sites=["swsdp"],
    match_mode=MatchMode.PHRASE,
)
nodes = retriever.retrieve("website design")
```

- `ANY`: match at least one input term.
- `ALL`: match all input terms, regardless of order.
- `PHRASE`: search for the input as an ordered phrase using the repository's
  full-text search engine.

Tokenization, case handling, and stopword behavior depend on the repository.
Phrase matching for Alfresco targets Alfresco Search Enterprise.
Documentum phrase searches reject input containing double quotes
because an escape syntax for embedded quotes is not supported by this integration.
Pass the phrase without surrounding quotes; the retriever adds them.
OnBase removes single and double quotes from the input before building the query.
For `ANY` and `ALL`, each keyword is enclosed in double quotes before joining
with the selected operator. For `PHRASE`, the entire input is quoted.
For example, `research OR development` in `ALL` mode becomes
`"research" AND "OR" AND "development"`. Apostrophes are removed as well:
`owner's` becomes `owners`. Input that is empty after filtering is rejected.

In raw-query mode, every retriever ignores `match_mode` and passes the query
through unchanged. The retriever preserves repository result order and does not
independently rerank the returned nodes. Changing the matching mode can change
the repository's relevance scores and result ordering in generated mode.
Returned `NodeWithScore` objects continue to have `score=None`.

The default for Alfresco is now `MatchMode.ANY`, replacing the previous
whole-input quoted query. Set `MatchMode.PHRASE` to retain that query behavior.
The other specialized retrievers continue to default to OR-connected terms.

## AlfrescoRetriever

`AlfrescoRetriever` is a convenience retriever for Alfresco repositories exposed
through OpenDMA. It turns the input string into an Alfresco AFTS full-text query
while respecting escaping rules for special characters.

```python
from llama_index.retrievers.opendma import AlfrescoRetriever

retriever = AlfrescoRetriever(
    endpoint="http://localhost:7070/opendma/alf",
    username="admin",
    password="admin",
    sites=["swsdp"],
)

nodes = retriever.retrieve("website design")
```

When `query_language=None` and `sites` is set, the generated AFTS query is
restricted to the matching Alfresco site short names. In raw-query mode, include
any site restriction directly in the query.

`AlfrescoRetriever` supports the same options as `OpenDMARetriever`, with these
defaults and additions:

- `repository_id="Alfresco"`
- Generated query language: `alfresco:afts` when `query_language=None`
- `sites`: optional Alfresco site short names used to restrict generated queries

## FileNetP8Retriever

`FileNetP8Retriever` is a convenience retriever for FileNet P8 repositories
exposed through OpenDMA. It turns the input string into a valid FileNet P8
Content Based Retrieval (CBR) query while respecting escaping rules for
special characters.

```python
from llama_index.retrievers.opendma import FileNetP8Retriever

retriever = FileNetP8Retriever(
    endpoint="http://localhost:8080/opendma/filenet",
    username="admin",
    password="admin",
    repository_id="FileNetP8",
)

nodes = retriever.retrieve("contract invoice")
```

`FileNetP8Retriever` supports the same options as `OpenDMARetriever`, with this
default:

- Generated query language: `filenetp8:sql` when `query_language=None`

## DocumentumRetriever

`DocumentumRetriever` is a convenience retriever for Documentum repositories
exposed through OpenDMA. It turns the input string into a valid Documentum
Full-Text Search query while respecting escaping rules for special characters.

```python
from llama_index.retrievers.opendma import DocumentumRetriever

retriever = DocumentumRetriever(
    endpoint="http://localhost:8080/opendma/documentum",
    username="admin",
    password="admin",
    repository_id="Documentum",
)

nodes = retriever.retrieve("contract invoice")
```

`DocumentumRetriever` supports the same options as `OpenDMARetriever`, with this
default:

- Generated query language: `dctm:dql` when `query_language=None`

## OnBaseRetriever

`OnBaseRetriever` is a convenience retriever for OnBase repositories exposed
through OpenDMA. It turns the input string into a valid OnBase Full-Text
Search query while respecting escaping rules for special characters.

```python
from llama_index.retrievers.opendma import OnBaseRetriever

retriever = OnBaseRetriever(
    endpoint="http://localhost:8080/opendma/onbase",
    username="admin",
    password="admin",
    repository_id="OnBase",
)

nodes = retriever.retrieve("contract invoice")
```

`OnBaseRetriever` supports the same options as `OpenDMARetriever`, with this
default:

- Generated query language: `onbase:DocumentQuery` when `query_language=None`

## Examples

Runnable examples are documented in [examples/README.md](examples/README.md).

## Development

Contributor setup, test, build, and release commands are documented in
[Development.md](Development.md).
