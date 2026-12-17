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

nodes = retriever.retrieve(
    "SELECT * FROM cmis:document",
    chunk_query="contract",
)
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

## Authentication

`OpenDMARetriever` and the Alfresco, FileNet P8, Documentum, and OnBase retrievers
accept `access_token` or `token_provider`. Omit `username` and `password` when
using OAuth. The retriever passes the selected option to its reader for both
`retrieve()` and `aretrieve()`.

```python
import os

from llama_index.retrievers.opendma import AlfrescoRetriever

retriever = AlfrescoRetriever(
    endpoint="https://ecm.example.com/opendma",
    access_token=os.environ["OPENDMA_ACCESS_TOKEN"],
)
nodes = retriever.retrieve("website design")
```

For automatic renewal, replace `access_token` with
`token_provider=provide_token`, where `provide_token` is a synchronous callable.
See [reader authentication](Reader.md#authentication) for the provider signature,
renewal behavior, and an example. During async retrieval the provider runs in a
worker thread.

## Audit Correlation ID

All OpenDMA retrievers accept a constructor default `correlation_id`.
Override it for one call with `retrieve(..., correlation_id=...)` or
`aretrieve(..., correlation_id=...)`.

```python
retriever = AlfrescoRetriever(
    endpoint="https://ecm.example.com/opendma",
    correlation_id="job/default",
)
nodes = retriever.retrieve("contract renewal", correlation_id="chat/turn-42")
```

The per-call ID takes precedence over the constructor default, which takes
precedence over a surrounding `opendma.remote.audit_correlation_id()` scope.
The reader uses the selected ID for discovery, search, and content downloads.

## Options

Required constructor arguments:

- `endpoint`: OpenDMA REST service endpoint
- `repository_id`: ID of the OpenDMA repository

Optional arguments:

- `username`, `password`: Basic authentication credentials. Omit for OAuth.
- `access_token`: OAuth 2.0 access token for the OpenDMA service.
- `token_provider`: Synchronous callable returning an access token.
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
- `similarity_top_k`: positive maximum number of LlamaIndex `NodeWithScore`
  objects to return; defaults to `5`
- `match_mode`: `MatchMode.ANY` (default), `MatchMode.ALL`, or
  `MatchMode.PHRASE`; applies to the specialized full-text retrievers only
- `chunk_filter`: `ChunkFilter.ANY` (default), `ChunkFilter.ALL`,
  `ChunkFilter.PHRASE`, or `ChunkFilter.NONE`
- `chunk_ranking`: `ChunkRanking.NONE` (default) or `ChunkRanking.BM25`
- `ranking_batch_size`: number of OpenDMA documents included in each ranking
  batch; defaults to `20` and must be positive when ranking is enabled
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

Raw query syntax cannot be used reliably for chunk filtering or ranking. Pass a
separate `chunk_query` to `retrieve` or `aretrieve` when either is enabled. No
`chunk_query` is required when both `chunk_filter=ChunkFilter.NONE` and
`chunk_ranking=ChunkRanking.NONE`.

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
through unchanged. Changing the matching mode can change the repository's
relevance scores and result ordering in generated mode.

The default for Alfresco is now `MatchMode.ANY`, replacing the previous
whole-input quoted query. Set `MatchMode.PHRASE` to retain that query behavior.
The other specialized retrievers continue to default to OR-connected terms.

## Chunk Filtering and Ranking

Repository searches rank complete ECM documents. LlamaIndex transformations can
split each result into several nodes, so a matching repository document can
produce nodes that do not contain the search terms. Chunk filtering is therefore
configured independently from `match_mode`:

```python
from llama_index.retrievers.opendma import (
    AlfrescoRetriever,
    ChunkFilter,
    ChunkRanking,
    MatchMode,
)

retriever = AlfrescoRetriever(
    endpoint="http://localhost:7070/opendma/alf",
    username="admin",
    password="admin",
    match_mode=MatchMode.ALL,
    chunk_filter=ChunkFilter.ANY,
    chunk_ranking=ChunkRanking.BM25,
    ranking_batch_size=20,
    similarity_top_k=5,
)

nodes = retriever.retrieve("website localisation")
```

Filtering uses Unicode case-folded word tokens from each node's content:

- `ANY`: retain nodes containing at least one query token
- `ALL`: retain nodes containing every query token, regardless of order
- `PHRASE`: retain nodes containing all query tokens consecutively and in order
- `NONE`: retain every transformed node

Filtering does not implement stemming, synonyms, fuzzy matching, or the
repository's language analyzer. It can therefore remove a node originating from
a repository result that matched through those features or through metadata.

Without ranking, the retriever preserves repository document order and node
order. BM25 ranking collects nodes from `ranking_batch_size` OpenDMA documents,
filters them, and ranks the surviving nodes within that batch. If fewer than
`similarity_top_k` nodes have been selected, retrieval continues with another
batch. Scores are not compared across batches, and returned `NodeWithScore`
objects have `score=None`. Empty, unsupported, and failed OpenDMA documents still
count toward the document batch size.

For a raw repository query, supply separate text for post-processing:

```python
nodes = retriever.retrieve(
    "SELECT * FROM cmis:document",
    chunk_query="website localisation",
)
```

Query engines can carry the separate text in an `OpenDMAQueryBundle`:

```python
from llama_index.retrievers.opendma import OpenDMAQueryBundle

response = query_engine.query(
    OpenDMAQueryBundle(
        query_str="SELECT * FROM cmis:document",
        chunk_query="website localisation",
    )
)
```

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
