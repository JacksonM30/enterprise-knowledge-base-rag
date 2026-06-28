# Embedding Input and Passage Text

## Why Not Modify `Passage.text` Directly?

`Passage.text` represents the real chunk content extracted from the source
document. By contrast, `title + chunk_text` is an input format created for a
particular embedding model.

These values have different meanings and should remain separate.

Directly replacing `Passage.text` with `title + chunk_text` would cause several
problems:

- retrieval results and citations would contain the artificially prepended
  title;
- `source_start_char` and `source_end_char` would no longer describe the
  complete value of `Passage.text`;
- reranking, answer generation, and APIs would be forced to consume the
  embedding-specific representation;
- BM25 could accidentally start indexing titles as well;
- changing the embedding template later would make it unclear which value is
  the original source chunk.

The intended data flow is:

```text
Passage.text (original chunk body)
        |
        +-- BM25 / citation / answer generation
        |
        +-- embedding input renderer
                |
                +-- title + "\n\n" + chunk text
                        |
                        +-- embedding model / Chroma vector index

Chroma result chunk_id
        |
        +-- ChunkStore lookup
                |
                +-- original Passage.text for retrieval and citation
```

The embedding input renderer is therefore a small formatting boundary. It
creates the text sent to the embedding model without mutating the underlying
`Passage`.

This means Chroma's returned `document` is intentionally not treated as the
answer context. That `document` is search text: it may include a title or other
future embedding-only context that helps vector similarity, but it is not the
authoritative source chunk. Retrieval should use the Chroma result ID, load the
original `Passage` from ChunkStore, and let the downstream stage render the
format it needs.

The implemented public contract is:

```python
TITLE_CHUNK_TEXT_V1 = "title_chunk_text_v1"

render_document_embedding_input(
    passage,
    template_id=TITLE_CHUNK_TEXT_V1,
)
```

It strips title whitespace only. The chunk body is preserved exactly, and an
empty title returns the original body unchanged. Query text does not use this
document renderer.

This preserves two useful guarantees:

1. `Passage.text` remains faithful to the persisted chunk and source offsets.
2. The embedding template can be versioned, tested, and changed independently
   of retrieval DTOs, citations, and stored chunk artifacts.

`chunks.jsonl` is the authoritative content artifact. Chroma stores the vector
index and returns chunk IDs; it is not required to persist enough metadata to
reconstruct the complete Passage. A read-only ChunkStore performs that lookup
and can later support `/sources/{chunk_id}`.

Generation will need a separate context renderer. It can include the title
again, but as explicit context rather than as part of the raw chunk body, for
example:

```text
Chunk ID: ...
Title: ...
Text:
...
```

This is not duplicate work. The embedding renderer answers "what text should
the vector model see?", while the generation renderer answers "what structured
context should the LLM see?". Keeping both derived from the original Passage
prevents the Chroma index from becoming the source of truth.

An alternative would be to add a separate indexed-text field to `Passage`.
However, that still requires distinguishing original text from
embedding-specific text and would couple the generic retrieval DTO to one
indexing strategy. Keeping the transformation in a renderer makes that
boundary explicit.
