# Data Layout

Large corpus files are local and Git ignored.

```text
data/raw/enterprise_rag/
  release_v1.0.0/     verified release archives and questions asset
  mini_corpus_v0/     extracted local source documents
  formal_v1/          all 5,189 unchanged Confluence source documents
```

Tracked configs record corpus selection and output paths. Generated manifests,
chunks, indexes, and run artifacts belong under ignored `outputs/` or
`indexes/` directories.

`configs/enterprise_rag_release_v1.json` pins release asset URLs, byte sizes,
SHA256 digests, and expected record counts. Materialize or verify the local
release with:

```bash
conda run -n LLM python -m enterprise_rag.runners.pin_enterprise_rag_dataset
```

Build the formal raw corpus and deterministic manifest with:

```bash
conda run -n LLM python -m enterprise_rag.runners.build_enterprise_rag_formal_corpus
```

Build and audit formal Chunking V1 with:

```bash
conda run -n LLM python -m enterprise_rag.runners.build_enterprise_rag_formal_chunks
```
