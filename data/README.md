# Data Layout

Large corpus files are local and Git ignored.

```text
data/raw/enterprise_rag/
  release_v1.0.0/     downloaded EnterpriseRAG release archives
  mini_corpus_v0/     extracted local source documents
```

Tracked configs record corpus selection and output paths. Generated manifests,
chunks, indexes, and run artifacts belong under ignored `outputs/` or
`indexes/` directories.
