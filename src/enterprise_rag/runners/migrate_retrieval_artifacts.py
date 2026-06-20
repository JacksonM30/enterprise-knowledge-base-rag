"""Migrate the mini BM25 and Dense retrieval artifacts to schema v1."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from enterprise_rag.evaluation.comparison import compare_retrieval_runs
from enterprise_rag.evaluation.migration import migrate_retrieval_run
from enterprise_rag.runners.artifacts import PROJECT_ROOT, resolve_path


DEFAULT_BASELINE_SOURCE_DIR = (
    PROJECT_ROOT / "outputs/enterprise_rag/retrieval/bm25_v0"
)
DEFAULT_CANDIDATE_SOURCE_DIR = (
    PROJECT_ROOT
    / "outputs/enterprise_rag/retrieval/dense_text_embedding_v4_d1024_v0"
)
DEFAULT_BASELINE_OUTPUT_DIR = (
    PROJECT_ROOT / "outputs/enterprise_rag/retrieval/bm25_v1"
)
DEFAULT_CANDIDATE_OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs/enterprise_rag/retrieval/dense_text_embedding_v4_d1024_v1"
)


def migrate_retrieval_pair(
    *,
    baseline_source_dir: Path,
    candidate_source_dir: Path,
    baseline_output_dir: Path,
    candidate_output_dir: Path,
) -> Path:
    """Migrate two runs and recreate their comparison under schema v1."""
    baseline_results, baseline_summary = migrate_retrieval_run(
        source_dir=baseline_source_dir,
        output_dir=baseline_output_dir,
    )
    candidate_results, candidate_summary = migrate_retrieval_run(
        source_dir=candidate_source_dir,
        output_dir=candidate_output_dir,
    )
    comparison_path = candidate_output_dir / "comparison_vs_bm25.json"
    compare_retrieval_runs(
        baseline_results_path=baseline_results,
        candidate_results_path=candidate_results,
        baseline_summary_path=baseline_summary,
        candidate_summary_path=candidate_summary,
        output_path=comparison_path,
    )
    return comparison_path


def _main() -> None:
    parser = argparse.ArgumentParser(
        description="Migrate existing BM25/Dense retrieval artifacts to schema v1."
    )
    parser.add_argument(
        "--baseline-source-dir",
        type=Path,
        default=DEFAULT_BASELINE_SOURCE_DIR,
    )
    parser.add_argument(
        "--candidate-source-dir",
        type=Path,
        default=DEFAULT_CANDIDATE_SOURCE_DIR,
    )
    parser.add_argument(
        "--baseline-output-dir",
        type=Path,
        default=DEFAULT_BASELINE_OUTPUT_DIR,
    )
    parser.add_argument(
        "--candidate-output-dir",
        type=Path,
        default=DEFAULT_CANDIDATE_OUTPUT_DIR,
    )
    args = parser.parse_args()
    comparison_path = migrate_retrieval_pair(
        baseline_source_dir=resolve_path(args.baseline_source_dir),
        candidate_source_dir=resolve_path(args.candidate_source_dir),
        baseline_output_dir=resolve_path(args.baseline_output_dir),
        candidate_output_dir=resolve_path(args.candidate_output_dir),
    )
    print(json.dumps({"comparison_path": str(comparison_path)}, indent=2))


if __name__ == "__main__":
    _main()
