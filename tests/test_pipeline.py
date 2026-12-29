"""Integration tests for the DataPilot-AI pipeline."""

from pathlib import Path
from src.workflows.pipeline import run_pipeline


def test_full_pipeline_local_mode(tmp_path: Path) -> None:
    out_dir = tmp_path / "outputs"
    ctx = run_pipeline(
        dataset_path="datasets/sample_churn_revenue.csv",
        target_col="churn",
        mode="local",
        output_dir=str(out_dir),
    )

    assert ctx.quality_report is not None
    assert ctx.analysis_report is not None
    assert ctx.ml_report is not None
    assert ctx.research_report is not None
    assert ctx.final_report is not None

    for metric_val in ctx.ml_report.metrics.values():
        assert 0.0 <= metric_val <= 1.0

    assert (out_dir / "datapilot_report.md").exists()
    assert (out_dir / "datapilot_report.json").exists()
