"""Unit tests for Data Quality Agent and local data tools."""

from pathlib import Path
import pandas as pd
from src.agents.data_quality_agent import DataQualityAgent, clean_dataframe, compute_quality_score
from src.tools.schema_validator import PipelineContext, QualityReport


def test_missing_and_duplicate_detection_and_cleaning(tmp_path: Path) -> None:
    csv_path = tmp_path / "tiny.csv"
    df = pd.DataFrame(
        {
            "id": [1, 1, 2, 3],
            "val": [10.0, 10.0, None, 30.0],
            "cat": ["A", "A", "B", None],
            "churn": [0, 0, 1, 0],
        }
    )
    df.to_csv(csv_path, index=False)

    ctx = PipelineContext(dataset_path=str(csv_path), target_column="churn")
    ctx = DataQualityAgent().run(ctx)

    assert ctx.quality_report is not None
    assert ctx.quality_report.duplicate_rows == 1
    assert ctx.quality_report.missing_values == {"val": 1, "cat": 1}
    assert 0.0 <= ctx.quality_report.quality_score <= 100.0
    assert ctx.cleaned_df is not None
    assert len(ctx.cleaned_df) == 3
    assert int(ctx.cleaned_df.isna().sum().sum()) == 0


def test_quality_score_bounds() -> None:
    empty_report = QualityReport(row_count=0, column_count=0, columns=[])
    assert compute_quality_score(empty_report) == 0.0

    clean_df = clean_dataframe(pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]}))
    assert len(clean_df) == 3
