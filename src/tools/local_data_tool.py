"""Local data profiling and quality inspection tools using pandas."""

from pathlib import Path
from typing import Any
import pandas as pd


def load_csv(file_path: str | Path) -> pd.DataFrame:
    """Load a CSV file into a pandas DataFrame.

    Raises:
        FileNotFoundError: If the CSV path does not exist.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    return pd.read_csv(path)


def compute_column_stats(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Compute JSON-serializable summary statistics for each column."""
    stats: dict[str, dict[str, Any]] = {}
    for col in df.columns:
        series = df[col]
        col_info: dict[str, Any] = {
            "dtype": str(series.dtype),
            "non_null": int(series.notna().sum()),
            "null_count": int(series.isna().sum()),
            "unique_count": int(series.nunique(dropna=True)),
        }
        if pd.api.types.is_numeric_dtype(series):
            clean = series.dropna()
            if not clean.empty:
                col_info.update(
                    {
                        "mean": round(float(clean.mean()), 4),
                        "std": round(float(clean.std()), 4) if len(clean) > 1 else 0.0,
                        "min": round(float(clean.min()), 4),
                        "median": round(float(clean.median()), 4),
                        "max": round(float(clean.max()), 4),
                    }
                )
        else:
            top_values = series.dropna().value_counts().head(5).to_dict()
            col_info["top_values"] = {str(k): int(v) for k, v in top_values.items()}
        stats[str(col)] = col_info
    return stats


def detect_missing_values(df: pd.DataFrame) -> dict[str, int]:
    """Return a mapping of columns with missing values to their null counts."""
    nulls = df.isna().sum()
    return {str(col): int(count) for col, count in nulls.items() if count > 0}


def detect_duplicate_rows(df: pd.DataFrame) -> int:
    """Return the number of exact duplicate rows in the DataFrame."""
    return int(df.duplicated().sum())


def detect_constant_columns(df: pd.DataFrame) -> list[str]:
    """Return column names that have 1 or fewer unique non-null values."""
    return [str(col) for col in df.columns if df[col].nunique(dropna=True) <= 1]


def detect_iqr_outliers(
    df: pd.DataFrame, multiplier: float = 1.5, max_samples: int = 5
) -> list[dict[str, Any]]:
    """Detect numeric outliers using the Interquartile Range (IQR) method."""
    outlier_reports: list[dict[str, Any]] = []
    numeric_cols = df.select_dtypes(include=["number"]).columns

    for col in numeric_cols:
        clean = df[col].dropna()
        if clean.empty or clean.nunique() <= 2:
            # Skip empty or binary indicator columns (e.g. 0/1 target)
            continue

        q1 = float(clean.quantile(0.25))
        q3 = float(clean.quantile(0.75))
        iqr = q3 - q1
        if iqr == 0:
            continue

        lower = q1 - multiplier * iqr
        upper = q3 + multiplier * iqr
        mask = (clean < lower) | (clean > upper)
        outlier_vals = clean[mask]

        if not outlier_vals.empty:
            outlier_reports.append(
                {
                    "column": str(col),
                    "outlier_count": int(outlier_vals.count()),
                    "lower_bound": round(lower, 4),
                    "upper_bound": round(upper, 4),
                    "sample_outliers": [
                        round(float(v), 4) for v in outlier_vals.head(max_samples).tolist()
                    ],
                }
            )
    return outlier_reports


def profile_csv(file_path: str | Path) -> dict[str, Any]:
    """Run full local data quality profiling and return a QualityReport-compatible dict."""
    df = load_csv(file_path)
    missing = detect_missing_values(df)
    duplicates = detect_duplicate_rows(df)
    constants = detect_constant_columns(df)
    outliers = detect_iqr_outliers(df)
    stats = compute_column_stats(df)

    issues: list[str] = []
    if missing:
        issues.append(f"Missing values detected in {len(missing)} column(s): {list(missing.keys())}")
    if duplicates > 0:
        issues.append(f"Found {duplicates} exact duplicate row(s).")
    if constants:
        issues.append(f"Constant column(s) detected: {constants}")
    if outliers:
        outlier_cols = [o["column"] for o in outliers]
        issues.append(f"IQR outliers detected in {len(outlier_cols)} column(s): {outlier_cols}")

    return {
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "columns": [str(c) for c in df.columns],
        "missing_values": missing,
        "duplicate_rows": duplicates,
        "constant_columns": constants,
        "outliers": outliers,
        "column_stats": stats,
        "issues_found": issues,
        "passed": len(issues) == 0,
    }
