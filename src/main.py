"""CLI entry point for DataPilot-AI."""

import argparse
import logging
import sys
from pathlib import Path
from dotenv import load_dotenv

# Ensure project root is on sys.path when invoked as `python src/main.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.workflows.pipeline import run_pipeline  # noqa: E402


def main() -> None:
    load_dotenv()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    parser = argparse.ArgumentParser(description="DataPilot-AI Multi-Agent Data Science Assistant")
    parser.add_argument(
        "--dataset",
        default="datasets/sample_churn_revenue.csv",
        help="Path to the input CSV dataset.",
    )
    parser.add_argument(
        "--target",
        default="churn",
        help="Target column name for analysis and ML modeling.",
    )
    parser.add_argument(
        "--mode",
        choices=["local", "gcp"],
        default="local",
        help="Execution mode: local (pandas/scikit-learn) or gcp (BigQuery/BQML).",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Directory to write Markdown and JSON reports.",
    )
    args = parser.parse_args()

    ctx = run_pipeline(
        dataset_path=args.dataset,
        target_col=args.target,
        mode=args.mode,
        output_dir=args.output_dir,
    )

    q_score = ctx.quality_report.quality_score if ctx.quality_report else 0.0
    ml = ctx.ml_report
    f1 = ml.metrics.get("f1", 0.0) if ml else 0.0
    roc_auc = ml.metrics.get("roc_auc", 0.0) if ml else 0.0
    rev_risk = ml.revenue_at_risk if ml else 0.0
    report_path = Path(args.output_dir) / "datapilot_report.md"

    print("\n=== DataPilot-AI Summary ===")
    print(f"Data Quality Score : {q_score}/100")
    print(f"Best Model         : {ml.model_type if ml else 'N/A'}")
    print(f"F1 / ROC-AUC       : {f1:.4f} / {roc_auc:.4f}")
    print(f"Revenue at Risk    : ${rev_risk:,.2f}/month")
    print(f"Report Path        : {report_path}")


if __name__ == "__main__":
    main()
