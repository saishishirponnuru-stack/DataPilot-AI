"""Report Agent for generating Markdown and JSON artifacts."""

import json
from pathlib import Path
from src.tools.schema_validator import FinalReport, PipelineContext


class ReportAgent:
    """Compiles all agent outputs into Markdown and JSON reports."""

    name = "ReportAgent"

    def run(self, ctx: PipelineContext) -> PipelineContext:
        q = ctx.quality_report
        a = ctx.analysis_report
        ml = ctx.ml_report
        r = ctx.research_report

        quality_score = q.quality_score if q else 0.0
        best_model = ml.model_type if ml else "N/A"
        f1 = ml.metrics.get("f1", 0.0) if ml else 0.0
        roc_auc = ml.metrics.get("roc_auc", 0.0) if ml else 0.0
        rev_risk = ml.revenue_at_risk if ml else 0.0

        exec_summary = (
            f"DataPilot-AI evaluated {q.row_count if q else 0} rows across {q.column_count if q else 0} columns "
            f"(Quality Score: {quality_score}/100). Best model: {best_model} "
            f"(F1={f1:.4f}, ROC-AUC={roc_auc:.4f}), with ${rev_risk:,.2f} monthly revenue at risk."
        )

        key_findings = []
        if q:
            key_findings.extend(q.issues_found)
        if a:
            key_findings.extend(a.summary_insights)
        if r:
            key_findings.extend(r.hypotheses)

        recommendations = r.recommended_actions if r else []

        md_lines = [
            "# DataPilot-AI Executive Report",
            "",
            "## Executive Summary",
            exec_summary,
            "",
            "## Data Quality",
            f"- **Quality Score**: {quality_score}/100",
            f"- **Rows / Columns**: {q.row_count if q else 0} / {q.column_count if q else 0}",
            f"- **Duplicate Rows**: {q.duplicate_rows if q else 0}",
            "",
            "## Model Performance",
            f"- **Execution Mode**: {ml.execution_mode if ml else ctx.execution_mode}",
            f"- **Best Model**: {best_model}",
            f"- **F1 Score**: {f1:.4f}",
            f"- **ROC-AUC**: {roc_auc:.4f}",
            f"- **Monthly Revenue at Risk (Test Set)**: ${rev_risk:,.2f}",
            "",
            "## Key Findings",
            *[f"- {item}" for item in key_findings],
            "",
            "## Recommendations",
            *[f"- {rec}" for rec in recommendations],
            "",
        ]
        md_content = "\n".join(md_lines)

        ctx.final_report = FinalReport(
            executive_summary=exec_summary,
            key_findings=key_findings,
            recommendations=recommendations,
            markdown_report=md_content,
        )

        out_dir = Path(ctx.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "datapilot_report.md").write_text(md_content, encoding="utf-8")
        (out_dir / "datapilot_report.json").write_text(
            json.dumps(ctx.model_dump(), indent=2, default=str), encoding="utf-8"
        )
        return ctx
