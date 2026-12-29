"""Research Agent for synthesizing hypotheses and recommendations."""

import json
import os
from src.tools.schema_validator import PipelineContext, ResearchReport


class ResearchAgent:
    """Synthesizes grounded business risks and recommendations from pipeline reports."""

    name = "ResearchAgent"

    def run(self, ctx: PipelineContext) -> PipelineContext:
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if api_key:
            try:
                return self._run_gemini(ctx, api_key)
            except Exception as exc:
                report = self._run_deterministic(ctx)
                if report.research_report:
                    report.research_report.domain_context += f" (Gemini fallback: {exc})"
                return report
        return self._run_deterministic(ctx)

    def _run_gemini(self, ctx: PipelineContext, api_key: str) -> PipelineContext:
        from google import genai

        client = genai.Client(api_key=api_key)
        payload = {
            "quality": ctx.quality_report.model_dump() if ctx.quality_report else {},
            "analysis": ctx.analysis_report.model_dump() if ctx.analysis_report else {},
            "ml": ctx.ml_report.model_dump() if ctx.ml_report else {},
        }
        prompt = (
            "You are a senior data scientist. Based ONLY on the JSON metrics below, "
            "provide a concise domain_context (1-2 sentences), 3 grounded hypotheses, and "
            "3 actionable recommendations. Cite exact numbers from the JSON. "
            "Return valid JSON with keys: domain_context, hypotheses, recommended_actions.\n\n"
            f"{json.dumps(payload, default=str)}"
        )
        response = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
        text = (response.text or "").strip().strip("`").removeprefix("json").strip()
        data = json.loads(text)
        ctx.research_report = ResearchReport(
            domain_context=data.get("domain_context", ""),
            hypotheses=data.get("hypotheses", []),
            recommended_actions=data.get("recommended_actions", []),
        )
        return ctx

    def _run_deterministic(self, ctx: PipelineContext) -> PipelineContext:
        q = ctx.quality_report
        a = ctx.analysis_report
        ml = ctx.ml_report

        quality_score = q.quality_score if q else 0.0
        best_model = ml.model_type if ml else "N/A"
        f1 = ml.metrics.get("f1", 0.0) if ml else 0.0
        roc_auc = ml.metrics.get("roc_auc", 0.0) if ml else 0.0
        rev_risk = ml.revenue_at_risk if ml else 0.0

        hypotheses = [
            f"Data quality score is {quality_score}/100; imputing missing values and deduplicating stabilized downstream modeling.",
            f"{best_model} achieved F1={f1:.4f} and ROC-AUC={roc_auc:.4f}, indicating measurable signal in customer attributes.",
        ]
        if a and a.correlations:
            top_feat, top_val = next(iter(a.correlations.items()))
            hypotheses.append(
                f"'{top_feat}' shows the strongest linear correlation ({top_val:+.4f}) with '{ctx.target_column}'."
            )

        actions = [
            f"Prioritize retention outreach for high-risk segments; estimated test-set revenue at risk is ${rev_risk:,.2f}/month.",
            "Monitor data ingestion pipelines for missing values and numeric outliers flagged by DataQualityAgent.",
            "Deploy the top-performing model behind a scheduled scoring job and track F1/ROC-AUC drift.",
        ]

        ctx.research_report = ResearchReport(
            domain_context="Deterministic synthesis grounded in PipelineContext metrics (offline mode).",
            hypotheses=hypotheses,
            recommended_actions=actions,
        )
        return ctx
