# Building DataPilot-AI: A Dual-Mode Multi-Agent Data Science Assistant for Code Vipassana Season 17

*By P. Sai Shishir (`saishishirponnuru-stack`, ANITS Visakhapatnam)*

## What Skill-Ville Season 17 Taught About Agentic Data Science

Google Code Vipassana Season 17 (Skill-Ville) highlighted a core shift in how we build AI systems: instead of asking a single monolithic prompt to "analyze this dataset," we can package domain workflows into **Agent Skills** backed by deterministic tools, cloud data warehouses like **BigQuery**, and **Gemini** for reasoning.

However, in real-world engineering, two problems immediately surface when moving from a lab notebook to a reusable tool:
1. **Cloud coupling**: If a pipeline hardcodes `GCP_PROJECT_ID` and BigQuery tables, contributors cannot test or iterate locally without active cloud credentials.
2. **Unstructured handoffs**: Passing raw text blobs between prompts leads to metric drift, hallucinated numbers, and silent target leakage.

That is why I built **DataPilot-AI**—a 5-agent data science assistant with a typed `PipelineContext` and dual **local** (`pandas` / `scikit-learn`) + **GCP** (`BigQuery` / `BigQuery ML` / `Gemini`) execution.

---

## Why 5 Specialized Agents Instead of a Single-Prompt Wrapper?

A single-prompt wrapper mixes data cleaning, exploratory analysis, model training, and executive storytelling into one fragile context window. In **DataPilot-AI**, each responsibility is isolated:

1. **DataQualityAgent**: Profiles the raw CSV, detects missing values, exact duplicates, constant columns, and IQR-based numeric outliers, computes a 0–100 quality score, and applies safe median/mode imputation + deduplication.
2. **DataAnalystAgent**: Computes target class balance, top numeric correlations with the target, and segment-level risk breakdowns.
3. **MLAgent**: Runs a stratified 80/20 split in local mode (comparing `LogisticRegression` and `RandomForestClassifier` on Accuracy, Precision, Recall, F1, and ROC-AUC) or delegates to `BigQuery ML` in GCP mode.
4. **ResearchAgent**: Reads the structured outputs from the first three agents and synthesizes grounded hypotheses and recommendations—using Gemini when `GEMINI_API_KEY` is present, or a deterministic offline synthesizer when it is not.
5. **ReportAgent**: Compiles everything into `outputs/datapilot_report.md` and `outputs/datapilot_report.json`.

---

## Passing Structured State via `PipelineContext`

The glue holding these 5 agents together is `PipelineContext` in `src/tools/schema_validator.py`, built with Pydantic v2. Every agent receives `PipelineContext`, validates its preconditions, and attaches its typed report (`QualityReport`, `AnalysisReport`, `MLReport`, `ResearchReport`, `FinalReport`).

This guarantees that `ResearchAgent` and `ReportAgent` only cite numbers that actually exist in `PipelineContext`—eliminating fabricated metrics.

---

## Engineering Trade-Offs: Deterministic Tools vs. LLM Reasoning

- **Deterministic math, LLM synthesis**: Computing IQR bounds, correlations, and ROC-AUC should never be delegated to an LLM. Python (`pandas` / `scikit-learn`) or `BigQuery ML` computes every metric deterministically; Gemini is used strictly for synthesizing hypotheses and business recommendations from those verified numbers.
- **Lazy GCP imports + clean fallback**: `BigQueryTool` (`src/tools/bigquery_tool.py`) imports `google-cloud-bigquery` lazily inside `_get_client()`. If `GCP_PROJECT_ID` or Application Default Credentials are missing, `MLAgent` logs a clear warning and falls back to local `scikit-learn` execution instead of crashing.

---

## Real Metrics from Running `DataPilot-AI`

Running the pipeline end-to-end on `datasets/sample_churn_revenue.csv` (500 rows, 8 columns) in local mode produced:
- **Data Quality Score**: `98.88/100` (flagged missing values in `total_charges` [5], `contract_type` [2], and `usage_score` [3], plus IQR outliers in `tenure_months`, `monthly_charges`, `total_charges`, and `support_tickets`)
- **Best Model**: `RandomForestClassifier`
- **F1 / ROC-AUC**: `0.3478 / 0.6962` *(note: the modest F1 reflects class imbalance and synthetic noise in the 500-row sample, while ROC-AUC of 0.6962 shows the model still ranks high-risk customers well above random)*
- **Monthly Revenue at Risk (Test Set)**: `$2,109.51/month`

---

## Links

- **GitHub Repository**: https://github.com/saishishirponnuru-stack/DataPilot-AI
- **Agent Skill**: https://github.com/saishishirponnuru-stack/DataPilot-AI/blob/main/skills/datapilot-agent/SKILL.md