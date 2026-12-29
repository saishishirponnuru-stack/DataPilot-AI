# DataPilot-AI

**Author:** P. Sai Shishir (GitHub: `saishishirponnuru-stack`, ANITS Visakhapatnam)  
**Event:** Google Code Vipassana Season 17 (Skill-Ville)

## Problem Statement

Single-prompt LLM wrappers struggle with end-to-end data science: they hallucinate metrics, skip data quality checks, and fail when cloud credentials are unavailable. **DataPilot-AI** solves this by orchestrating 5 specialized agents over a shared, typed `PipelineContext` with dual **local** (`pandas` / `scikit-learn`) and **GCP** (`BigQuery` / `BigQuery ML` / `Gemini`) execution.

## Architecture

```mermaid
flowchart LR
    A[CSV / BigQuery Table] --> B[DataQualityAgent]
    B --> C[DataAnalystAgent]
    C --> D[MLAgent]
    D --> E[ResearchAgent]
    E --> F[ReportAgent]
    F --> G[datapilot_report.md & .json]
```

All 5 agents read from and write to a shared Pydantic `PipelineContext` (`src/tools/schema_validator.py`):
1. **DataQualityAgent** (`src/agents/data_quality_agent.py`): Profiles missing values, duplicates, constant columns, and IQR outliers; computes a 0–100 quality score; applies median/mode imputation and deduplication.
2. **DataAnalystAgent** (`src/agents/data_analyst_agent.py`): Computes target class balance, top numeric correlations, and high-risk segment breakdowns.
3. **MLAgent** (`src/agents/ml_agent.py`):
   - **Local mode**: Stratified 80/20 split, compares `LogisticRegression` and `RandomForestClassifier` on Accuracy, Precision, Recall, F1, and ROC-AUC, and estimates monthly revenue at risk.
   - **GCP mode**: Calls `BigQueryTool` (`src/tools/bigquery_tool.py`) to train and evaluate a `BigQuery ML` logistic regression model, falling back cleanly to local mode if credentials are not configured.
4. **ResearchAgent** (`src/agents/research_agent.py`): Uses `google-genai` (Gemini) when `GEMINI_API_KEY` is set, or a deterministic rule-based synthesizer offline, strictly citing computed metrics.
5. **ReportAgent** (`src/agents/report_agent.py`): Writes `outputs/datapilot_report.md` and `outputs/datapilot_report.json`.

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure environment (optional for local mode)
cp .env.example .env

# 3. Run the pipeline
python src/main.py --dataset datasets/sample_churn_revenue.csv --target churn --mode local

# 4. Run tests
python -m pytest -q
```

## Sample Output Summary

Running on `datasets/sample_churn_revenue.csv` (500 rows, 8 columns):
- **Data Quality Score**: `98.88/100` (detected missing values in `total_charges`, `contract_type`, `usage_score`, and IQR outliers in 4 numeric columns)
- **Best Model**: `RandomForestClassifier`
- **F1 / ROC-AUC**: `0.3478 / 0.6962`
- **Monthly Revenue at Risk (Test Set)**: `$2,109.51/month`
- **Outputs**: `outputs/datapilot_report.md` and `outputs/datapilot_report.json`

## Using the Agent Skill

The reusable skill definition lives at `skills/datapilot-agent/SKILL.md`. It defines the workflow, CLI command, inputs/outputs, and guardrails (no target leakage, mandatory F1 + ROC-AUC reporting, no fabricated metrics).
