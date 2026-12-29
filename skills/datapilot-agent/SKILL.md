---
name: datapilot-agent
description: Multi-agent data science assistant supporting dual local (pandas/scikit-learn) and GCP (BigQuery/BQML/Gemini) execution.
---

# DataPilot-AI Agent Skill

## Workflow
1. **DataQualityAgent**: Profiles the input CSV, detects missing values, duplicates, constant columns, and IQR outliers, computes a 0-100 quality score, and applies safe median/mode imputation + deduplication.
2. **DataAnalystAgent**: Computes target class balance, top numeric correlations with the target, and high-risk segment breakdowns.
3. **MLAgent**:
   - `local` mode: Stratified 80/20 split, compares `LogisticRegression` and `RandomForestClassifier` on Accuracy, Precision, Recall, F1, and ROC-AUC, and estimates monthly revenue at risk.
   - `gcp` mode: Trains and evaluates a BigQuery ML `LOGISTIC_REG` model via `BigQueryTool`, falling back cleanly to local mode if GCP credentials are not configured.
4. **ResearchAgent**: Synthesizes grounded hypotheses and recommendations using Gemini (if `GEMINI_API_KEY` is set) or a deterministic offline synthesizer.
5. **ReportAgent**: Writes `datapilot_report.md` and `datapilot_report.json` to the output directory.

## Commands
```bash
python src/main.py --dataset datasets/sample_churn_revenue.csv --target churn --mode local
```

## Inputs / Outputs
- **Inputs**: `--dataset` (CSV path), `--target` (target column), `--mode` (`local` | `gcp`), `--output-dir` (default `outputs`).
- **Outputs**: `outputs/datapilot_report.md` and `outputs/datapilot_report.json` containing the serialized `PipelineContext`.

## Guardrails
- **Never leak target columns**: Exclude the target column and ID columns (`customer_id`) from model features before training.
- **Always report F1 + ROC-AUC**: For imbalanced classification targets, always report both F1 and ROC-AUC alongside Accuracy.
- **Never fabricate metrics**: Only cite numbers, scores, and findings present in `PipelineContext`.
