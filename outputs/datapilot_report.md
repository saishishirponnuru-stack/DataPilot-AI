# DataPilot-AI Executive Report

## Executive Summary
DataPilot-AI evaluated 500 rows across 8 columns (Quality Score: 98.88/100). Best model: RandomForestClassifier (F1=0.3478, ROC-AUC=0.6962), with $2,109.51 monthly revenue at risk.

## Data Quality
- **Quality Score**: 98.88/100
- **Rows / Columns**: 500 / 8
- **Duplicate Rows**: 0

## Model Performance
- **Execution Mode**: local
- **Best Model**: RandomForestClassifier
- **F1 Score**: 0.3478
- **ROC-AUC**: 0.6962
- **Monthly Revenue at Risk (Test Set)**: $2,109.51

## Key Findings
- Missing values detected in 3 column(s): ['total_charges', 'contract_type', 'usage_score']
- IQR outliers detected in 4 column(s): ['tenure_months', 'monthly_charges', 'total_charges', 'support_tickets']
- Target 'churn' class balance: 0: 71.4%, 1: 28.6%.
- Top numeric correlations with 'churn': support_tickets (+0.098), monthly_charges (+0.071), tenure_months (-0.062).
- Highest risk contract segment: 'Month-to-month' (42.7% churn rate).
- Data quality score is 98.88/100; imputing missing values and deduplicating stabilized downstream modeling.
- RandomForestClassifier achieved F1=0.3478 and ROC-AUC=0.6962, indicating measurable signal in customer attributes.
- 'support_tickets' shows the strongest linear correlation (+0.0981) with 'churn'.

## Recommendations
- Prioritize retention outreach for high-risk segments; estimated test-set revenue at risk is $2,109.51/month.
- Monitor data ingestion pipelines for missing values and numeric outliers flagged by DataQualityAgent.
- Deploy the top-performing model behind a scheduled scoring job and track F1/ROC-AUC drift.
