"""ML Agent supporting local scikit-learn and GCP BigQuery ML execution."""

import logging
import os
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.tools.bigquery_tool import BigQueryConfigError, BigQueryTool
from src.tools.schema_validator import MLReport, PipelineContext

logger = logging.getLogger(__name__)


class MLAgent:
    """Trains and evaluates churn/classification models in local or GCP mode."""

    name = "MLAgent"

    def run(self, ctx: PipelineContext) -> PipelineContext:
        if ctx.execution_mode == "gcp":
            return self._run_gcp(ctx)
        return self._run_local(ctx)

    def _run_gcp(self, ctx: PipelineContext) -> PipelineContext:
        table_ref = ctx.bq_table_ref or os.getenv("BQ_DATASET", "")
        if not table_ref:
            logger.warning("GCP mode requested without bq_table_ref/BQ_DATASET; falling back to local.")
            report = self._run_local(ctx)
            if report.ml_report:
                report.ml_report.notes = (
                    "GCP fallback: BQ_DATASET/bq_table_ref not set; ran local scikit-learn."
                )
            return report

        try:
            bq = BigQueryTool()
            model_ref = f"{table_ref}_datapilot_logreg"
            bq.create_bqml_logistic_model(table_ref, model_ref, ctx.target_column)
            eval_rows = bq.evaluate_bqml_model(model_ref)
            metrics = {}
            if eval_rows:
                row = eval_rows[0]
                for key in ("accuracy", "precision", "recall", "f1_score", "roc_auc"):
                    if key in row and row[key] is not None:
                        metrics[key] = round(float(row[key]), 4)
            ctx.ml_report = MLReport(
                execution_mode="gcp",
                model_type="BigQueryML_LOGISTIC_REG",
                target_column=ctx.target_column,
                metrics=metrics,
                notes=f"Trained and evaluated BigQuery ML model `{model_ref}`.",
            )
            return ctx
        except BigQueryConfigError as exc:
            logger.warning("BigQuery unavailable (%s); falling back to local mode.", exc)
            report = self._run_local(ctx)
            if report.ml_report:
                report.ml_report.notes = f"GCP fallback ({exc}); ran local scikit-learn."
            return report

    def _run_local(self, ctx: PipelineContext) -> PipelineContext:
        if ctx.cleaned_df is None:
            raise ValueError("cleaned_df is missing. Run DataQualityAgent first.")

        df: pd.DataFrame = ctx.cleaned_df.copy()
        target = ctx.target_column
        if target not in df.columns:
            raise ValueError(f"Target column '{target}' not found in dataset.")

        drop_cols = [target]
        if "customer_id" in df.columns:
            drop_cols.append("customer_id")

        X = df.drop(columns=drop_cols)
        y = df[target].astype(int)

        num_cols = X.select_dtypes(include=["number"]).columns.tolist()
        cat_cols = X.select_dtypes(exclude=["number"]).columns.tolist()

        preprocessor = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), num_cols),
                ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ]
        )

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        models = {
            "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
            "RandomForestClassifier": RandomForestClassifier(n_estimators=100, random_state=42),
        }

        comparison: dict[str, dict[str, float]] = {}
        best_name = ""
        best_f1 = -1.0
        best_pipe: Pipeline | None = None

        for name, clf in models.items():
            pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
            pipe.fit(X_train, y_train)
            preds = pipe.predict(X_test)
            probs = pipe.predict_proba(X_test)[:, 1]
            m = {
                "accuracy": round(float(accuracy_score(y_test, preds)), 4),
                "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
                "f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
                "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
            }
            comparison[name] = m
            if m["f1"] > best_f1:
                best_f1 = m["f1"]
                best_name = name
                best_pipe = pipe

        feature_importance: dict[str, float] = {}
        if best_pipe is not None:
            feat_names = best_pipe.named_steps["prep"].get_feature_names_out()
            clf_step = best_pipe.named_steps["clf"]
            if hasattr(clf_step, "feature_importances_"):
                importances = clf_step.feature_importances_
            elif hasattr(clf_step, "coef_"):
                importances = abs(clf_step.coef_[0])
            else:
                importances = []

            if len(importances) == len(feat_names):
                pairs = sorted(
                    zip(feat_names, importances), key=lambda x: float(x[1]), reverse=True
                )[:8]
                feature_importance = {str(k): round(float(v), 4) for k, v in pairs}

        revenue_at_risk = 0.0
        if best_pipe is not None and "monthly_charges" in X_test.columns:
            test_probs = best_pipe.predict_proba(X_test)[:, 1]
            revenue_at_risk = round(float((test_probs * X_test["monthly_charges"].values).sum()), 2)

        ctx.ml_report = MLReport(
            execution_mode="local",
            model_type=best_name,
            target_column=target,
            metrics=comparison[best_name],
            model_comparison=comparison,
            feature_importance=feature_importance,
            revenue_at_risk=revenue_at_risk,
            notes=f"Selected {best_name} based on highest F1 ({best_f1:.4f}) on stratified 80/20 split.",
        )
        return ctx
