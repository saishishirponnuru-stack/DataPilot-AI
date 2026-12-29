"""End-to-end multi-agent pipeline workflow."""

from typing import Literal
from src.agents.orchestrator import Orchestrator
from src.tools.schema_validator import PipelineContext


def run_pipeline(
    dataset_path: str,
    target_col: str = "churn",
    mode: Literal["local", "gcp"] = "local",
    output_dir: str = "outputs",
) -> PipelineContext:
    """Instantiate the Orchestrator and execute all 5 DataPilot-AI agents."""
    ctx = PipelineContext(
        dataset_path=dataset_path,
        target_column=target_col,
        execution_mode=mode,
        output_dir=output_dir,
    )
    orchestrator = Orchestrator()
    return orchestrator.run(ctx)
