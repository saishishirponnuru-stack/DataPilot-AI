"""Orchestrator coordinating all 5 DataPilot-AI agents."""

import logging
import time

from src.agents.data_analyst_agent import DataAnalystAgent
from src.agents.data_quality_agent import DataQualityAgent
from src.agents.ml_agent import MLAgent
from src.agents.report_agent import ReportAgent
from src.agents.research_agent import ResearchAgent
from src.tools.schema_validator import PipelineContext

logger = logging.getLogger(__name__)


class Orchestrator:
    """Runs the 5-agent DataPilot-AI pipeline sequentially with logging and error handling."""

    def __init__(self) -> None:
        self.agents = [
            DataQualityAgent(),
            DataAnalystAgent(),
            MLAgent(),
            ResearchAgent(),
            ReportAgent(),
        ]

    def run(self, ctx: PipelineContext) -> PipelineContext:
        for agent in self.agents:
            start = time.perf_counter()
            logger.info("Starting %s...", agent.name)
            try:
                ctx = agent.run(ctx)
                elapsed = time.perf_counter() - start
                logger.info("Finished %s in %.2fs [OK]", agent.name, elapsed)
            except Exception as exc:
                elapsed = time.perf_counter() - start
                msg = f"{agent.name} failed after {elapsed:.2f}s: {exc}"
                logger.error(msg)
                ctx.errors.append(msg)
                raise
        return ctx
