import asyncio
import hashlib
import logging
from datetime import timedelta
from functools import cache
from pathlib import Path
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession

from api.schemas.answer_accuracy import (
    AccuracyDashboard,
    AccuracyDataset,
    AccuracyMonth,
    AccuracyRunDetails,
    AccuracyRunSummary,
    AccuracyStart,
)
from config.university import is_nsu
from db.postgres.db import AsyncSessionLocal, get_async_session
from db.postgres.models import AnswerAccuracyRun
from db.postgres.services.answer_accuracy import AnswerAccuracyService
from evals.evaluator import PipelineEvaluator
from evals.schema import load_scenarios

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/evals/accuracy", tags=["Evaluations"])
DATASET_PATH = (
    Path(__file__).resolve().parents[2] / "evals" / "datasets" / "nsu_summer_2026.yaml"
)
RUN_TIMEOUT_SECONDS = 16 * 60
RUN_LEASE = timedelta(seconds=RUN_TIMEOUT_SECONDS + 60)


@cache
def _dataset() -> AccuracyDataset:
    return AccuracyDataset(
        sha256=hashlib.sha256(DATASET_PATH.read_bytes()).hexdigest(),
        total=len(load_scenarios(DATASET_PATH)),
    )


def _summary(run: AnswerAccuracyRun) -> AccuracyRunSummary:
    status = "running"
    if run.finished_at is not None:
        status = "failed" if run.error else "completed"
    return AccuracyRunSummary(
        id=run.id,
        dataset_sha256=run.dataset_sha256,
        started_at=run.started_at,
        finished_at=run.finished_at,
        status=status,
        passed=run.passed,
        total=run.total,
        pass_rate=run.passed / run.total
        if run.passed is not None and run.total
        else None,
    )


async def _evaluate(run_id: str, evaluator: PipelineEvaluator) -> None:
    report = None
    error = None
    try:
        async with asyncio.timeout(RUN_TIMEOUT_SECONDS):
            evaluated = await evaluator.run()
            for result, scenario in zip(
                evaluated["results"], evaluator.scenarios, strict=True
            ):
                result.update(
                    reference_answer=scenario.reference_answer,
                    source=scenario.source,
                    history=scenario.history,
                    judge_criteria=scenario.judge_criteria,
                )
            report = {
                key: evaluated[key] for key in ("passed_perfectly", "total", "results")
            }
    except asyncio.CancelledError:
        error = "Interrupted"
        raise
    except Exception as exc:
        report = None
        error = type(exc).__name__
        logger.error("Answer accuracy run %s failed (%s)", run_id, error)
    finally:
        async with AsyncSessionLocal() as session:
            await AnswerAccuracyService(session).finish(
                run_id, report=report, error=error
            )


@router.get("", response_model=AccuracyDashboard)
async def dashboard(
    offset: int = Query(0, ge=0),
    limit: int = Query(10, ge=1, le=50),
    session: AsyncSession = Depends(get_async_session),
) -> AccuracyDashboard:
    if not is_nsu():
        return AccuracyDashboard(dataset=None)
    dataset = _dataset()
    service = AnswerAccuracyService(session)
    active_id = await service.active_id()
    runs = await service.page(offset, limit + 1)
    monthly = await service.monthly(dataset.sha256)
    return AccuracyDashboard(
        dataset=dataset,
        active_id=active_id,
        monthly=[
            AccuracyMonth(month=month.strftime("%Y-%m"), run=_summary(run))
            for month, run in monthly
        ],
        runs=[_summary(run) for run in runs[:limit]],
        has_more=len(runs) > limit,
    )


@router.post("/run", response_model=AccuracyStart, status_code=202)
async def start_run(
    background_tasks: BackgroundTasks,
    session: AsyncSession = Depends(get_async_session),
) -> AccuracyStart:
    if not is_nsu():
        raise HTTPException(404, "Answer accuracy dataset unavailable")
    dataset = _dataset()
    evaluator = PipelineEvaluator(DATASET_PATH)
    run_id = await AnswerAccuracyService(session).start(dataset.sha256, RUN_LEASE)
    if run_id is None:
        raise HTTPException(409, "An answer accuracy run is already active")
    background_tasks.add_task(_evaluate, run_id, evaluator)
    return AccuracyStart(id=run_id)


@router.get("/runs/{run_id}", response_model=AccuracyRunDetails)
async def get_run(
    run_id: UUID, session: AsyncSession = Depends(get_async_session)
) -> AccuracyRunDetails:
    run = await AnswerAccuracyService(session).get(str(run_id)) if is_nsu() else None
    if run is None:
        raise HTTPException(404, "Answer accuracy run not found")
    return AccuracyRunDetails.model_validate(
        {
            **_summary(run).model_dump(),
            "error": run.error,
            "results": run.report["results"] if run.report else [],
        }
    )
