import asyncio
from datetime import UTC, datetime, timedelta
from functools import partial
from uuid import uuid4

import httpx
import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from api.auth.dependencies import require_admin
from api.main import app
from api.routes import answer_accuracy
from db.postgres.db import get_async_session
from db.postgres.models import AnswerAccuracyRun
from db.postgres.services.answer_accuracy import AnswerAccuracyService
from evals.checks import Observation
from evals.evaluator import PipelineEvaluator
from evals.schema import Scenario

URL = "/api/v1/evals/accuracy"


@pytest.fixture
def accuracy_api(test_engine, monkeypatch):
    maker = async_sessionmaker(test_engine, expire_on_commit=False)
    monkeypatch.setattr(answer_accuracy, "AsyncSessionLocal", maker)
    monkeypatch.setitem(app.dependency_overrides, require_admin, lambda: None)

    async def get_session():
        async with maker() as session:
            yield session

    monkeypatch.setitem(app.dependency_overrides, get_async_session, get_session)
    return maker


@pytest.mark.asyncio
async def test_accuracy_uses_the_real_question_suite_and_persists_cases(
    accuracy_api, monkeypatch
):
    async def run_product(scenario: Scenario, session_id: str) -> Observation:
        assert session_id.startswith("eval:")
        assert scenario.history
        if scenario.id == "nsu-summer-bachelor-01":
            raise TimeoutError()
        if scenario.id == "nsu-summer-bachelor-02":
            return Observation(text="Ошибочный ответ")
        return Observation(text=scenario.reference_answer)

    async def judge(*, reference: str, actual_answer: str, **kwargs) -> dict:
        return {
            "score": 5 if reference == actual_answer else 1,
            "reasoning": "Сверка с эталоном",
        }

    monkeypatch.setattr(
        answer_accuracy,
        "PipelineEvaluator",
        partial(PipelineEvaluator, runner=run_product, judge=judge),
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        empty = (await client.get(URL)).json()
        assert empty["dataset"]["total"] == 10
        assert empty["runs"] == empty["monthly"] == []
        response = await client.post(f"{URL}/run")
        assert response.status_code == 202
        run_id = response.json()["id"]

        dashboard = (await client.get(URL)).json()
        run = dashboard["runs"][0]
        assert run["id"] == run_id and run["status"] == "completed"
        assert (run["passed"], run["total"], run["pass_rate"]) == (8, 10, 0.8)
        assert dashboard["active_id"] is None
        assert dashboard["monthly"][0]["run"] == run

        response = await client.get(f"{URL}/runs/{run_id}")
        assert response.status_code == 200
        results = response.json()["results"]
        assert results[0]["error"] == "TimeoutError"
        assert results[0]["history"][0]["role"] == "user"
        assert results[0]["judge_criteria"]
        assert results[1]["judge_score"] == 1
        assert results[2]["answer"] == results[2]["reference_answer"]
        assert results[2]["source"].startswith("https://")

        monkeypatch.setenv("UNIVERSITY_PROFILE", "custom")
        assert (await client.get(URL)).json()["dataset"] is None
        assert (await client.post(f"{URL}/run")).status_code == 404
        assert (await client.get(f"{URL}/runs/{run_id}")).status_code == 404


@pytest.mark.asyncio
async def test_accuracy_months_use_local_completion_and_comparable_runs(accuracy_api):
    dataset = answer_accuracy._dataset().sha256
    now = datetime(2026, 9, 30, 16, tzinfo=UTC)
    async with accuracy_api() as session:
        old, october_early, october, november_zero, other_version, failed = [
            AnswerAccuracyRun(
                dataset_sha256=digest,
                started_at=finish - timedelta(hours=1),
                deadline_at=finish + timedelta(minutes=2),
                finished_at=finish,
                passed=passed,
                total=10 if passed is not None else None,
                error="RuntimeError" if passed is None else None,
            )
            for digest, finish, passed in [
                (dataset, now, 7),
                (dataset, now + timedelta(hours=2), 9),
                (dataset, now + timedelta(days=12), 6),
                (dataset, now + timedelta(days=31, hours=2), 0),
                ("f" * 64, now + timedelta(days=33), 10),
                (dataset, now + timedelta(days=35), None),
            ]
        ]
        session.add_all(
            [old, october_early, october, november_zero, other_version, failed]
        )
        await session.commit()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        dashboard = (await client.get(URL, params={"limit": 2})).json()
        assert [r["id"] for r in dashboard["runs"]] == [failed.id, other_version.id]
        assert dashboard["has_more"]
        assert [
            (point["month"], point["run"]["id"], point["run"]["pass_rate"])
            for point in dashboard["monthly"]
        ] == [
            ("2026-11", november_zero.id, 0.0),
            ("2026-10", october.id, 0.6),
            ("2026-09", old.id, 0.7),
        ]
        older = (await client.get(URL, params={"limit": 2, "offset": 2})).json()
        assert [r["id"] for r in older["runs"]] == [november_zero.id, october.id]
        assert older["monthly"] == dashboard["monthly"]
        oldest = (await client.get(URL, params={"limit": 2, "offset": 4})).json()
        assert [r["id"] for r in oldest["runs"]] == [october_early.id, old.id]
        assert not oldest["has_more"]


@pytest.mark.asyncio
async def test_accuracy_claim_is_atomic_and_an_expired_run_can_recover(test_engine):
    maker = async_sessionmaker(test_engine, class_=AsyncSession, expire_on_commit=False)
    lease = timedelta(minutes=1)

    async def start() -> str | None:
        async with maker() as session:
            return await AnswerAccuracyService(session).start("a" * 64, lease)

    claims = await asyncio.gather(start(), start())
    ids = [run_id for run_id in claims if run_id]
    assert len(ids) == 1

    async with maker() as session:
        service = AnswerAccuracyService(session)
        assert await service.active_id() == ids[0]
        run = await service.get(ids[0])
        assert run is not None
        run.deadline_at = datetime.now(UTC) - lease
        await session.commit()

    replacement = await start()
    assert replacement is not None and replacement != ids[0]
    async with maker() as session:
        service = AnswerAccuracyService(session)
        await service.finish(ids[0], report={"passed_perfectly": 1, "total": 1})
        expired = await service.get(ids[0])
        assert expired is not None
        assert expired.error == "Interrupted"
        assert expired.report is None
        assert await service.active_id() == replacement
        assert await service.get(str(uuid4())) is None
