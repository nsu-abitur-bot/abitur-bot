from datetime import datetime, timedelta

from sqlalchemy import func, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import defer

from ..models import AnswerAccuracyRun


class AnswerAccuracyService:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def start(self, dataset_sha256: str, lease: timedelta) -> str | None:
        await self._expire_stale()
        # The partial unique index arbitrates starts from multiple API workers.
        run_id = await self.session.scalar(
            insert(AnswerAccuracyRun)
            .values(dataset_sha256=dataset_sha256, deadline_at=func.now() + lease)
            .on_conflict_do_nothing()
            .returning(AnswerAccuracyRun.id)
        )
        await self.session.commit()
        return run_id

    async def finish(
        self, run_id: str, *, report: dict | None = None, error: str | None = None
    ) -> None:
        if (report is None) == (error is None):
            raise ValueError("A finished run needs either a report or an error")
        await self.session.execute(
            update(AnswerAccuracyRun)
            .where(
                AnswerAccuracyRun.id == run_id, AnswerAccuracyRun.finished_at.is_(None)
            )
            .values(
                finished_at=func.now(),
                passed=report["passed_perfectly"] if report else None,
                total=report["total"] if report else None,
                report=report,
                error=error,
            )
        )
        await self.session.commit()

    async def _expire_stale(self) -> None:
        await self.session.execute(
            update(AnswerAccuracyRun)
            .where(
                AnswerAccuracyRun.finished_at.is_(None),
                AnswerAccuracyRun.deadline_at <= func.now(),
            )
            # The deadline is the first time at which the interruption was knowable.
            .values(finished_at=AnswerAccuracyRun.deadline_at, error="Interrupted")
        )

    async def active_id(self) -> str | None:
        await self._expire_stale()
        await self.session.commit()
        return await self.session.scalar(
            select(AnswerAccuracyRun.id).where(AnswerAccuracyRun.finished_at.is_(None))
        )

    async def get(self, run_id: str) -> AnswerAccuracyRun | None:
        return await self.session.get(AnswerAccuracyRun, run_id)

    async def page(self, offset: int, limit: int) -> list[AnswerAccuracyRun]:
        runs = await self.session.scalars(
            select(AnswerAccuracyRun)
            .options(defer(AnswerAccuracyRun.report, raiseload=True))
            .order_by(AnswerAccuracyRun.started_at.desc(), AnswerAccuracyRun.id.desc())
            .offset(offset)
            .limit(limit)
        )
        return list(runs)

    async def monthly(
        self, dataset_sha256: str
    ) -> list[tuple[datetime, AnswerAccuracyRun]]:
        month = func.date_trunc(
            "month", func.timezone("Asia/Novosibirsk", AnswerAccuracyRun.finished_at)
        ).label("month")
        rows = await self.session.execute(
            select(month, AnswerAccuracyRun)
            .options(defer(AnswerAccuracyRun.report, raiseload=True))
            .where(
                AnswerAccuracyRun.dataset_sha256 == dataset_sha256,
                AnswerAccuracyRun.passed.is_not(None),
            )
            .distinct(month)
            .order_by(
                month.desc(),
                AnswerAccuracyRun.finished_at.desc(),
                AnswerAccuracyRun.id.desc(),
            )
        )
        return [(period, run) for period, run in rows.tuples()]
