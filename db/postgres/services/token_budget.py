"""One ledger per instance. No database transaction spans a provider call."""

import logging
from datetime import date

from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ..models import Settings, TokenAttempt, timestamp

logger = logging.getLogger(__name__)

DEFAULTS = {
    "rate_limit_input_tokens_per_day": 400_000,
    "rate_limit_output_tokens_per_day": 20_000,
    "rate_limit_embedding_tokens_per_day": 20_000,
}


async def daily_limits(session: AsyncSession) -> tuple[int, ...]:
    rows = await session.execute(
        select(Settings.key, Settings.value).where(Settings.key.in_(list(DEFAULTS)))
    )
    values = dict(rows.tuples().all())
    limits = tuple(int(values.get(key, default)) for key, default in DEFAULTS.items())
    if min(limits) < 1:
        raise ValueError("Invalid daily token settings")
    return limits


async def daily_usage(
    session: AsyncSession, day: date, *, confirmed: bool | None = None
) -> tuple[int, int, int]:
    """Sum current charges, including unresolved reservations by default."""
    stmt = select(
        func.sum(TokenAttempt.input_tokens),
        func.sum(TokenAttempt.output_tokens),
        func.sum(TokenAttempt.embedding_tokens),
    ).where(TokenAttempt.day == day)
    if confirmed is not None:
        stmt = stmt.where(TokenAttempt.confirmed == confirmed)
    inputs, outputs, embeddings = (await session.execute(stmt)).one()
    return int(inputs or 0), int(outputs or 0), int(embeddings or 0)


class TokenLedger:
    def __init__(self, sessions: async_sessionmaker[AsyncSession]) -> None:
        self.sessions = sessions

    async def reserve(
        self, question_id: int, inputs: int, outputs: int, embeddings: int
    ) -> int | None:
        requested = (inputs, outputs, embeddings)
        if min(requested) < 0 or not any(requested):
            raise ValueError("Invalid reservation")
        async with self.sessions.begin() as session:
            # Separate from chat admission. READ COMMITTED refreshes the snapshot
            # after waiting, including reservations from the other process.
            await session.execute(text("SELECT pg_advisory_xact_lock(518, 1)"))
            day = timestamp().date()
            limits = await daily_limits(session)
            charged = await daily_usage(session, day)
            if any(
                n and used + n > limit
                for n, used, limit in zip(requested, charged, limits, strict=True)
            ):
                return None
            row = TokenAttempt(
                day=day,
                question_id=question_id,
                input_tokens=inputs,
                output_tokens=outputs,
                embedding_tokens=embeddings,
            )
            session.add(row)
            await session.flush()
            return row.id

    async def settle(
        self, attempt_id: int, inputs: int, outputs: int, embeddings: int
    ) -> None:
        """Replace the original hold exactly once, even after UTC midnight."""
        async with self.sessions.begin() as session:
            await session.execute(text("SELECT pg_advisory_xact_lock(518, 1)"))
            row = await session.get(TokenAttempt, attempt_id)
            if row is None:
                raise ValueError("Unknown attempt")
            if row.confirmed:
                return
            if (
                inputs > row.input_tokens
                or outputs > row.output_tokens
                or embeddings > row.embedding_tokens
            ):
                logger.error("Provider usage exceeded reservation %s", attempt_id)
            row.input_tokens = inputs
            row.output_tokens = outputs
            row.embedding_tokens = embeddings
            row.confirmed = True
