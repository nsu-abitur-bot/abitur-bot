from dataclasses import dataclass
from datetime import timedelta
from enum import StrEnum
from math import ceil

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from db.postgres.models import timestamp
from db.postgres.services.message_log import MessageLogService
from db.postgres.services.settings import SettingsService


class LimitReason(StrEnum):
    SYSTEM = "Сегодняшний общий лимит запросов к боту исчерпан."
    USER = "Вы исчерпали дневной лимит запросов к боту."
    MINUTE = "Вы отправляете вопросы слишком часто."


@dataclass(frozen=True)
class RateLimitExceeded:
    reason: LimitReason
    retry_after: int

    @property
    def message(self) -> str:
        if self.retry_after <= 60:
            return f"{self.reason} Попробуйте через {self.retry_after} сек."
        return f"{self.reason} Попробуйте после 00:00 UTC (07:00 по Новосибирску)."


async def reserve_chat_question(
    session: AsyncSession, user_id: int, session_id: str, message: str, source: str
) -> int | RateLimitExceeded:
    """Резервирует запрос в транзакции, которую вызывающий завершает до генерации."""
    # Один ключ для всех каналов и пользователей, поскольку системный лимит общий.
    await session.execute(text("SELECT pg_advisory_xact_lock(491, 1)"))
    now = timestamp()
    day_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    settings = await SettingsService(session).get_rate_limit_settings()
    logs = MessageLogService(session)
    reason = None
    if await logs.count_user_inputs_since(day_start) >= settings.system_requests_per_day:
        reason = LimitReason.SYSTEM
    elif await logs.count_user_inputs_since(day_start, user_id=user_id) >= (
        settings.user_requests_per_day
    ):
        reason = LimitReason.USER

    # За минуту до полуночи скользящее окно может пережить дневной лимит.
    retry_at = day_start + timedelta(days=1) if reason else now
    minute = timedelta(minutes=1)
    if retry_at < now + minute:
        recent = await logs.recent_input_at(
            user_id, now - minute, settings.user_requests_per_minute
        )
        if recent is not None:
            reason = reason or LimitReason.MINUTE
            retry_at = max(retry_at, recent + minute)
    if reason:
        return RateLimitExceeded(reason, ceil((retry_at - now).total_seconds()))

    log = await logs.create_log(
        user_id=user_id,
        session_id=session_id,
        message_type="user_input",
        content=message,
        message_metadata={"source": source},
        created_at=now,
        commit=False,
    )
    return log.id
