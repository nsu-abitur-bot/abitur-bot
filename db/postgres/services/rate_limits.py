"""Shared settings and the daily UTC snapshot for one instance."""

from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta

from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from ..models import MessageLog, Settings, TokenAttempt, timestamp

QUESTION_LOCK = text("SELECT pg_advisory_xact_lock(491, 1)")
TOKEN_LOCK = text("SELECT pg_advisory_xact_lock(518, 1)")

MAX_SYSTEM_REQUESTS = 10_000_000
MAX_USER_REQUESTS = 100_000
# The browser must round-trip every accepted integer exactly.
MAX_TOKENS = 2**53 - 1


@dataclass(frozen=True)
class RateLimitSettingsValues:
    system_requests_per_day: int = 50
    user_requests_per_day: int = 5
    user_requests_per_minute: int = 2
    input_tokens_per_day: int = 400_000
    output_tokens_per_day: int = 20_000
    embedding_tokens_per_day: int = 20_000


DESCRIPTIONS = {
    "system_requests_per_day": "Количество запросов в день для всей системы",
    "user_requests_per_day": "Количество запросов в день для одного пользователя",
    "user_requests_per_minute": "Количество запросов пользователя за последние 60 секунд",
    "input_tokens_per_day": "Входные токены генерации за сутки",
    "output_tokens_per_day": "Выходные токены генерации за сутки",
    "embedding_tokens_per_day": "Токены эмбеддингов за сутки",
}
LIMIT_KEYS = {name: f"rate_limit_{name}" for name in DESCRIPTIONS}
REQUEST_KEYS = tuple(key for name, key in LIMIT_KEYS.items() if "_requests_" in name)
TOKEN_KEYS = tuple(key for name, key in LIMIT_KEYS.items() if "_tokens_" in name)


def parse_limits(values: dict[str, str]) -> RateLimitSettingsValues:
    overrides = {}
    for name, key in LIMIT_KEYS.items():
        if key not in values:
            continue
        try:
            overrides[name] = int(values[key])
        except ValueError:
            # Preserve the legacy question fallback. Token settings fail closed.
            if key in REQUEST_KEYS:
                continue
            raise
        if key in TOKEN_KEYS:
            maximum = MAX_TOKENS
        elif name == "system_requests_per_day":
            maximum = MAX_SYSTEM_REQUESTS
        else:
            maximum = MAX_USER_REQUESTS
        if not 1 <= overrides[name] <= maximum:
            raise ValueError("Invalid rate limit")
    return RateLimitSettingsValues(**overrides)


async def read_limits(
    session: AsyncSession, keys: tuple[str, ...] = tuple(LIMIT_KEYS.values())
) -> RateLimitSettingsValues:
    rows = await session.execute(
        select(Settings.key, Settings.value).where(Settings.key.in_(keys))
    )
    return parse_limits(dict(rows.tuples().all()))


@dataclass(frozen=True)
class UsageCounter:
    limit: int
    used: int
    reserved: int
    remaining: int

    @classmethod
    def from_totals(cls, limit: int, used: int, reserved: int = 0) -> "UsageCounter":
        return cls(limit, used, reserved, max(0, limit - used - reserved))


@dataclass(frozen=True)
class RateLimitUsage:
    date: date
    as_of: datetime
    resets_at: datetime
    requests: UsageCounter
    input_tokens: UsageCounter
    output_tokens: UsageCounter
    embedding_tokens: UsageCounter


async def read_usage(session: AsyncSession) -> RateLimitUsage:
    now = timestamp()
    start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    end = start + timedelta(days=1)
    # Independent aggregates in one statement share a snapshot under READ COMMITTED.
    settings = (
        select(func.jsonb_object_agg(Settings.key, Settings.value))
        .where(Settings.key.in_(list(LIMIT_KEYS.values())))
        .scalar_subquery()
    )
    requests = (
        select(func.count())
        .select_from(MessageLog)
        .where(
            MessageLog.message_type == "user_input",
            MessageLog.created_at >= start,
            MessageLog.created_at < end,
        )
        .scalar_subquery()
    )
    stmt = select(
        settings.label("limits"),
        requests.label("requests"),
        func.sum(TokenAttempt.input_tokens)
        .filter(TokenAttempt.confirmed)
        .label("input_used"),
        func.sum(TokenAttempt.input_tokens)
        .filter(~TokenAttempt.confirmed)
        .label("input_reserved"),
        func.sum(TokenAttempt.output_tokens)
        .filter(TokenAttempt.confirmed)
        .label("output_used"),
        func.sum(TokenAttempt.output_tokens)
        .filter(~TokenAttempt.confirmed)
        .label("output_reserved"),
        func.sum(TokenAttempt.embedding_tokens)
        .filter(TokenAttempt.confirmed)
        .label("embedding_used"),
        func.sum(TokenAttempt.embedding_tokens)
        .filter(~TokenAttempt.confirmed)
        .label("embedding_reserved"),
    ).where(TokenAttempt.day == now.date())
    row = (await session.execute(stmt)).one()
    limits = parse_limits(row.limits or {})
    return RateLimitUsage(
        date=now.date(),
        as_of=now.replace(tzinfo=UTC),
        resets_at=end.replace(tzinfo=UTC),
        requests=UsageCounter.from_totals(limits.system_requests_per_day, row.requests),
        input_tokens=UsageCounter.from_totals(
            limits.input_tokens_per_day,
            int(row.input_used or 0),
            int(row.input_reserved or 0),
        ),
        output_tokens=UsageCounter.from_totals(
            limits.output_tokens_per_day,
            int(row.output_used or 0),
            int(row.output_reserved or 0),
        ),
        embedding_tokens=UsageCounter.from_totals(
            limits.embedding_tokens_per_day,
            int(row.embedding_used or 0),
            int(row.embedding_reserved or 0),
        ),
    )
