from typing import Annotated, NotRequired, TypedDict

from pydantic import BaseModel, Field

from db.postgres.services.rate_limits import (
    MAX_SYSTEM_REQUESTS,
    MAX_TOKENS,
    MAX_USER_REQUESTS,
)

SystemLimit = Annotated[int, Field(strict=True, ge=1, le=MAX_SYSTEM_REQUESTS)]
UserLimit = Annotated[int, Field(strict=True, ge=1, le=MAX_USER_REQUESTS)]
TokenLimit = Annotated[int, Field(strict=True, ge=1, le=MAX_TOKENS)]


class RateLimitSettings(BaseModel):
    """Действующие лимиты экземпляра. Суточный расход сбрасывается в 00:00 UTC."""

    system_requests_per_day: SystemLimit
    user_requests_per_day: UserLimit
    user_requests_per_minute: UserLimit
    input_tokens_per_day: TokenLimit
    output_tokens_per_day: TokenLimit
    embedding_tokens_per_day: TokenLimit


class RateLimitSettingsUpdate(TypedDict):
    """Пропущенные поля сохраняют прежние значения. Минутное окно скользящее."""

    system_requests_per_day: SystemLimit
    user_requests_per_day: UserLimit
    user_requests_per_minute: NotRequired[UserLimit]
    input_tokens_per_day: NotRequired[TokenLimit]
    output_tokens_per_day: NotRequired[TokenLimit]
    embedding_tokens_per_day: NotRequired[TokenLimit]
