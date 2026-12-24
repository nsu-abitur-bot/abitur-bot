from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from api.schemas.crag import CragSettings, CragSettingsUpdate
from api.schemas.faq import FaqSettings, FaqSettingsUpdate
from api.schemas.rate_limit import RateLimitSettings, RateLimitSettingsUpdate
from db.postgres.db import get_async_session
from db.postgres.services.rate_limits import RateLimitUsage
from db.postgres.services.settings import SettingsService
from faq.matcher import get_faq_matcher, load_faq_threshold
from rag.crag import load_crag_config

router = APIRouter(prefix="/settings", tags=["settings"])

LIMIT_ERRORS: dict[int | str, dict[str, Any]] = {
    401: {"description": "Требуется авторизация"},
    403: {"description": "Требуются права администратора"},
    503: {"description": "Не удалось получить или сохранить данные лимитов"},
}


def get_settings_service(
    session: AsyncSession = Depends(get_async_session),
) -> SettingsService:
    return SettingsService(session)


@router.get(
    "/rate-limit",
    response_model=RateLimitSettings,
    summary="Получить лимиты вопросов и токенов",
    responses=LIMIT_ERRORS,
)
async def get_rate_limit_settings(
    service: SettingsService = Depends(get_settings_service),
) -> RateLimitSettings:
    try:
        settings = await service.get_rate_limit_settings()
        return RateLimitSettings.model_validate(settings, from_attributes=True)
    except Exception:
        raise HTTPException(status_code=503, detail="Database unavailable")


@router.put(
    "/rate-limit",
    response_model=RateLimitSettings,
    summary="Обновить лимиты вопросов и токенов",
    responses=LIMIT_ERRORS,
)
async def update_rate_limit_settings(
    data: RateLimitSettingsUpdate,
    service: SettingsService = Depends(get_settings_service),
) -> RateLimitSettings:
    try:
        settings = await service.update_rate_limit_settings(**data)
        return RateLimitSettings.model_validate(settings, from_attributes=True)
    except Exception:
        raise HTTPException(status_code=503, detail="Database unavailable")


@router.get(
    "/rate-limit/usage",
    summary="Получить общий расход и резервы за текущие сутки UTC",
    responses=LIMIT_ERRORS,
)
async def get_rate_limit_usage(
    service: SettingsService = Depends(get_settings_service),
) -> RateLimitUsage:
    """Вопросы учитываются сразу. Неподтверждённые токены остаются в резерве."""
    try:
        return await service.get_rate_limit_usage()
    except Exception:
        raise HTTPException(status_code=503, detail="Database unavailable")


def _crag_config_to_schema(cfg) -> CragSettings:
    return CragSettings(
        enabled=cfg.enabled,
        relevance_threshold=cfg.relevance_threshold,
        min_chunks=cfg.min_chunks,
        allow_refine=cfg.allow_refine,
        use_faculty_table=cfg.use_faculty_table,
        max_graded_chunks=cfg.max_graded_chunks,
    )


@router.get(
    "/crag",
    response_model=CragSettings,
    summary="Получить настройки корректирующего RAG (CRAG)",
)
async def get_crag_settings() -> CragSettings:
    try:
        cfg = await load_crag_config()
    except Exception:
        raise HTTPException(status_code=503, detail="Database unavailable")
    return _crag_config_to_schema(cfg)


@router.put(
    "/crag",
    response_model=CragSettings,
    summary="Обновить настройки корректирующего RAG (CRAG)",
)
async def update_crag_settings(
    data: CragSettingsUpdate,
    service: SettingsService = Depends(get_settings_service),
) -> CragSettings:
    try:
        await service.update_crag_settings(
            enabled=data.enabled,
            relevance_threshold=data.relevance_threshold,
            min_chunks=data.min_chunks,
            allow_refine=data.allow_refine,
            use_faculty_table=data.use_faculty_table,
            max_graded_chunks=data.max_graded_chunks,
        )
        cfg = await load_crag_config()
    except Exception:
        raise HTTPException(status_code=503, detail="Database unavailable")
    return _crag_config_to_schema(cfg)


@router.get(
    "/faq",
    response_model=FaqSettings,
    summary="Получить настройки FAQ-матчера",
)
async def get_faq_settings() -> FaqSettings:
    # load_faq_threshold не бросает: при недоступной БД отдаёт env/дефолт.
    return FaqSettings(similarity_threshold=await load_faq_threshold())


@router.put(
    "/faq",
    response_model=FaqSettings,
    summary="Обновить настройки FAQ-матчера",
)
async def update_faq_settings(
    data: FaqSettingsUpdate,
    service: SettingsService = Depends(get_settings_service),
) -> FaqSettings:
    """Меняет порог FAQ. Бот подхватывает значение на следующем вопросе —
    без рестарта, как у CRAG."""
    try:
        await service.update_faq_settings(similarity_threshold=data.similarity_threshold)
        threshold = await load_faq_threshold()
    except Exception:
        raise HTTPException(status_code=503, detail="Database unavailable")
    # В процессе API свой экземпляр матчера — обновляем и его.
    get_faq_matcher().threshold = threshold
    return FaqSettings(similarity_threshold=threshold)
