from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from db.postgres.models import Settings


@dataclass(frozen=True)
class RateLimitSettingsValues:
    system_requests_per_day: int = 50
    user_requests_per_day: int = 5
    user_requests_per_minute: int = 2


class SettingsService:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def get_rate_limit_settings(self) -> RateLimitSettingsValues:
        settings = await self._get_many(
            [
                "rate_limit_system_requests_per_day",
                "rate_limit_user_requests_per_day",
                "rate_limit_user_requests_per_minute",
            ]
        )
        defaults = RateLimitSettingsValues()
        return RateLimitSettingsValues(
            system_requests_per_day=self._int_value(
                settings.get("rate_limit_system_requests_per_day"),
                defaults.system_requests_per_day,
            ),
            user_requests_per_day=self._int_value(
                settings.get("rate_limit_user_requests_per_day"),
                defaults.user_requests_per_day,
            ),
            user_requests_per_minute=self._int_value(
                settings.get("rate_limit_user_requests_per_minute"),
                defaults.user_requests_per_minute,
            ),
        )

    async def update_rate_limit_settings(
        self,
        system_requests_per_day: int,
        user_requests_per_day: int,
    ) -> RateLimitSettingsValues:
        await self._upsert(
            "rate_limit_system_requests_per_day",
            str(system_requests_per_day),
            "Количество запросов в день для всей системы",
        )
        await self._upsert(
            "rate_limit_user_requests_per_day",
            str(user_requests_per_day),
            "Количество запросов в день для одного пользователя",
        )
        await self.session.commit()
        return await self.get_rate_limit_settings()

    async def get_crag_raw(self) -> dict[str, str]:
        """Сырые значения CRAG-настроек из БД (только присутствующие ключи)."""
        settings = await self._get_many(
            [
                "crag_enabled",
                "crag_relevance_threshold",
                "crag_min_chunks",
                "crag_allow_refine",
                "crag_use_faculty_table",
                "crag_max_graded_chunks",
            ]
        )
        return {key: setting.value for key, setting in settings.items()}

    async def update_crag_settings(
        self,
        *,
        enabled: bool,
        relevance_threshold: float,
        min_chunks: int,
        allow_refine: bool,
        use_faculty_table: bool,
        max_graded_chunks: int,
    ) -> None:
        await self._upsert(
            "crag_enabled",
            "true" if enabled else "false",
            "CRAG: включён ли корректирующий RAG",
        )
        await self._upsert(
            "crag_relevance_threshold",
            str(relevance_threshold),
            "CRAG: порог релевантности чанка (0..1)",
        )
        await self._upsert(
            "crag_min_chunks",
            str(min_chunks),
            "CRAG: минимум чанков после фильтра до попытки доретрива",
        )
        await self._upsert(
            "crag_allow_refine",
            "true" if allow_refine else "false",
            "CRAG: разрешить переформулировку запроса и доретрив",
        )
        await self._upsert(
            "crag_use_faculty_table",
            "true" if use_faculty_table else "false",
            "CRAG: авторитетная фильтрация по таблице факультетов",
        )
        await self._upsert(
            "crag_max_graded_chunks",
            str(max_graded_chunks),
            "CRAG: максимум чанков, отправляемых на LLM-грейдинг",
        )
        await self.session.commit()

    async def update_faq_settings(self, *, similarity_threshold: float) -> None:
        await self._upsert(
            "faq_similarity_threshold",
            str(similarity_threshold),
            "FAQ: порог косинусного сходства для срабатывания матчера (0..1)",
        )
        await self.session.commit()

    async def get_value(self, key: str) -> str | None:
        """Значение произвольной настройки по ключу (или None, если её нет)."""
        result = await self.session.execute(select(Settings).where(Settings.key == key))
        setting = result.scalar_one_or_none()
        return setting.value if setting is not None else None

    async def set_value(self, key: str, value: str, description: str = "") -> None:
        """Записывает произвольную настройку по ключу (upsert + commit)."""
        await self._upsert(key, value, description)
        await self.session.commit()

    async def _get_many(self, keys: list[str]) -> dict[str, Settings]:
        result = await self.session.execute(
            select(Settings).where(Settings.key.in_(keys))
        )
        return {setting.key: setting for setting in result.scalars().all()}

    async def _upsert(self, key: str, value: str, description: str) -> None:
        result = await self.session.execute(select(Settings).where(Settings.key == key))
        setting = result.scalar_one_or_none()
        if setting is None:
            self.session.add(Settings(key=key, value=value, description=description))
            return

        setting.value = value
        setting.description = description

    @staticmethod
    def _int_value(setting: Settings | None, default: int) -> int:
        if setting is None:
            return default
        try:
            return int(setting.value)
        except ValueError:
            return default
