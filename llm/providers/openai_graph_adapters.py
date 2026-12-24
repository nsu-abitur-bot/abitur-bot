import logging
from typing import Any, List
from urllib.parse import urlsplit

import httpx
from openai import AsyncOpenAI

from config.instance import get_setting
from llm.profiles import LLMProfiles
from llm.token_budget import (
    current_budget,
    finish_generation,
    reserve_embedding_batch,
    reserve_generation,
    settle_embedding_batch,
)

logger = logging.getLogger(__name__)


def _mask_proxy_url(proxy_url: str | None) -> str:
    if not proxy_url:
        return "disabled"
    try:
        parsed = urlsplit(proxy_url)
        host = parsed.hostname or "unknown-host"
        port = parsed.port or "unknown-port"
        username = parsed.username
        credentials = f"{username}:***@" if username else ""
        return f"{parsed.scheme}://{credentials}{host}:{port}"
    except Exception:
        return "invalid-proxy-url"


# Размерности для стандартных моделей эмбеддингов OpenAI
OPENAI_EMBEDDING_DIMS: dict[str, int] = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
}


class OpenAILLM:
    """LLM-адаптер для LightRAG на базе OpenAI."""

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        proxy_url: str | None = None,
    ) -> None:
        self.model = model
        self.profile = LLMProfiles.GRAPH
        self._async_http_client: httpx.AsyncClient | None = None
        effective_proxy = proxy_url or get_setting("OPENAI_SOCKS5_PROXY")

        client_kwargs: dict[str, Any] = {
            "api_key": api_key,
            "base_url": get_setting("OPENAI_BASE_URL"),
            "timeout": float(self.profile.timeout or 120),
        }
        if effective_proxy:
            try:
                self._async_http_client = httpx.AsyncClient(proxy=effective_proxy)
                client_kwargs["http_client"] = self._async_http_client
            except Exception as exc:
                raise RuntimeError(
                    "Не удалось инициализировать SOCKS5 прокси "
                    "для OpenAI графового LLM. "
                    "Проверьте OPENAI_SOCKS5_PROXY (пример: socks5://user:pass@host:1080)."
                ) from exc

        self.client = AsyncOpenAI(**client_kwargs)
        logger.info(
            "OpenAILLM инициализирован (model=%s, proxy=%s)",
            self.model,
            _mask_proxy_url(effective_proxy),
        )

    async def aclose(self) -> None:
        await self.client.close()

    async def __call__(self, prompt: str, **kwargs) -> str:
        try:
            messages: Any = []
            if kwargs.get("system_prompt"):
                messages.append({"role": "system", "content": kwargs["system_prompt"]})
            messages.append({"role": "user", "content": prompt})

            maximum = int(kwargs.get("max_tokens", self.profile.max_tokens or 2000))
            client = (
                self.client.with_options(max_retries=0)
                if current_budget.get()
                else self.client
            )
            attempt = await reserve_generation(messages, {"max_tokens": maximum})
            response = await client.responses.create(
                model=self.model,
                input=messages,
                max_output_tokens=maximum,
                temperature=float(
                    kwargs.get("temperature", self.profile.temperature or 0.2)
                ),
            )

            await finish_generation(attempt, getattr(response, "usage", None))
            return response.output_text.strip()
        except Exception:
            # Ошибку не глотаем и пустую строку не подставляем: на индексации
            # пустой ответ графового LLM заливает документ без сущностей и
            # связей (в hybrid он потом недостижим), а статус остаётся «успех».
            # Повторы при сбое делает сам LightRAG (#290).
            logger.exception("Ошибка в OpenAILLM")
            raise


class OpenAIEmbedding:
    """Embedding-адаптер для LightRAG на базе OpenAI."""

    def __init__(
        self,
        api_key: str,
        model: str = "text-embedding-3-small",
        proxy_url: str | None = None,
    ) -> None:
        self.model = model
        self.profile = LLMProfiles.EMBEDDING
        self._async_http_client: httpx.AsyncClient | None = None
        effective_proxy = proxy_url or get_setting("OPENAI_SOCKS5_PROXY")

        client_kwargs: dict[str, Any] = {
            "api_key": api_key,
            "base_url": get_setting("OPENAI_BASE_URL"),
            "timeout": float(self.profile.timeout or 60),
        }
        if effective_proxy:
            try:
                self._async_http_client = httpx.AsyncClient(proxy=effective_proxy)
                client_kwargs["http_client"] = self._async_http_client
            except Exception as exc:
                raise RuntimeError(
                    "Не удалось инициализировать SOCKS5 прокси для OpenAI эмбеддингов. "
                    "Проверьте OPENAI_SOCKS5_PROXY (пример: socks5://user:pass@host:1080)."
                ) from exc

        self.client = AsyncOpenAI(**client_kwargs)
        self.embedding_dim = OPENAI_EMBEDDING_DIMS.get(model, 1536)
        logger.info(
            "OpenAIEmbedding инициализирован (model=%s, proxy=%s)",
            self.model,
            _mask_proxy_url(effective_proxy),
        )

    async def aclose(self) -> None:
        await self.client.close()

    async def __call__(self, texts: List[str]) -> List[List[float]]:
        # Ошибку не глотаем и нулевой вектор не подставляем: в nano_vectordb
        # нулевой запрос даёт NaN-скоры и случайные top-k чанки, а нулевой
        # чанк — NaN-строку, которая до переиндексации попадает в топ-1 (#283).
        # Повторы при сбое делает сам LightRAG.
        try:
            client = (
                self.client.with_options(max_retries=0)
                if current_budget.get()
                else self.client
            )
            attempt = await reserve_embedding_batch(texts)
            response = await client.embeddings.create(
                model=self.model,
                input=texts,
            )
        except Exception as e:
            logger.error(f"Error in OpenAIEmbedding: {e}")
            raise
        await settle_embedding_batch(
            attempt, getattr(getattr(response, "usage", None), "total_tokens", None)
        )
        return [item.embedding for item in response.data]
