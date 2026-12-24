import logging
from typing import List, cast

from google import genai
from google.genai import types

from config.instance import get_setting
from llm.profiles import LLMProfiles
from llm.providers.gemini import embedding_usage, finish_gemini, reserve_gemini
from llm.token_budget import reserve_embedding_batch, settle_embedding_batch

logger = logging.getLogger(__name__)

GEMINI_EMBEDDING_DIMS: dict[str, int] = {
    "gemini-embedding-2-preview": 768,
    "text-embedding-004": 768,
}


class GeminiLLM:
    """LLM-адаптер для LightRAG на базе Google Gemini."""

    def __init__(self, api_key: str, model: str = "gemini-2.5-flash-lite") -> None:
        self.model = model
        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                base_url=get_setting("GEMINI_BASE_URL"),
                timeout=int(float(get_setting("GEMINI_TIMEOUT_SECONDS", "60")) * 1000),
            ),
        )
        self.profile = LLMProfiles.GRAPH

    async def aclose(self) -> None:
        await self.client.aio.aclose()
        self.client.close()

    async def __call__(self, prompt: str, **kwargs) -> str:
        try:
            # If there's a system prompt, we might need to handle it.
            # In google-genai, system instructions can be passed via config.
            system_prompt = kwargs.get("system_prompt")
            config = types.GenerateContentConfig(
                temperature=kwargs.get("temperature", self.profile.temperature),
                max_output_tokens=kwargs.get("max_tokens", self.profile.max_tokens),
                http_options=types.HttpOptions(
                    timeout=int(float(self.profile.timeout or 180) * 1000)
                ),
            )

            if system_prompt:
                config.system_instruction = system_prompt

            attempt = await reserve_gemini([prompt], config)
            response = await self.client.aio.models.generate_content(
                model=self.model,
                contents=prompt,
                config=config,
            )
            await finish_gemini(attempt, getattr(response, "usage_metadata", None))
            content = response.text
            return content.strip() if isinstance(content, str) else str(content or "")
        except Exception:
            # Ошибку не глотаем и пустую строку не подставляем: на индексации
            # пустой ответ графового LLM заливает документ без сущностей и
            # связей (в hybrid он потом недостижим), а статус остаётся «успех».
            # Повторы при сбое делает сам LightRAG (#290).
            logger.exception("Ошибка в GeminiLLM")
            raise


class GeminiEmbedding:
    """Embedding-адаптер для LightRAG на базе Google Gemini."""

    def __init__(self, api_key: str, model: str = "gemini-embedding-2-preview") -> None:
        self.model = model
        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                base_url=get_setting("GEMINI_BASE_URL"),
                timeout=int(float(get_setting("GEMINI_TIMEOUT_SECONDS", "60")) * 1000),
            ),
        )
        self.embedding_dim = GEMINI_EMBEDDING_DIMS.get(model, 768)
        self.profile = LLMProfiles.EMBEDDING

    async def aclose(self) -> None:
        await self.client.aio.aclose()
        self.client.close()

    async def __call__(self, texts: List[str]) -> List[List[float]]:
        # Ошибку не глотаем и нулевой вектор не подставляем: в nano_vectordb
        # нулевой запрос даёт NaN-скоры и случайные top-k чанки, а нулевой
        # чанк — NaN-строку, которая до переиндексации попадает в топ-1 (#283).
        # Повторы при сбое делает сам LightRAG.
        try:
            attempt = await reserve_embedding_batch(texts)
            result = await self.client.aio.models.embed_content(
                model=self.model,
                contents=cast(types.ContentListUnion, texts),
                config=types.EmbedContentConfig(
                    http_options=types.HttpOptions(
                        timeout=int(float(self.profile.timeout or 60) * 1000)
                    ),
                    task_type="RETRIEVAL_DOCUMENT",
                    output_dimensionality=self.embedding_dim,
                ),
            )
        except Exception as e:
            logger.error(f"Error in GeminiEmbedding: {e}")
            raise

        if attempt is not None:
            await settle_embedding_batch(attempt, embedding_usage(result, len(texts)))
        embeddings = [emb.values for emb in result.embeddings or []]
        if len(embeddings) != len(texts) or any(not values for values in embeddings):
            raise RuntimeError(
                "GeminiEmbedding: модель вернула не все эмбеддинги "
                f"({len(embeddings)} на {len(texts)} текстов)"
            )
        return [list(values) for values in embeddings if values]
