import json
import logging
from typing import Any, AsyncIterator, Awaitable, Callable, List, Optional
from urllib.parse import urlsplit

import httpx
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import OpenAIEmbeddings
from openai import AsyncOpenAI, OpenAI

from config.instance import get_setting
from llm.base import BaseLLMProvider, LLMResult, LLMUsage, ToolExecutor, ToolSpec
from llm.profiles import LLMProfile, LLMProfiles
from llm.token_budget import (
    current_budget,
    finish_embeddings,
    finish_generation,
    reserve_embeddings,
    reserve_generation,
)

# Максимум раундов «модель -> инструменты -> модель» перед финальным ответом.
_MAX_TOOL_ITERATIONS = 3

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


class OpenAIProvider(BaseLLMProvider):
    def __init__(self) -> None:
        api_key = get_setting("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("Переменная окружения OPENAI_API_KEY не установлена.")

        self.model_name = get_setting("OPENAI_MODEL", "gpt-4o-mini")
        self.temperature = float(get_setting("OPENAI_TEMPERATURE", "0.2"))
        self.max_tokens = int(get_setting("OPENAI_MAX_TOKENS", "1024"))
        self.timeout_seconds = float(get_setting("OPENAI_TIMEOUT_SECONDS", "60"))
        self.proxy_url = get_setting("OPENAI_SOCKS5_PROXY")

        self._async_http_client: httpx.AsyncClient | None = None
        self._sync_http_client: httpx.Client | None = None
        if self.proxy_url:
            try:
                self._async_http_client = httpx.AsyncClient(proxy=self.proxy_url)
                self._sync_http_client = httpx.Client(proxy=self.proxy_url)
            except ImportError as exc:
                raise RuntimeError(
                    "OPENAI_SOCKS5_PROXY задан, но не установлена "
                    "SOCKS-поддержка для httpx. "
                    'Установите зависимость: pip install "httpx[socks]"'
                ) from exc
            except Exception as exc:
                raise RuntimeError(
                    "Не удалось инициализировать SOCKS5 прокси для OpenAI. "
                    "Проверьте OPENAI_SOCKS5_PROXY (пример: socks5://user:pass@host:1080)."
                ) from exc

        client_kwargs: dict[str, Any] = {
            "api_key": api_key,
            "base_url": get_setting("OPENAI_BASE_URL"),
            "timeout": self.timeout_seconds,
        }
        if self._async_http_client is not None:
            client_kwargs["http_client"] = self._async_http_client

        self.client = AsyncOpenAI(
            **client_kwargs,
        )
        logger.info(
            "OpenAI провайдер инициализирован (модель: %s, timeout: %ss, proxy: %s)",
            self.model_name,
            self.timeout_seconds,
            _mask_proxy_url(self.proxy_url),
        )

    def _resolve_params(self, profile: Optional[LLMProfile]) -> tuple[float, int, float]:
        temperature = (
            profile.temperature
            if profile and profile.temperature is not None
            else self.temperature
        )
        max_tokens = (
            profile.max_tokens
            if profile and profile.max_tokens is not None
            else self.max_tokens
        )
        timeout = (
            profile.timeout
            if profile and profile.timeout is not None
            else self.timeout_seconds
        )
        return temperature, max_tokens, timeout

    def _transport(self) -> AsyncOpenAI:
        return (
            self.client.with_options(max_retries=0)
            if current_budget.get()
            else self.client
        )

    async def generate_with_usage(
        self,
        messages: List[BaseMessage],
        profile: Optional[LLMProfile] = None,
        **kwargs,
    ) -> LLMResult:
        openai_messages: Any = [self._to_openai_message(m) for m in messages]
        temperature, max_tokens, timeout = self._resolve_params(profile)

        attempt = await reserve_generation(openai_messages, {"max_tokens": max_tokens})
        try:
            completion = await self._transport().responses.create(
                model=self.model_name,
                input=openai_messages,
                max_output_tokens=max_tokens,
                temperature=temperature,
                timeout=timeout,
            )
        except Exception:
            logger.exception(
                "Ошибка запроса к OpenAI (proxy=%s)",
                _mask_proxy_url(self.proxy_url),
            )
            raise

        await finish_generation(attempt, getattr(completion, "usage", None))
        content: Any = completion.output_text
        text = content.strip() if isinstance(content, str) else str(content or "")

        usage = LLMUsage()
        raw_usage = getattr(completion, "usage", None)
        if raw_usage is not None:
            usage = _usage_from_openai_metadata(raw_usage)

        return LLMResult(text=text, usage=usage)

    async def generate_stream(
        self,
        messages: List[BaseMessage],
        profile: Optional[LLMProfile] = None,
        **kwargs,
    ) -> AsyncIterator[str]:
        openai_messages: Any = [self._to_openai_message(m) for m in messages]
        temperature, max_tokens, timeout = self._resolve_params(profile)

        attempt = await reserve_generation(openai_messages, {"max_tokens": max_tokens})
        try:
            async with self._transport().responses.stream(
                model=self.model_name,
                input=openai_messages,
                max_output_tokens=max_tokens,
                temperature=temperature,
                timeout=timeout,
            ) as stream:
                async for event in stream:
                    if getattr(event, "type", None) == "response.output_text.delta":
                        delta = getattr(event, "delta", "")
                        if delta:
                            yield delta
                    elif getattr(event, "type", None) == "response.completed":
                        await finish_generation(
                            attempt,
                            getattr(getattr(event, "response", None), "usage", None),
                        )
        except Exception:
            logger.exception(
                "Ошибка стриминга OpenAI (proxy=%s)",
                _mask_proxy_url(self.proxy_url),
            )
            raise

    async def generate_stream_with_usage(
        self,
        messages: List[BaseMessage],
        profile: Optional[LLMProfile] = None,
        on_delta: Callable[[str], Awaitable[None]] | None = None,
        **kwargs,
    ) -> LLMResult:
        openai_messages: Any = [self._to_openai_message(m) for m in messages]
        temperature, max_tokens, timeout = self._resolve_params(profile)

        chunks: list[str] = []
        usage = LLMUsage()
        attempt = await reserve_generation(openai_messages, {"max_tokens": max_tokens})
        try:
            async with self._transport().responses.stream(
                model=self.model_name,
                input=openai_messages,
                max_output_tokens=max_tokens,
                temperature=temperature,
                timeout=timeout,
            ) as stream:
                async for event in stream:
                    event_type = getattr(event, "type", None)
                    if event_type == "response.output_text.delta":
                        delta = getattr(event, "delta", "")
                        if not delta:
                            continue
                        chunks.append(delta)
                        if on_delta is not None:
                            await on_delta(delta)
                    elif event_type == "response.completed":
                        response = getattr(event, "response", None)
                        raw_usage = getattr(response, "usage", None)
                        await finish_generation(attempt, raw_usage)
                        if raw_usage is not None:
                            usage = _usage_from_openai_metadata(raw_usage)
        except Exception:
            logger.exception(
                "Ошибка стриминга OpenAI (proxy=%s)",
                _mask_proxy_url(self.proxy_url),
            )
            raise

        return LLMResult(text="".join(chunks).strip(), usage=usage)

    async def _run_responses_stream(
        self,
        input_list: list[Any],
        openai_tools: list[dict[str, Any]] | None,
        temperature: float,
        max_tokens: int,
        timeout: float,
        on_delta: Callable[[str], Awaitable[None]] | None,
        required_tool: str | None = None,
    ) -> tuple[str, list[Any], LLMUsage]:
        """Один раунд стриминга Responses API.

        Возвращает (текст ответа, список function_call-элементов, usage).
        Текстовые дельты стримятся в on_delta сразу: при вызове функции модель
        не эмитит output_text, поэтому преждевременного текста не будет.
        """
        text_chunks: list[str] = []
        usage = LLMUsage()
        stream_kwargs: dict[str, Any] = {
            "model": self.model_name,
            "input": input_list,
            "max_output_tokens": max_tokens,
            "temperature": temperature,
            "timeout": timeout,
        }
        if openai_tools:
            stream_kwargs["tools"] = openai_tools
            if required_tool:
                stream_kwargs["tool_choice"] = {"type": "function", "name": required_tool}

        attempt = await reserve_generation(
            input_list,
            {
                "max_tokens": max_tokens,
                "tools": openai_tools or [],
                "tool_choice": stream_kwargs.get("tool_choice"),
            },
        )
        try:
            async with self._transport().responses.stream(**stream_kwargs) as stream:
                async for event in stream:
                    if getattr(event, "type", None) == "response.output_text.delta":
                        delta = getattr(event, "delta", "")
                        if not delta:
                            continue
                        text_chunks.append(delta)
                        if on_delta is not None:
                            await on_delta(delta)
                final_response = await stream.get_final_response()
        except Exception:
            logger.exception(
                "Ошибка tool-стриминга OpenAI (proxy=%s)",
                _mask_proxy_url(self.proxy_url),
            )
            raise

        raw_usage = getattr(final_response, "usage", None)
        await finish_generation(attempt, raw_usage)
        if raw_usage is not None:
            usage = _usage_from_openai_metadata(raw_usage)

        function_calls = [
            item
            for item in (getattr(final_response, "output", None) or [])
            if getattr(item, "type", None) == "function_call"
        ]
        return "".join(text_chunks).strip(), function_calls, usage

    async def generate_with_tools(
        self,
        messages: List[BaseMessage],
        tools: List[ToolSpec],
        tool_executor: ToolExecutor,
        profile: Optional[LLMProfile] = None,
        on_delta: Callable[[str], Awaitable[None]] | None = None,
        **kwargs,
    ) -> LLMResult:
        input_list: list[Any] = [self._to_openai_message(m) for m in messages]
        openai_tools = [tool_spec_to_openai(t) for t in tools]
        temperature, max_tokens, timeout = self._resolve_params(profile)
        usage = LLMUsage()

        for iteration in range(_MAX_TOOL_ITERATIONS):
            required = kwargs.get("required_tool") if iteration == 0 else None
            extra = {"required_tool": required} if required else {}
            text, function_calls, usage = await self._run_responses_stream(
                input_list,
                openai_tools,
                temperature,
                max_tokens,
                timeout,
                on_delta,
                **extra,
            )
            if not function_calls:
                return LLMResult(text=text, usage=usage)

            for call in function_calls:
                arguments = getattr(call, "arguments", "") or "{}"
                input_list.append(
                    {
                        "type": "function_call",
                        "call_id": call.call_id,
                        "name": call.name,
                        "arguments": arguments,
                    }
                )
                try:
                    parsed_args = json.loads(arguments) if arguments else {}
                except json.JSONDecodeError:
                    logger.warning(
                        "OpenAI: не удалось разобрать аргументы вызова %s: %r",
                        call.name,
                        arguments,
                    )
                    parsed_args = {}
                result = await tool_executor(call.name, parsed_args)
                input_list.append(
                    {
                        "type": "function_call_output",
                        "call_id": call.call_id,
                        "output": result,
                    }
                )

        # Лимит итераций исчерпан — финальный ответ без инструментов.
        logger.warning(
            "OpenAI: достигнут лимит tool-итераций, финализирую без инструментов"
        )
        text, _, usage = await self._run_responses_stream(
            input_list, None, temperature, max_tokens, timeout, on_delta
        )
        return LLMResult(text=text, usage=usage)

    def get_embeddings_model(self) -> Any:
        if current_budget.get() is not None:
            return _QuestionEmbeddings(self._sync_http_client)
        embedding_kwargs: dict[str, Any] = {
            "api_key": get_setting("OPENAI_API_KEY"),
            "base_url": get_setting("OPENAI_BASE_URL"),
            "model": get_setting("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
            "request_timeout": float(LLMProfiles.EMBEDDING.timeout or 60),
        }
        if self._sync_http_client is not None:
            embedding_kwargs["http_client"] = self._sync_http_client

        return OpenAIEmbeddings(
            **embedding_kwargs,
        )

    @staticmethod
    def _to_openai_message(message: BaseMessage) -> dict[str, str]:
        if isinstance(message, SystemMessage):
            role = "system"
        elif isinstance(message, AIMessage):
            role = "assistant"
        elif isinstance(message, HumanMessage):
            role = "user"
        else:
            role = "user"

        content = (
            message.content if isinstance(message.content, str) else str(message.content)
        )
        return {"role": role, "content": content}


class _QuestionEmbeddings:
    """Keep usage and attempt boundaries visible for FAQ questions."""

    def __init__(self, http_client: httpx.Client | None):
        self.http_client = http_client

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        client = OpenAI(
            api_key=get_setting("OPENAI_API_KEY"),
            base_url=get_setting("OPENAI_BASE_URL"),
            timeout=float(LLMProfiles.EMBEDDING.timeout or 60),
            http_client=self.http_client,
            max_retries=0,
        )
        try:
            attempt = reserve_embeddings(texts)
            response = client.embeddings.create(
                model=get_setting("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
                input=texts,
            )
            finish_embeddings(attempt, getattr(response.usage, "total_tokens", None))
            return [item.embedding for item in response.data]
        finally:
            if self.http_client is None:
                client.close()


def tool_spec_to_openai(tool: ToolSpec) -> dict[str, Any]:
    """ToolSpec -> формат функции OpenAI Responses API (плоский, без вложения)."""
    return {
        "type": "function",
        "name": tool.name,
        "description": tool.description,
        "parameters": tool.parameters,
    }


def _usage_from_openai_metadata(raw_usage: Any) -> LLMUsage:
    input_tokens = (
        getattr(raw_usage, "input_tokens", None)
        or getattr(raw_usage, "prompt_tokens", None)
        or 0
    )
    output_tokens = (
        getattr(raw_usage, "output_tokens", None)
        or getattr(raw_usage, "completion_tokens", None)
        or 0
    )
    total_tokens = getattr(raw_usage, "total_tokens", None) or (
        int(input_tokens) + int(output_tokens)
    )
    return LLMUsage(
        prompt_tokens=int(input_tokens),
        completion_tokens=int(output_tokens),
        total_tokens=int(total_tokens),
    )
