import logging
from typing import Any, AsyncIterator, Awaitable, Callable, List, Optional, cast

from google import genai
from google.genai import types
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from config.instance import get_setting
from llm.base import BaseLLMProvider, LLMResult, LLMUsage, ToolExecutor, ToolSpec
from llm.profiles import LLMProfile
from llm.token_budget import (
    current_budget,
    finish_embeddings,
    reserve_embeddings,
    reserve_generation,
)

logger = logging.getLogger(__name__)

# Максимум раундов «модель -> инструменты -> модель» перед финальным ответом.
_MAX_TOOL_ITERATIONS = 3


async def reserve_gemini(
    contents: list[Any], config: types.GenerateContentConfig
) -> int | None:
    if current_budget.get() is None:
        return None
    settings = config.model_dump(mode="json", exclude={"http_options"}, exclude_none=True)
    if config.max_output_tokens is None:
        config.max_output_tokens = 1024
    if config.http_options is None:
        config.http_options = types.HttpOptions()
    config.http_options.retry_options = types.HttpRetryOptions(attempts=1)
    config.automatic_function_calling = types.AutomaticFunctionCallingConfig(disable=True)
    messages = [
        item.model_dump(mode="json", exclude_none=True)
        if isinstance(item, types.Content)
        else item
        for item in contents
    ]
    return await reserve_generation(
        messages, {**settings, "max_tokens": config.max_output_tokens}
    )


async def finish_gemini(attempt: int | None, raw: Any) -> None:
    budget = current_budget.get()
    inputs = getattr(raw, "prompt_token_count", None)
    total = getattr(raw, "total_token_count", None)
    if (
        budget
        and attempt is not None
        and type(inputs) is int
        and type(total) is int
        and total >= inputs > 0
    ):
        # Include thinking tokens as well as visible candidates.
        await budget.settle(attempt, inputs, total - inputs, 0)


def embedding_usage(response: Any, expected: int) -> int | None:
    items = getattr(response, "embeddings", None) or []
    if len(items) != expected:
        return None
    total = 0
    for item in items:
        count = getattr(getattr(item, "statistics", None), "token_count", None)
        if not isinstance(count, (int, float)) or count <= 0 or int(count) != count:
            return None
        total += int(count)
    return total


class GeminiProvider(BaseLLMProvider):
    def __init__(self) -> None:
        api_key = get_setting("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("Переменная окружения GEMINI_API_KEY не установлена.")

        self.model_name = get_setting("GEMINI_MODEL", "gemini-3.1-flash-lite-preview")
        self.temperature = float(get_setting("GEMINI_TEMPERATURE", "0.2"))

        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                base_url=get_setting("GEMINI_BASE_URL"),
                timeout=int(float(get_setting("GEMINI_TIMEOUT_SECONDS", "60")) * 1000),
            ),
        )

        logger.info(
            "Gemini провайдер инициализирован (модель: %s)",
            self.model_name,
        )

    def _build_request(
        self,
        messages: List[BaseMessage],
        profile: Optional[LLMProfile],
    ) -> tuple[list[dict[str, Any]], types.GenerateContentConfig]:
        system_instruction = None
        gemini_messages: list[dict[str, Any]] = []

        for msg in messages:
            if isinstance(msg, SystemMessage):
                system_instruction = str(msg.content)
            elif isinstance(msg, AIMessage):
                gemini_messages.append(
                    {"role": "model", "parts": [{"text": str(msg.content)}]}
                )
            elif isinstance(msg, HumanMessage):
                gemini_messages.append(
                    {"role": "user", "parts": [{"text": str(msg.content)}]}
                )
            else:
                gemini_messages.append(
                    {"role": "user", "parts": [{"text": str(msg.content)}]}
                )

        temperature = (
            profile.temperature
            if profile and profile.temperature is not None
            else self.temperature
        )
        max_tokens = profile.max_tokens if profile else None

        config = types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=max_tokens,
            http_options=types.HttpOptions(
                timeout=int(
                    float(
                        profile.timeout
                        if profile and profile.timeout
                        else get_setting("GEMINI_TIMEOUT_SECONDS", "60")
                    )
                    * 1000
                )
            ),
        )
        if system_instruction:
            config.system_instruction = system_instruction

        return gemini_messages, config

    async def generate_with_usage(
        self,
        messages: List[BaseMessage],
        profile: Optional[LLMProfile] = None,
        **kwargs,
    ) -> LLMResult:
        gemini_messages, config = self._build_request(messages, profile)

        attempt = await reserve_gemini(gemini_messages, config)
        response = await self.client.aio.models.generate_content(
            model=self.model_name,
            contents=cast(types.ContentListUnion, gemini_messages),
            config=config,
        )

        await finish_gemini(attempt, getattr(response, "usage_metadata", None))
        content = response.text
        text = content.strip() if isinstance(content, str) else str(content or "")

        usage = LLMUsage()
        raw_usage = getattr(response, "usage_metadata", None)
        if raw_usage is not None:
            usage = _usage_from_gemini_metadata(raw_usage)

        return LLMResult(text=text, usage=usage)

    async def generate_stream(
        self,
        messages: List[BaseMessage],
        profile: Optional[LLMProfile] = None,
        **kwargs,
    ) -> AsyncIterator[str]:
        gemini_messages, config = self._build_request(messages, profile)

        attempt = await reserve_gemini(gemini_messages, config)
        last_usage = None
        stream = await self.client.aio.models.generate_content_stream(
            model=self.model_name,
            contents=cast(types.ContentListUnion, gemini_messages),
            config=config,
        )
        async for chunk in stream:
            last_usage = getattr(chunk, "usage_metadata", None) or last_usage
            text = getattr(chunk, "text", None)
            if text:
                yield text
        await finish_gemini(attempt, last_usage)

    async def generate_stream_with_usage(
        self,
        messages: List[BaseMessage],
        profile: Optional[LLMProfile] = None,
        on_delta: Callable[[str], Awaitable[None]] | None = None,
        **kwargs,
    ) -> LLMResult:
        gemini_messages, config = self._build_request(messages, profile)

        chunks: list[str] = []
        usage = LLMUsage()
        attempt = await reserve_gemini(gemini_messages, config)
        last_usage = None
        stream = await self.client.aio.models.generate_content_stream(
            model=self.model_name,
            contents=cast(types.ContentListUnion, gemini_messages),
            config=config,
        )
        async for chunk in stream:
            raw_usage = getattr(chunk, "usage_metadata", None)
            if raw_usage is not None:
                last_usage = raw_usage
                usage = _usage_from_gemini_metadata(raw_usage)

            text = getattr(chunk, "text", None)
            if not text:
                continue
            chunks.append(text)
            if on_delta is not None:
                await on_delta(text)

        await finish_gemini(attempt, last_usage)
        return LLMResult(text="".join(chunks).strip(), usage=usage)

    async def _run_gemini_stream(
        self,
        contents: list[Any],
        config: types.GenerateContentConfig,
        on_delta: Callable[[str], Awaitable[None]] | None,
    ) -> tuple[str, list[Any], list[types.Part], LLMUsage]:
        """Один раунд стриминга Gemini.

        Возвращает (текст, список function_call, parts модельного хода, usage).
        Текстовые части стримятся сразу через on_delta; при вызове функции
        модель не эмитит текст, поэтому преждевременного текста не будет.
        """
        chunks: list[str] = []
        function_calls: list[Any] = []
        model_parts: list[types.Part] = []
        usage = LLMUsage()
        attempt = await reserve_gemini(contents, config)
        last_usage = None

        stream = await self.client.aio.models.generate_content_stream(
            model=self.model_name,
            contents=contents,
            config=config,
        )
        async for chunk in stream:
            raw_usage = getattr(chunk, "usage_metadata", None)
            if raw_usage is not None:
                last_usage = raw_usage
                usage = _usage_from_gemini_metadata(raw_usage)

            for candidate in getattr(chunk, "candidates", None) or []:
                content = getattr(candidate, "content", None)
                for part in getattr(content, "parts", None) or []:
                    function_call = getattr(part, "function_call", None)
                    if function_call is not None:
                        function_calls.append(function_call)
                        model_parts.append(types.Part(function_call=function_call))
                        continue
                    text = getattr(part, "text", None)
                    if text:
                        chunks.append(text)
                        if on_delta is not None:
                            await on_delta(text)

        await finish_gemini(attempt, last_usage)
        return "".join(chunks).strip(), function_calls, model_parts, usage

    async def generate_with_tools(
        self,
        messages: List[BaseMessage],
        tools: List[ToolSpec],
        tool_executor: ToolExecutor,
        profile: Optional[LLMProfile] = None,
        on_delta: Callable[[str], Awaitable[None]] | None = None,
        **kwargs,
    ) -> LLMResult:
        gemini_messages, config = self._build_request(messages, profile)
        config.tools = [tools_to_gemini(tools)]

        contents: list[Any] = list(gemini_messages)
        usage = LLMUsage()

        for iteration in range(_MAX_TOOL_ITERATIONS):
            required = kwargs.get("required_tool") if iteration == 0 else None
            config.tool_config = (
                types.ToolConfig(
                    function_calling_config=types.FunctionCallingConfig(
                        mode="ANY", allowed_function_names=[required]
                    )
                )
                if required
                else None
            )
            text, function_calls, model_parts, usage = await self._run_gemini_stream(
                contents, config, on_delta
            )
            if not function_calls:
                return LLMResult(text=text, usage=usage)

            contents.append(types.Content(role="model", parts=model_parts))
            response_parts: list[types.Part] = []
            for call in function_calls:
                args = dict(call.args) if getattr(call, "args", None) else {}
                result = await tool_executor(call.name, args)
                response_parts.append(
                    types.Part.from_function_response(
                        name=call.name, response={"result": result}
                    )
                )
            contents.append(types.Content(role="user", parts=response_parts))

        # Лимит итераций исчерпан — финальный ответ без инструментов.
        logger.warning(
            "Gemini: достигнут лимит tool-итераций, финализирую без инструментов"
        )
        config.tools = None
        text, _, _, usage = await self._run_gemini_stream(contents, config, on_delta)
        return LLMResult(text=text, usage=usage)

    def get_embeddings_model(self) -> Any:
        return GeminiEmbeddings(self.client)


class GeminiEmbeddings:
    """Воркер для эмбеддингов Gemini, совместимый с FAQMatcher."""

    def __init__(self, client: genai.Client):
        self.client = client
        self.model = get_setting("GEMINI_EMBEDDING_MODEL", "gemini-embedding-2-preview")

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        # google-genai SDK поддерживает пакетную обработку
        attempt = reserve_embeddings(texts)
        response = self.client.models.embed_content(
            model=self.model,
            contents=cast(types.ContentListUnion, texts),
        )
        if attempt is not None:
            finish_embeddings(attempt, embedding_usage(response, len(texts)))
        # response.embeddings — список объектов с полем values
        if not response.embeddings:
            return []
        return [list(e.values or []) for e in response.embeddings]


def tools_to_gemini(tools: List[ToolSpec]) -> types.Tool:
    """ToolSpec[] -> types.Tool с function_declarations (raw JSON Schema)."""
    declarations = [
        types.FunctionDeclaration(
            name=tool.name,
            description=tool.description,
            parameters_json_schema=tool.parameters,
        )
        for tool in tools
    ]
    return types.Tool(function_declarations=declarations)


def _usage_from_gemini_metadata(raw_usage: Any) -> LLMUsage:
    prompt_tokens = int(getattr(raw_usage, "prompt_token_count", 0) or 0)
    completion_tokens = int(getattr(raw_usage, "candidates_token_count", 0) or 0)
    total_tokens = int(
        getattr(raw_usage, "total_token_count", 0) or (prompt_tokens + completion_tokens)
    )
    return LLMUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
    )
