import asyncio
import json
import logging
import re
from contextlib import suppress
from dataclasses import dataclass, field, replace
from html import escape, unescape
from time import perf_counter
from typing import Awaitable, Callable, Optional, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from abbrev.expander import get_abbrev_expander
from config.latency import observation, request_timed, stage, timed
from config.university import identity
from db.postgres.db import AsyncSessionLocal
from db.postgres.services.message import MessageService
from db.postgres.services.message_log import MessageLogService
from db.postgres.services.topic import TopicService
from db.postgres.services.user import UserService
from db.redis.client import HISTORY_LIMIT, RedisClient
from faq.matcher import FAQMatcher, get_faq_matcher, load_faq_threshold
from llm.base import LLMUsage, ToolExecutor, ToolSpec
from llm.factory import get_llm_provider
from llm.profiles import LLMProfiles
from pipeline.prompts import (
    INTENT_PROMPT_TEMPLATE,
    LIGHTRAG_FORMAT_HINT,
    LIGHTRAG_LEVEL_HINT,
    RAG_CONTEXT_NOT_FOUND,
    RAG_CONTEXT_UNAVAILABLE,
    RAG_UNAVAILABLE_ANSWER,
    SOURCES_HINT,
    SYSTEM_PROMPT_BASE,
)
from pipeline.score_guard import (
    SCORES_CLARIFY,
    SCORES_TOOL,
    SCORES_UNAVAILABLE,
    SEATS_CLARIFY,
    SEATS_UNAVAILABLE,
    ScoreGuard,
    is_seat_count_question,
)
from pipeline.study_plans import answer_study_plan
from pipeline.tools import (
    ADMISSION_SCORES_TOOL,
    CONTENT_PROPOSAL_TOOL,
    EDUCATION_PROGRAMS_TOOL,
    default_tool_executor,
)
from pipeline.tools.admission_scores import (
    AdmissionScoresResult,
    normalize_score_arguments,
)
from rag.crag import load_crag_config
from rag.program_comparison import (
    ComparisonEvidence,
    ProgramComparison,
    parse_program_comparison,
)
from rag.retriever import (
    RetrievalError,
    can_query_program_exams,
    query_graph_with_crag,
    query_graph_with_sources,
)

load_dotenv()

logger = logging.getLogger(__name__)


@dataclass
class AnswerTrace:
    """Observed pipeline decisions; never inferred from the answer text."""

    tools_called: list[str] = field(default_factory=list)
    faq_matched: bool = False


@dataclass
class LlmAnswer:
    """Ответ пайплайна: текст и источники, без разметки конкретного канала.

    Разметку накладывает адаптер канала (`bot/formatting.py`): Telegram и MAX
    понимают её по-разному, и пайплайн не должен об этом знать.
    """

    text: str
    sources: list[dict] = field(default_factory=list)
    trace: AnswerTrace = field(default_factory=AnswerTrace)
    history_entry: dict = field(default_factory=dict)
    failed: bool = False

    def __bool__(self) -> bool:
        return bool(self.text)


def _strip_markup(text: str) -> str:
    """Текст без тегов — для истории в Redis и PG (её читает модель, не человек)."""
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"</?p>", "", text, flags=re.IGNORECASE)
    return unescape(re.sub(r"<[^>]+>", "", text)).strip()


RAG_LOG_CONTENT_LIMIT = 12000

# Создаем глобальный экземпляр для переиспользования соединения
_redis_client: Optional[RedisClient] = None

# Реестр фоновых задач (write-операций, intent-классификации и т.п.),
# которые не блокируют возврат ответа пользователю.
# Держим strong-ref, чтобы GC не убил задачу до завершения.
_background_tasks: set[asyncio.Task] = set()


def _spawn_bg(coro) -> None:
    """Запустить корутину как fire-and-forget background-задачу.

    Задача регистрируется в глобальном set, чтобы избежать преждевременной
    очистки сборщиком мусора (см. asyncio.create_task doc warning).
    """
    task = asyncio.create_task(coro)
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)


async def get_redis_client() -> RedisClient:
    """Получает или создает Redis клиент."""
    global _redis_client
    if _redis_client is None:
        _redis_client = RedisClient()
    return _redis_client


async def _save_message_to_pg(
    user_id: int, session_id: str, user_text: str, bot_response: str
) -> None:
    """Сохраняет пару вопрос/ответ в PostgreSQL."""
    try:
        async with AsyncSessionLocal() as db_session:
            user_service = UserService(db_session)
            await user_service.ensure_user_exists(user_id)

            message_service = MessageService(db_session)
            await message_service.create_message(
                user_id=user_id,
                session_id=session_id,
                user_text=user_text,
                bot_response=bot_response,
            )
    except Exception as e:
        logger.error(f"Ошибка сохранения сообщения в PostgreSQL: {e}")


async def _save_log_to_db(
    user_id: int,
    session_id: str,
    message_type: str,
    content: str,
    message_metadata: dict,
    tokens_used: Optional[int] = None,
) -> None:
    """Сохраняет лог в таблицу message_logs."""
    try:
        async with AsyncSessionLocal() as db_session:
            log_service = MessageLogService(db_session)
            await log_service.create_log(
                user_id=user_id,
                session_id=session_id,
                message_type=message_type,
                content=content,
                message_metadata=message_metadata,
                tokens_used=tokens_used,
            )
    except Exception as e:
        logger.error(f"Ошибка сохранения лога в БД: {e}")


@timed("intent_background")
async def _classify_intent_bg(
    expanded_message: str,
    log_entry_id: Optional[int],
    session_id: str,
) -> None:
    """Фоновая классификация topic_id для аналитики.

    Результат используется только для записи в message_logs.update_log_topic,
    на ответ бота не влияет (need_rag всегда True).
    """
    try:
        async with AsyncSessionLocal() as session:
            topic_service = TopicService(session)
            topics = await topic_service.get_all_active_topics()

        topics_list = (
            "\n".join([f"{topic.id}: {topic.label}" for topic in topics])
            if topics
            else "Нет доступных тем."
        )
        valid_topic_ids = {topic.id for topic in topics} if topics else set()

        intent_prompt = INTENT_PROMPT_TEMPLATE.format(topics_list=topics_list)
        intent_messages: list[BaseMessage] = [
            SystemMessage(content=intent_prompt),
            HumanMessage(content=expanded_message),
        ]
        intent_provider = get_llm_provider()
        with stage("intent_model_call"):
            intent_response = await intent_provider.generate(
                intent_messages, profile=LLMProfiles.INTENT
            )

        topic_id = None
        try:
            json_match = re.search(r"(\{.*\})", intent_response, re.DOTALL)
            if json_match:
                parsed = json.loads(json_match.group(1))
            else:
                parsed = json.loads(intent_response)
            topic_id = parsed.get("topic_id")
            if topic_id is not None and topic_id not in valid_topic_ids:
                logger.warning(
                    f"[{session_id}] LLM hallucinated topic_id={topic_id}. Ignoring."
                )
                topic_id = None
        except json.JSONDecodeError:
            logger.warning(
                f"[{session_id}] Failed to parse JSON from intent response: "
                f"{intent_response}"
            )
            return

        if topic_id and log_entry_id:
            try:
                async with AsyncSessionLocal() as session:
                    log_service = MessageLogService(session)
                    await log_service.update_log_topic(log_entry_id, topic_id)
            except Exception as e:
                logger.error(f"[{session_id}] Failed to update topic id in log: {e}")
    except Exception as e:
        logger.warning(f"[{session_id}] Background intent classification error: {e}")


def _build_history_text(history_entries: list[dict], limit: int = 6) -> str:
    """Собирает текст последних N сообщений истории для передачи в RAG-запрос."""
    history_lines = []
    for entry in history_entries[-limit:]:
        role = entry.get("role", "")
        content = entry.get("content", "")
        if not content:
            continue
        history_lines.append(f"{role}: {content}")
    return "\n".join(history_lines).strip()


def _clean_rag_context(rag_context: str) -> str:
    """Убирает из RAG-контекста все виды ссылок, которые LightRAG вставляет,
    чтобы LLM использовала только те URL, что мы передадим явно."""
    # 1. Блок «Источники: ...» и аналогичные до конца строки
    rag_context = re.sub(
        r"(?im)^.*?(?:###\s*)?(?:Источники?|References?|Ссылки):?\s*[^\n]*",
        "",
        rag_context,
    )
    # 2. «Источник информации (https://...)"
    rag_context = re.sub(
        r"\s*Источник\s+информации\s*\([^)]*\)",
        "",
        rag_context,
        flags=re.IGNORECASE,
    )
    # 3. Нумерованные ссылки «[N] https://..."
    rag_context = re.sub(
        r"\n*\[\d+\]\s+https?://\S+",
        "",
        rag_context,
    )
    return rag_context.strip()


def _truncate_log_content(content: str, limit: int = RAG_LOG_CONTENT_LIMIT) -> str:
    if len(content) <= limit:
        return content
    return f"{content[:limit]}\n\n... [truncated {len(content) - limit} chars]"


def _format_rag_response_log(context: str, trace_lines: list[str]) -> str:
    blocks = []
    if trace_lines:
        blocks.append("Трассировка поиска в базе знаний:\n" + "\n".join(trace_lines))
    blocks.append("Ответ базы знаний:\n" + context)
    return _truncate_log_content("\n\n".join(blocks))


# Блок «Источники» в прошлых ответах ассистента: в историю он попадал целиком,
# и модель начинала копировать ссылки из него.
_SOURCES_BLOCK_RE = re.compile(
    r"\n?(?:<br>|<b>|###\s*|\*+\s*)*\s*"
    r"(?:Источники|Источник|References|Ссылки)(?:\s+информации)?:?\s*"
    r"(?:</b>|\*+)*\s*(?:\n|<a)[\s\S]*",
    re.IGNORECASE,
)
# Ссылка целиком — вырезаем из истории.
_ANCHOR_RE = re.compile(r"<a\s+href=[^>]+>.*?</a>")
# Ссылка, от которой оставляем только текст: свои источники приклеивает канал.
_ANCHOR_TEXT_RE = re.compile(
    r"<a\s+[^>]*href=[\"\'][^\"\']+[\"\'][^>]*>(.*?)</a>",
    re.IGNORECASE,
)


StreamCallback = Callable[[str], Awaitable[None]]
StatusCallback = Callable[[str], Awaitable[None]]

STATUS_FAQ_LOOKUP = "🔎 Поиск готового ответа…"
STATUS_INTENT = "🧭 Анализ вопроса…"
STATUS_RAG = "📚 Поиск в базе знаний…"
STATUS_GENERATING = "✍️ Готовлю ответ…"


@dataclass
class _Ctx:
    """То, что нужно каждому шагу: кому отвечаем и куда писать логи."""

    session_id: str
    user_id: int
    log_entry_id: Optional[int] = None
    status_callback: Optional[StatusCallback] = None
    trace: AnswerTrace = field(default_factory=AnswerTrace)
    score_query: dict | None = None
    failed: bool = False
    # Начало обработки вопроса (perf_counter): по нему в llm_response
    # пишется latency_ms для агрегатов наблюдаемости (#242).
    started_monotonic: float = field(default_factory=perf_counter)

    def latency_ms(self) -> float:
        """Сколько прошло от начала обработки вопроса до текущего момента."""
        return round((perf_counter() - self.started_monotonic) * 1000, 1)

    def remember_score_scope(self, scope: dict) -> None:
        self.score_query = scope

    @timed("tool_execution")
    async def execute_tool(self, name: str, args: dict) -> str:
        self.trace.tools_called.append(name)
        output = await default_tool_executor(name, args)
        if isinstance(output, AdmissionScoresResult) and output.status in ("ok", "empty"):
            self.score_query = output.scope or dict(args)
        return output

    async def emit_status(self, text: str) -> None:
        """Промежуточный статус пользователю. Сбой колбэка не ломает ответ."""
        if self.status_callback is None:
            return
        try:
            await self.status_callback(text)
        except Exception as exc:
            logger.warning(f"[{self.session_id}] status_callback error: {exc}")

    def log(self, message_type: str, content: str, **metadata) -> None:
        """Запись в аналитический лог, fire-and-forget."""
        tokens_used = metadata.pop("tokens_used", None)
        _spawn_bg(
            _save_log_to_db(
                user_id=self.user_id,
                session_id=self.session_id,
                message_type=message_type,
                content=content,
                message_metadata=metadata,
                tokens_used=tokens_used,
            )
        )


@dataclass
class _RagResult:
    """Что база знаний дала для промпта.

    `failed` отличает сбой поиска от пустого результата: при пустом модель
    отвечает «не нашёл», при сбое пользователь получает «сервис недоступен».
    """

    context: str
    sources: list[dict] = field(default_factory=list)
    failed: bool = False
    answer: str | None = None
    generation_question: str | None = None
    comparison: ComparisonEvidence | None = None


class _ProgramQuestion(TypedDict, total=False):
    program_question: str


@dataclass
class _Postprocessed:
    """Готовый ответ и то, что от него пишем в лог.

    `log_text` отличается от `text`: в лог идёт ответ до вычистки артефактов,
    чтобы по логу было видно, что именно вернула модель.
    """

    text: str
    sources: list[dict]
    log_text: str


def _expand_abbrevs(message: str, session_id: str) -> str:
    """Раскрывает аббревиатуры: «ФИТ» → «ФИТ (Факультет информационных...)».

    Нужно и FAQ-матчеру, и поиску: без раскрытия «ФИТ» не находит документы,
    где написано полное название.
    """
    try:
        return get_abbrev_expander().expand(message)
    except Exception as exc:
        logger.warning(f"[{session_id}] abbrev expander error: {exc}")
        return message


async def _await_faq(
    task: "asyncio.Task[Optional[str]]", session_id: str
) -> Optional[str]:
    try:
        return await task
    except Exception as e:
        logger.warning(f"[{session_id}] FAQ matcher error: {e}")
        return None


@timed("faq")
async def _match_faq(matcher: FAQMatcher, message: str) -> Optional[str]:
    """FAQ-матч с актуальным порогом.

    Порог читается перед каждым вопросом (значение из админки поверх
    env-дефолта, как у CRAG), чтобы смена настройки действовала без
    рестарта бота. load_faq_threshold не бросает исключений: при сбое БД
    остаётся env/дефолт, и дешёвый слой продолжает работать.
    """
    matcher.threshold = await load_faq_threshold()
    return await matcher.match_async(message)


@timed("history")
async def _await_history(task: "asyncio.Task[list]", session_id: str) -> list:
    try:
        return await task
    except Exception as e:
        logger.warning(f"[{session_id}] Redis get_history error: {e}")
        return []


@timed("history_write")
async def _remember_message(
    redis_client: RedisClient, session_id: str, entry: dict[str, str]
) -> None:
    """Пишет реплику в историю. Сбой Redis не должен ронять ответ.

    История — вспомогательный контекст: без неё бот всё равно может ответить
    на текущий вопрос, поэтому ошибку записи только логируем.
    """
    try:
        await redis_client.add_message(session_id, entry)
    except Exception as e:
        logger.warning(
            f"[{session_id}] Redis add_message error, continuing without history: {e}"
        )


def _history_before_question(history_entries: list[dict], question: str) -> list[dict]:
    """История без текущего вопроса: он уже записан в Redis до чтения истории.

    Вопрос в промпт добавляется отдельно и всегда последним, поэтому из
    истории его убираем, иначе модель увидит его дважды. Ищем только среди
    реплик после последнего ответа ассистента: более ранний такой же вопрос —
    часть переписки, а не текущий.
    """
    last_answer = max(
        (i for i, e in enumerate(history_entries) if e.get("role") == "assistant"),
        default=-1,
    )
    for i in range(len(history_entries) - 1, last_answer, -1):
        entry = history_entries[i]
        if entry.get("role") == "user" and entry.get("content") == question:
            return history_entries[:i] + history_entries[i + 1 :]
    return list(history_entries)


@timed("retrieval_total")
async def _retrieve_context(
    expanded_message: str,
    history_text: str,
    ctx: _Ctx,
    comparison: ProgramComparison | None = None,
) -> _RagResult:
    """Ищет контекст в базе знаний.

    Пустой результат — заглушка RAG_CONTEXT_NOT_FOUND в системный промпт, и
    модель по ней понимает, что опираться не на что. Сбой поиска — результат с
    `failed=True`: исключение наружу не поднимаем, ответ пользователю собирает
    `_generate_answer`, но сбой не маскируется под «ничего не нашлось» (#282).
    """
    session_id = ctx.session_id
    rag_trace_lines: list[str] = []
    try:
        logger.info(f"[{session_id}] Querying LightRAG for context.")
        use_crag = (await load_crag_config()).enabled
        level_hint = "" if use_crag else f"\n\n{LIGHTRAG_LEVEL_HINT}"
        rag_query = f"{expanded_message}{level_hint}\n\n{LIGHTRAG_FORMAT_HINT}"
        ctx.log(
            "rag_query",
            _truncate_log_content(rag_query),
            title="Запрос к базе знаний",
            query_length=len(rag_query),
            history_present=bool(history_text),
        )

        if comparison is not None:
            retrieval = await query_graph_with_crag(
                expanded_message, search_query=rag_query, comparison=comparison
            )
        elif use_crag:
            logger.info(f"[{session_id}] CRAG enabled — using corrective RAG.")
            retrieval = await query_graph_with_crag(
                expanded_message,
                search_query=rag_query,
                conversation_history=history_text or None,
            )
        else:
            scoped_question: _ProgramQuestion = (
                {"program_question": expanded_message}
                if can_query_program_exams(expanded_message, history_text)
                else {}
            )
            retrieval = await query_graph_with_sources(
                rag_query,
                conversation_history=history_text or None,
                **scoped_question,
            )
        # Трасса внутренних логов LightRAG приходит в результате ретрива:
        # перехват процессного логгера отсюда смешивал конкурентные запросы (#303).
        raw_context = retrieval.context
        metadata_sources = retrieval.sources
        rag_trace_lines = retrieval.trace

        found = bool(raw_context and raw_context.strip())
        if found:
            sources = metadata_sources
            context = raw_context
            logger.info(
                f"[{session_id}] Retrieved context from RAG (sources: {len(sources)})."
            )
            logger.info(f"[{session_id}] - Context (first 500 chars): {context[:500]}...")
            logger.info(f"[{session_id}] - Sources ({len(sources)}): {sources}")
        else:
            logger.info(f"[{session_id}] No relevant context found in RAG.")
            sources = []
            context = RAG_CONTEXT_NOT_FOUND

        ctx.log(
            "rag_response",
            _format_rag_response_log(raw_context or context, rag_trace_lines),
            title="Ответ базы знаний",
            sources=sources,
            context_length=len(raw_context or context),
            sources_count=len(sources),
            internal_logs_count=len(rag_trace_lines),
            found_context=found,
        )
        return _RagResult(
            context=_clean_rag_context(context),
            sources=sources,
            answer=retrieval.answer,
            generation_question=retrieval.generation_question,
            comparison=retrieval.comparison,
        )
    except Exception as e:
        # RetrievalError — штатный сигнал сбоя из rag/, остальное — неожиданная
        # ошибка уже здесь; для пользователя обе значат одно: поиск не прошёл.
        kind = "failed" if isinstance(e, RetrievalError) else "crashed"
        logger.error(f"[{session_id}] RAG retrieval {kind}: {e}")
        ctx.log(
            "rag_response",
            f"Поиск по базе знаний не выполнился: {e}",
            title="Ответ базы знаний",
            error=str(e),
            internal_logs_count=len(rag_trace_lines),
            found_context=False,
            retrieval_failed=True,
        )
        return _RagResult(context="", failed=True)


def _build_messages(
    rag_context: str, history_entries: list[dict], question: str
) -> list[BaseMessage]:
    """Собирает промпт: системная часть с контекстом, история, текущий вопрос.

    Вопрос добавляется всегда и последним, а история — только контекст: она
    живёт в Redis и может оказаться пустой (сбой, истёкший TTL, рестарт), и
    тогда модель получала один системный промпт без вопроса.

    Из прошлых ответов ассистента вырезаем блок «Источники» и ссылки: раньше
    они попадали в историю целиком и модель начинала их копировать.
    """
    system_prompt = SYSTEM_PROMPT_BASE.format(
        context=rag_context,
        sources_hint=SOURCES_HINT,
        assistant_name=identity()["assistant_name"],
        university_short_name=identity()["short_name"],
        university_full_name=identity()["full_name"],
    )
    messages: list[BaseMessage] = [SystemMessage(content=system_prompt)]

    for entry in history_entries:
        role = entry.get("role", "")
        entry_content = entry.get("content", "")

        if role == "user":
            messages.append(HumanMessage(content=entry_content))
        elif role == "assistant":
            entry_clean = _SOURCES_BLOCK_RE.sub("", entry_content)
            entry_clean = _ANCHOR_RE.sub("", entry_clean).strip()
            metadata = entry.get("admission_scores")
            messages.append(
                AIMessage(
                    content=entry_clean,
                    additional_kwargs={"admission_scores": metadata}
                    if isinstance(metadata, dict)
                    else {},
                )
            )

    messages.append(HumanMessage(content=question))
    return messages


def _university_scores_tool() -> ToolSpec:
    from copy import deepcopy

    university = identity()["short_name"]
    parameters = deepcopy(ADMISSION_SCORES_TOOL.parameters)
    faculty = parameters["properties"]["faculty"]
    faculty["description"] = faculty["description"].replace("НГУ", university)
    return replace(
        ADMISSION_SCORES_TOOL,
        description=ADMISSION_SCORES_TOOL.description.replace("НГУ", university),
        parameters=parameters,
    )


@timed("generation_tools_total")
async def _run_tool_loop(
    messages: list[BaseMessage],
    session_id: str,
    stream_callback: Optional[StreamCallback] = None,
    tool_executor: Optional[ToolExecutor] = None,
    score_scope_callback: Callable[[dict], None] | None = None,
    *,
    description_only: bool = False,
) -> tuple[str, LLMUsage, str]:
    """Генерация ответа с доступом к инструментам. Возвращает текст, расход, провайдера.

    Со стримингом отдаём накопленный текст в транспорт по мере генерации; сбой
    колбэка не должен ломать сам ответ.
    """
    if description_only:
        provider = get_llm_provider()
        result = await provider.generate_with_usage(messages, profile=LLMProfiles.CHAT)
        return result.text, result.usage, provider.__class__.__name__

    tool_executor = tool_executor or default_tool_executor
    score_guard = ScoreGuard.from_messages(messages)
    tools = [_university_scores_tool(), CONTENT_PROPOSAL_TOOL, EDUCATION_PROGRAMS_TOOL]
    if score_guard is not None and score_guard.clarify:
        clarify = SEATS_CLARIFY if score_guard.requests_seats else SCORES_CLARIFY
        return clarify, LLMUsage(), "none"
    provider = get_llm_provider()
    provider_name = provider.__class__.__name__
    logger.info(f"[{session_id}] Sending payload to LLM ({provider_name}).")

    if score_guard is not None:
        guard = score_guard
        unavailable = SEATS_UNAVAILABLE if guard.requests_seats else SCORES_UNAVAILABLE
        executor = tool_executor
        resolved_scope: dict = {}
        verified_answer: str | None = None

        async def checked_executor(name: str, args: dict) -> str:
            nonlocal resolved_scope, verified_answer
            if name == SCORES_TOOL:
                try:
                    args = normalize_score_arguments(dict(args))
                except ValueError as exc:
                    guard.verified = False
                    return str(exc)
                for key in ("program", "year", "level"):
                    if not args.get(key) and key in guard.filters:
                        args[key] = guard.filters[key]
                if guard.requests_seats:
                    if not guard.program_ids and not (
                        args.get("program")
                        or args.get("faculty")
                        or "program" in guard.comparisons
                    ):
                        guard.verified = False
                        return "Укажите программу или факультет, для которых нужны места."
                if not guard.accepts(args, check_names=False):
                    guard.verified = False
                    return "Параметры запроса не соответствуют вопросу пользователя."
                for key in ("study_form", "admission_basis"):
                    if key in guard.filters and not args.get(key):
                        args[key] = guard.filters[key]
                try:
                    output = await executor(name, args)
                except Exception:
                    logger.exception("[%s] Admission scores query failed", session_id)
                    guard.verified = False
                    guard.attempted = True
                    return unavailable
                resolved_args = dict(args)
                if isinstance(output, AdmissionScoresResult) and output.status == "error":
                    guard.record(output)
                    return output
                if guard.program_ids and (
                    not isinstance(output, AdmissionScoresResult)
                    or guard.program_ids != output.program_ids
                ):
                    guard.verified = False
                    return "Запрошены баллы других программ подготовки."
                if isinstance(output, AdmissionScoresResult):
                    for key in ("program", "faculty"):
                        if args.get(key) and output.scope.get(key):
                            resolved_args[key] = output.scope[key]
                if not guard.accepts(
                    resolved_args, check_names=not bool(guard.program_ids)
                ):
                    guard.verified = False
                    return "Запрошены баллы другого направления или факультета."
                guard.record(output)
                if guard.verified and isinstance(output, AdmissionScoresResult):
                    resolved_scope = output.scope or dict(args)
                    verified_answer = str(output) if output.use_as_answer else None
                return output
            return await executor(name, args)

        # Черновик нельзя отправлять в транспорт: после проверки его может
        # понадобиться целиком заменить, включая уверенное «данных нет».
        result = await provider.generate_with_tools(
            messages,
            tools=tools,
            tool_executor=checked_executor,
            profile=LLMProfiles.CHAT,
        )
        usage = result.usage
        if not guard.verified and not guard.attempted:
            logger.info("[%s] Recovering missing admission scores query", session_id)
            result = await provider.generate_with_tools(
                messages,
                tools=[guard.recovery_tool(_university_scores_tool())],
                tool_executor=checked_executor,
                profile=LLMProfiles.CHAT,
                required_tool=SCORES_TOOL,
            )
            usage = LLMUsage(
                prompt_tokens=usage.prompt_tokens + result.usage.prompt_tokens,
                completion_tokens=usage.completion_tokens
                + result.usage.completion_tokens,
                total_tokens=usage.total_tokens + result.usage.total_tokens,
            )
        content = (verified_answer or result.text) if guard.verified else unavailable
        if guard.verified and score_scope_callback is not None:
            score_scope_callback(guard.history_scope(resolved_scope))
        if stream_callback is not None:
            try:
                await stream_callback(content)
            except Exception as cb_exc:
                logger.warning(f"[{session_id}] stream_callback error: {cb_exc}")
        return content, usage, provider_name

    if stream_callback is None:
        result = await provider.generate_with_tools(
            messages,
            tools=tools,
            tool_executor=tool_executor,
            profile=LLMProfiles.CHAT,
        )
        return result.text, result.usage, provider_name

    streamed = ""
    started = perf_counter()

    async def on_delta(delta: str) -> None:
        nonlocal streamed
        if not delta:
            return
        if not streamed:
            observation("generation_first_delta", (perf_counter() - started) * 1000)
        streamed += delta
        try:
            await stream_callback(streamed)
        except Exception as cb_exc:
            logger.warning(f"[{session_id}] stream_callback error: {cb_exc}")

    result = await provider.generate_with_tools(
        messages,
        tools=tools,
        tool_executor=tool_executor,
        profile=LLMProfiles.CHAT,
        on_delta=on_delta,
    )
    return result.text or streamed.strip(), result.usage, provider_name


EMPTY_ANSWER_TEXT = "Ответ не найден"
_NOT_FOUND_MARKERS = (
    "не нашел информации",
    "не нашёл информации",
    "не найдена",
    "нет данных о егэ",
)


def _is_no_answer_text(text: str) -> bool:
    """Честный отказ «в базе этого нет» — пробел в наполнении, а не сбой (#258).

    Маркеры те же, по которым _postprocess отклеивает источники от отказа;
    тексты сервисных сбоев («сервис недоступен», «LLM временно недоступна»)
    сюда не входят — это ошибки инфраструктуры, а не пробел контента.
    """
    lowered = text.lower()
    return (
        any(marker in lowered for marker in _NOT_FOUND_MARKERS)
        or text.strip() == EMPTY_ANSWER_TEXT
    )


def _postprocess(content: str, rag_sources: list[dict]) -> _Postprocessed:
    """Готовит ответ к отправке: ссылки, источники, артефакты, пустой ответ."""
    # Ссылки, которые придумала модель, оставляем текстом без адреса: свои
    # источники приклеивает канал, из метаданных базы знаний.
    content = _ANCHOR_TEXT_RE.sub(r"\1", content)
    log_text = content

    # К отказу «не нашёл информации» список источников приклеивать бессмысленно.
    not_found = _is_no_answer_text(content)
    sources = [] if not_found else list(rag_sources)

    content = content.strip()
    if not content:
        logger.warning("LLM returned empty content.")
        return _Postprocessed(text=EMPTY_ANSWER_TEXT, sources=[], log_text=log_text)

    return _Postprocessed(text=content, sources=sources, log_text=log_text)


async def _answer_from_faq(
    faq_answer: str,
    message: str,
    redis_client: RedisClient | None,
    ctx: _Ctx,
) -> LlmAnswer:
    """Готовый ответ из матчера частых вопросов: модель не зовём вообще."""
    session_id = ctx.session_id
    logger.info(f"[{session_id}] FAQ match found, returning predefined answer.")

    ctx.log("faq_match", faq_answer, source="faq")
    entry = {
        "role": "assistant",
        "content": _strip_markup(faq_answer) if redis_client is None else faq_answer,
    }
    if redis_client is not None:
        _spawn_bg(_remember_message(redis_client, session_id, entry))
    if ctx.user_id:
        _spawn_bg(_save_message_to_pg(ctx.user_id, session_id, message, faq_answer))
    ctx.trace.faq_matched = True
    return LlmAnswer(text=faq_answer, trace=ctx.trace, history_entry=entry)


async def _answer_without_kb(
    history_entries: list[dict], question: str, ctx: _Ctx
) -> tuple[str, list[dict]]:
    """Ответ, когда поиск по базе знаний упал (#282).

    Модель всё равно зовём: проходные баллы она берёт из инструмента, а не из
    базы знаний, и этот путь от сбоя поиска не зависит. Но ответ модели
    отдаём, только если она опиралась на инструмент. Иначе с пустым
    контекстом она сказала бы «этого нет в базе НГУ», и сбой сервиса
    выглядел бы как отсутствие информации — поэтому отвечаем, что сервис
    временно недоступен. Без стриминга: решение принимается после генерации,
    а показанный по ходу текст уже не забрать.
    """
    session_id = ctx.session_id
    used_tool = False

    async def tracking_executor(name: str, args: dict) -> str:
        nonlocal used_tool
        used_tool = True
        return await ctx.execute_tool(name, args)

    try:
        messages = _build_messages(RAG_CONTEXT_UNAVAILABLE, history_entries, question)
        await ctx.emit_status(STATUS_GENERATING)
        content, llm_usage, provider_name = await _run_tool_loop(
            messages,
            session_id,
            tool_executor=tracking_executor,
            score_scope_callback=ctx.remember_score_scope,
        )
    except Exception as e:
        logger.warning(f"[{session_id}] Provider generation error: {e}")
        ctx.log(
            "llm_response",
            RAG_UNAVAILABLE_ANSWER,
            error=True,
            retrieval_failed=True,
            latency_ms=ctx.latency_ms(),
        )
        ctx.failed = True
        return RAG_UNAVAILABLE_ANSWER, []

    if not used_tool and content in (
        SCORES_CLARIFY,
        SCORES_UNAVAILABLE,
        SEATS_CLARIFY,
        SEATS_UNAVAILABLE,
    ):
        return content, []
    if not used_tool:
        logger.info(
            f"[{session_id}] Knowledge base unavailable and no tool used: "
            "answering that the service is unavailable."
        )
        ctx.log(
            "llm_response",
            RAG_UNAVAILABLE_ANSWER,
            error=True,
            retrieval_failed=True,
            latency_ms=ctx.latency_ms(),
        )
        ctx.failed = True
        return RAG_UNAVAILABLE_ANSWER, []

    processed = _postprocess(content, [])
    ctx.log(
        "llm_response",
        processed.log_text[:2000],
        response_length=len(processed.log_text),
        provider=provider_name,
        tokens=llm_usage.to_dict(),
        tokens_used=llm_usage.total_tokens or None,
        retrieval_failed=True,
        # Ответ собран из инструмента при упавшем поиске — не сбой и не пробел.
        no_answer=_is_no_answer_text(processed.text),
        latency_ms=ctx.latency_ms(),
    )
    return processed.text, processed.sources


async def _comparison_scores(
    evidence: ComparisonEvidence, question: str, ctx: _Ctx
) -> str:
    if not all(evidence.codes):
        return SCORES_CLARIFY
    codes = list(dict.fromkeys(evidence.codes))
    subject = " и ".join(codes)
    scoped_question = f"{question.rstrip('?')} по направлениям {subject}"
    guard = ScoreGuard.from_messages([HumanMessage(content=scoped_question)])
    if guard is None or guard.clarify:
        return SCORES_CLARIFY

    answers = []
    program_ids = set()
    program_names = {}
    verified = False
    for code in codes:
        arguments = {**guard.filters, "program": code}
        try:
            scores = await ctx.execute_tool(SCORES_TOOL, arguments)
        except Exception:
            logger.exception("[%s] Admission scores query failed", ctx.session_id)
            scores = SCORES_UNAVAILABLE
        if isinstance(scores, AdmissionScoresResult) and scores.status in ("ok", "empty"):
            verified = True
            program_ids.update(scores.program_ids)
            program_names.update(scores.scope.get("_program_names", {}))
            answers.append(f"{code}\n{scores}")
        else:
            answers.append(f"{code}\n{SCORES_UNAVAILABLE}")
    if verified:
        ctx.remember_score_scope(
            guard.history_scope(
                {
                    "_program_ids": sorted(program_ids),
                    "_program_names": program_names,
                }
            )
        )
    return "\n\n".join(answers)


async def _generate_comparison(
    rag: _RagResult,
    comparison: ProgramComparison,
    ctx: _Ctx,
) -> tuple[str, LLMUsage, str]:
    evidence = rag.comparison
    assert evidence is not None
    content, usage, provider = "", LLMUsage(), "rag"
    if evidence.descriptions:
        messages = _build_messages(rag.context, [], comparison.question)
        content, usage, provider = await _run_tool_loop(
            messages, ctx.session_id, description_only=True
        )
        if not content.strip() or _is_no_answer_text(content):
            content = "\n\n".join(
                f"{escape(label)}\n{escape(description)}"
                for label, description in evidence.descriptions
            )
    if evidence.missing:
        missing = ", ".join(escape(label) for label in evidence.missing)
        content = f"{content}\n\nНе удалось подтвердить описание: {missing}.".strip()
    if comparison.score_question:
        scores = await _comparison_scores(evidence, comparison.score_question, ctx)
        content = f"{content}\n\n{scores}"
    return content, usage, provider


@timed("answer_total")
async def _generate_answer(
    rag: _RagResult,
    history_entries: list[dict],
    question: str,
    ctx: _Ctx,
    stream_callback: Optional[StreamCallback] = None,
    comparison: ProgramComparison | None = None,
) -> tuple[str, list[dict]]:
    """Промпт, генерация, постобработка. При сбое модели — текст-заглушка."""
    if rag.failed:
        if comparison is not None and comparison.score_question is None:
            ctx.failed = True
            return RAG_UNAVAILABLE_ANSWER, []
        return await _answer_without_kb(history_entries, question, ctx)
    if rag.answer is not None:
        ctx.log(
            "llm_response",
            rag.answer,
            response_length=len(rag.answer),
            provider="rag",
            no_answer=_is_no_answer_text(rag.answer),
            latency_ms=ctx.latency_ms(),
        )
        return escape(rag.answer), []
    session_id = ctx.session_id
    try:
        logger.info(f"[{session_id}] Preparing prompt to LLM provider.")
        await ctx.emit_status(STATUS_GENERATING)
        if comparison is not None and rag.comparison is not None:
            content, llm_usage, provider_name = await _generate_comparison(
                rag, comparison, ctx
            )
            if stream_callback is not None:
                try:
                    await stream_callback(content)
                except Exception as exc:
                    logger.warning("[%s] stream_callback error: %s", session_id, exc)
        else:
            messages = _build_messages(
                rag.context,
                history_entries,
                rag.generation_question or question,
            )

            content, llm_usage, provider_name = await _run_tool_loop(
                messages,
                session_id,
                stream_callback,
                tool_executor=ctx.execute_tool,
                score_scope_callback=ctx.remember_score_scope,
            )

        score_query = ctx.score_query or {}
        seat_answer = (
            score_query.get("metric") == "seats"
            or score_query.get("include_seat_count")
            or content in (SEATS_CLARIFY, SEATS_UNAVAILABLE)
        )
        processed = _postprocess(content, [] if seat_answer else rag.sources)
        logger.info(f"[{session_id}] Received response from LLM.")
        logger.info(
            f"[{session_id}] - Raw response (first 500 chars): "
            f"{processed.log_text[:500]}..."
        )
        ctx.log(
            "llm_response",
            processed.log_text[:2000],
            response_length=len(processed.log_text),
            provider=provider_name,
            tokens=llm_usage.to_dict(),
            tokens_used=llm_usage.total_tokens or None,
            no_answer=_is_no_answer_text(processed.text),
            latency_ms=ctx.latency_ms(),
        )
        logger.info(
            f"[{session_id}] Final LLM response "
            f"(first 300 chars): {processed.text[:300]}..."
        )
        return processed.text, processed.sources
    except Exception as e:
        logger.warning(f"[{session_id}] Provider generation error: {e}")
        ctx.log(
            "llm_response",
            "LLM временно недоступна.",
            error=True,
            latency_ms=ctx.latency_ms(),
        )
        ctx.failed = True
        return "LLM временно недоступна.", []


def _store_answer(
    content: str,
    message: str,
    redis_client: RedisClient | None,
    ctx: _Ctx,
) -> dict:
    """Сохраняет ответ в историю в фоне — пользователю отвечаем сразу.

    В историю кладём текст без тегов: её читает модель, а не человек.
    """
    stored_text = _strip_markup(content)
    entry: dict = {"role": "assistant", "content": stored_text}
    if ctx.score_query is not None and stored_text not in (
        SCORES_UNAVAILABLE,
        SCORES_CLARIFY,
        SEATS_UNAVAILABLE,
        SEATS_CLARIFY,
        RAG_UNAVAILABLE_ANSWER,
        "LLM временно недоступна.",
    ):
        entry["admission_scores"] = ctx.score_query
    if redis_client is not None:
        _spawn_bg(_remember_message(redis_client, ctx.session_id, entry))
    if ctx.user_id:
        _spawn_bg(_save_message_to_pg(ctx.user_id, ctx.session_id, message, stored_text))
    return entry


@request_timed("pipeline_total")
async def ask_local_llm(
    message: str,
    session_id: str,
    user_id: int = 0,
    log_entry_id: Optional[int] = None,
    stream_callback: Optional[StreamCallback] = None,
    status_callback: Optional[StatusCallback] = None,
    *,
    prior_history: list[dict] | None = None,
) -> LlmAnswer:
    """Отвечает на сообщение пользователя. Порядок шагов — в теле функции.

    session_id — идентификатор переписки, по нему берётся и сохраняется история.
    prior_history — сохранённые реплики без текущего вопроса, если канал сам
    хранит завершённые ответы. Redis-история в этом режиме не используется.
    user_id — внутренний идентификатор для записей в PG.
    stream_callback вызывается с накопленным текстом по мере генерации: на
    FAQ-матче модель не зовётся, и колбэк не срабатывает.
    """
    logger.info(
        f"[{session_id}] New message received from user={user_id}: {message[:50]}..."
    )
    ctx = _Ctx(
        session_id=session_id,
        user_id=user_id,
        log_entry_id=log_entry_id,
        status_callback=status_callback,
    )

    try:
        current = {"role": "user", "content": message}
        redis_client = None
        if prior_history is None:
            redis_client = await get_redis_client()
            await _remember_message(redis_client, session_id, current)

        expanded_message = _expand_abbrevs(message, session_id)

        # Классификация темы нужна только аналитическому логу и на ответ не
        # влияет — уезжает в фон.
        _spawn_bg(_classify_intent_bg(expanded_message, log_entry_id, session_id))

        await ctx.emit_status(STATUS_FAQ_LOOKUP)

        # FAQ и история стартуют параллельно: FAQ отвечает за 0.3-1с, история
        # за ~10мс. Поиск в базе знаний нельзя запускать до результата FAQ.
        faq_matcher = get_faq_matcher()
        task_faq = asyncio.create_task(_match_faq(faq_matcher, expanded_message))
        task_history = (
            asyncio.create_task(redis_client.get_history(session_id))
            if redis_client is not None
            else None
        )

        faq_answer = await _await_faq(task_faq, session_id)
        seat_question = is_seat_count_question(expanded_message)
        if faq_answer and not seat_question:
            if task_history is not None:
                task_history.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await task_history
            return await _answer_from_faq(faq_answer, message, redis_client, ctx)

        if task_history is not None:
            history_entries = await _await_history(task_history, session_id)
            previous = _history_before_question(history_entries, message)
        else:
            previous = (prior_history or [])[-(HISTORY_LIMIT - 1) :]
            history_entries = [*previous, current]
        previous_question = next(
            (
                entry["content"]
                for entry in reversed(previous)
                if entry.get("role") == "user"
            ),
            "",
        )
        comparison = parse_program_comparison(expanded_message, previous_question)
        if seat_question:
            rag = _RagResult(context=RAG_CONTEXT_NOT_FOUND)
        else:
            await ctx.emit_status(STATUS_RAG)
            plan_answer = await answer_study_plan(expanded_message)
            if plan_answer is not None:
                ctx.log(
                    "llm_response",
                    _strip_markup(plan_answer.text),
                    response_length=len(plan_answer.text),
                    provider="study_plan",
                    no_answer=not plan_answer.sources,
                    latency_ms=ctx.latency_ms(),
                )
                if not plan_answer.sources:
                    ctx.log("no_answer", message)
                _store_answer(plan_answer.text, message, redis_client, ctx)
                return LlmAnswer(
                    text=plan_answer.text, sources=plan_answer.sources, trace=ctx.trace
                )

            history_text = _build_history_text(history_entries)
            if comparison is None:
                rag = await _retrieve_context(expanded_message, history_text, ctx)
            else:
                rag = await _retrieve_context(
                    comparison.question, history_text, ctx, comparison=comparison
                )

        content, answer_sources = await _generate_answer(
            rag,
            previous,
            expanded_message,
            ctx,
            stream_callback,
            comparison,
        )
        # Вопрос остался без содержательного ответа — в очередь редактору (#258):
        # тип no_answer агрегируется MessageLogService.get_question_groups,
        # так что повторы одного вопроса накапливаются с частотой.
        if _is_no_answer_text(content):
            ctx.log("no_answer", message)
        entry = (
            _store_answer(content, message, redis_client, ctx)
            if not ctx.failed or redis_client is not None
            else {}
        )

        logger.info(f"[{session_id}] Message processing complete.")
        return LlmAnswer(
            text=content,
            sources=answer_sources,
            trace=ctx.trace,
            history_entry=entry,
            failed=ctx.failed,
        )

    except Exception as e:
        logger.error(f"[{session_id}] LLM error: {e}")
        ctx.log(
            "llm_response",
            "Что-то пошло не так",
            error=True,
            latency_ms=ctx.latency_ms(),
        )
        return LlmAnswer(text="Что-то пошло не так", trace=ctx.trace, failed=True)


async def cleanup_redis():
    """Закрывает Redis соединение при завершении работы."""
    global _redis_client
    if _redis_client is not None:
        with suppress(Exception):
            await _redis_client.close()
        _redis_client = None
