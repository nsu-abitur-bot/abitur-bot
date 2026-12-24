import asyncio
import json
import logging
from datetime import UTC, datetime
from typing import Annotated, Literal
from urllib.parse import urlsplit
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, StringConstraints, ValidationError, field_validator
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from api.auth.mini_app import MiniAppOwner, require_mini_app_owner
from config.chat import MAX_USER_MESSAGE_LENGTH
from db.postgres.db import get_async_session
from db.postgres.models import (
    AnswerFeedback,
    FaqEntry,
    Leaderboard,
    MiniAppConversation,
    MiniAppTurn,
    UserRating,
    timestamp,
)
from db.postgres.services.admission_score import AdmissionScoreService
from db.postgres.services.answer_feedback import AnswerFeedbackService
from db.postgres.services.mini_app import MiniAppChatService, turn_status
from db.postgres.services.rating import RatingService
from db.postgres.services.settings import SettingsService
from db.postgres.services.user import UserService
from db.redis.client import HISTORY_LIMIT
from pipeline.chat_access import RateLimitExceeded, reserve_chat_question
from pipeline.llm_client import LlmAnswer, ask_local_llm

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/mini-app/chats", tags=["mini-app"])
features_router = APIRouter(prefix="/mini-app", tags=["mini-app"])
Owner = Annotated[MiniAppOwner, Depends(require_mini_app_owner)]
Session = Annotated[AsyncSession, Depends(get_async_session)]
Rating = Literal["positive", "negative"]


class CreateChat(BaseModel):
    id: UUID


class Question(BaseModel):
    id: UUID
    text: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True, min_length=1, max_length=MAX_USER_MESSAGE_LENGTH
        ),
    ]


class RateAnswer(BaseModel):
    rating: Rating


class ChatSummary(BaseModel):
    id: str
    title: str
    updated_at: datetime


class Source(BaseModel):
    title: str
    url: str


class Turn(BaseModel):
    id: str
    question: str
    status: str
    answer: str | None
    sources: list[Source]
    can_rate: bool
    rating: str | None


class Chat(ChatSummary):
    turns: list[Turn]


def _service(session: AsyncSession, owner: MiniAppOwner) -> MiniAppChatService:
    return MiniAppChatService(
        session, owner.instance_id, owner.platform, owner.external_id
    )


def _summary(chat: MiniAppConversation) -> ChatSummary:
    return ChatSummary(
        id=chat.id, title=chat.title, updated_at=chat.updated_at.replace(tzinfo=UTC)
    )


def _turn(turn: MiniAppTurn, rating: str | None = None) -> Turn:
    return Turn(
        id=turn.id,
        question=turn.question,
        status=turn_status(turn, timestamp()),
        answer=turn.answer,
        sources=[Source(**source) for source in turn.sources],
        can_rate=turn.feedback_id is not None,
        rating=rating,
    )


def _sources(answer: LlmAnswer) -> list[dict]:
    result = []
    seen = set()
    for source in answer.sources:
        url = str(source.get("url") or "").strip()
        try:
            parsed = urlsplit(url)
        except ValueError:
            continue
        if parsed.scheme not in ("http", "https") or not parsed.hostname or url in seen:
            continue
        seen.add(url)
        result.append(
            {"title": str(source.get("title") or "Источник информации"), "url": url}
        )
    return result


async def _owned_chat(
    service: MiniAppChatService, chat_id: UUID, *, lock: bool = False
) -> MiniAppConversation:
    chat = await service.get_chat(str(chat_id), lock=lock)
    if chat is None:
        raise HTTPException(404, "Диалог не найден")
    return chat


async def _user_id(session: AsyncSession, owner: MiniAppOwner) -> int:
    users = UserService(session)
    user = (
        await users.ensure_user_by_telegram_id(owner.external_id)
        if owner.platform == "telegram"
        else await users.ensure_user_by_max_id(str(owner.external_id))
    )
    return user.user_id


@router.get("")
async def list_chats(owner: Owner, session: Session) -> list[ChatSummary]:
    return [_summary(chat) for chat in await _service(session, owner).list_chats()]


@router.post("", status_code=201)
async def create_chat(body: CreateChat, owner: Owner, session: Session) -> ChatSummary:
    async with session.begin():
        chat = await _service(session, owner).create_chat(str(body.id))
        if chat is None:
            raise HTTPException(404, "Диалог не найден")
        return _summary(chat)


@router.get("/{chat_id}")
async def get_chat(chat_id: UUID, owner: Owner, session: Session) -> Chat:
    service = _service(session, owner)
    chat = await _owned_chat(service, chat_id)
    return Chat(
        **_summary(chat).model_dump(),
        turns=[_turn(turn, rating) for turn, rating in await service.list_turns(chat.id)],
    )


@router.post("/{chat_id}/turns")
async def send_question(
    chat_id: UUID, body: Question, owner: Owner, session: Session
) -> Turn:
    if "\x00" in body.text:
        raise HTTPException(422, "Некорректный текст сообщения")
    service = _service(session, owner)
    turn_id = str(body.id)
    async with session.begin():
        chat = await _owned_chat(service, chat_id, lock=True)
        turn = await service.get_turn(chat.id, turn_id)
        if turn is not None and turn.question != body.text:
            raise HTTPException(409, "Этот идентификатор уже занят другим сообщением")
        if turn is not None and turn.status == "complete":
            feedback = (
                await session.get(AnswerFeedback, turn.feedback_id)
                if (turn.feedback_id)
                else None
            )
            return _turn(turn, feedback.rating if feedback else None)
        if await service.active_turn(chat.id, timestamp()):
            raise HTTPException(409, "В этом диалоге уже готовится ответ")

        previous = await service.recent_turns(chat.id, HISTORY_LIMIT // 2)
        history = [
            entry
            for item in previous
            for entry in [{"role": "user", "content": item.question}, item.history_entry]
        ]
        attempt = service.begin_turn(chat, turn, turn_id, body.text).attempt

    session_id = f"mini-app:{chat_id}"
    answer: LlmAnswer | None = None
    user_id = None
    try:
        async with asyncio.timeout(85):
            user_id = await _user_id(session, owner)
            reservation = await reserve_chat_question(
                session, user_id, session_id, body.text, "mini-app"
            )
            if isinstance(reservation, RateLimitExceeded):
                raise HTTPException(
                    429,
                    reservation.message,
                    headers={"Retry-After": str(reservation.retry_after)},
                )
            await session.commit()
            answer = await ask_local_llm(
                body.text,
                session_id=session_id,
                user_id=user_id,
                log_entry_id=reservation,
                prior_history=history,
            )
    except HTTPException:
        await session.rollback()
        await _finish_failed(session, service, chat_id, turn_id, attempt)
        raise
    except Exception:
        logger.exception("Ошибка обработки вопроса Mini App: chat_id=%s", chat_id)
        await session.rollback()

    if user_id is None or not answer or answer.failed:
        await _finish_failed(session, service, chat_id, turn_id, attempt)
        if answer and answer.budget_limited:
            raise HTTPException(429, answer.text)
        raise HTTPException(503, "Ответ не получен. Попробуйте отправить вопрос ещё раз.")

    async with session.begin():
        chat = await _owned_chat(service, chat_id, lock=True)
        turn = await service.get_turn(chat.id, turn_id)
        if (
            turn is None
            or turn.attempt != attempt
            or turn_status(turn, timestamp()) != "pending"
        ):
            raise HTTPException(409, "Повторная отправка уже началась")

        feedback = await AnswerFeedbackService(session).create_candidate(
            user_id=user_id,
            session_id=session_id,
            channel="mini-app",
            question=body.text,
            bot_response=answer.text,
            commit=False,
        )
        turn.status = "complete"
        turn.answer = str(answer.history_entry.get("content") or answer.text)
        turn.sources = _sources(answer)
        turn.history_entry = answer.history_entry or {
            "role": "assistant",
            "content": turn.answer,
        }
        turn.feedback_id = feedback.id
        if not previous:
            chat.title = " ".join(body.text.split())[:80]
        chat.updated_at = timestamp()
        return _turn(turn)


async def _finish_failed(
    session: AsyncSession,
    service: MiniAppChatService,
    chat_id: UUID,
    turn_id: str,
    attempt: int,
) -> None:
    async with session.begin():
        chat = await _owned_chat(service, chat_id, lock=True)
        turn = await service.get_turn(chat.id, turn_id)
        if turn is not None and turn.attempt == attempt:
            turn.status = "failed"


@router.put("/{chat_id}/turns/{turn_id}/rating")
async def rate_answer(
    chat_id: UUID, turn_id: UUID, body: RateAnswer, owner: Owner, session: Session
) -> dict[str, str]:
    service = _service(session, owner)
    chat = await _owned_chat(service, chat_id)
    turn = await service.get_turn(chat.id, str(turn_id))
    if turn is None or turn.feedback_id is None:
        raise HTTPException(404, "Ответ не найден")
    user_id = await _user_id(session, owner)
    feedback_id = turn.feedback_id
    if await AnswerFeedbackService(session).rate(feedback_id, user_id, body.rating):
        return {"rating": body.rating}
    feedback = await session.get(AnswerFeedback, feedback_id)
    if feedback is None or feedback.user_id != user_id or feedback.rating is None:
        raise HTTPException(404, "Ответ не найден")
    return {"rating": feedback.rating}


# --- Mini App feature endpoints (admission scores, applications, timeline, profile) ---

NonEmptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class MiniAppScoreItem(BaseModel):
    id: str
    faculty_name: str
    program_name: str
    code: str | None
    level: str
    year: int
    admission_basis: str
    study_form: str | None
    passing_score: float | None
    average_score: float | None
    seat_count: int | None


class MiniAppApplicationItem(BaseModel):
    leaderboard_id: str
    direction: str
    url: str
    place: int
    competition_type: str
    status: str
    updated_at: datetime
    last_parsed_at: datetime | None
    data_updated_at: datetime | None


class MiniAppApplicationsResponse(BaseModel):
    applicant_id: str | None
    items: list[MiniAppApplicationItem]
    leaderboards_count: int
    last_parsed_at: datetime | None


class UpdateApplicantIdRequest(BaseModel):
    applicant_id: str | None


class MiniAppTimelineStep(BaseModel):
    id: NonEmptyText
    title: NonEmptyText
    deadline: NonEmptyText
    description: str
    is_key: bool = False


class MiniAppTimelineResponse(BaseModel):
    year: int
    steps: list[MiniAppTimelineStep]


class MiniAppSuggestionItem(BaseModel):
    label: NonEmptyText
    question: NonEmptyText


class MiniAppProfileResponse(BaseModel):
    exam_score: int | None
    completed_steps: list[str]


class UpdateProfileRequest(BaseModel):
    exam_score: int | None = Field(default=None, ge=0, le=400)
    completed_steps: list[str] = Field(default_factory=list)

    @field_validator("exam_score", mode="before")
    @classmethod
    def _reject_bool_score(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("Балл ЕГЭ должен быть целым числом")
        return value

    @field_validator("completed_steps")
    @classmethod
    def _validate_completed_steps(cls, value: list[str]) -> list[str]:
        if len(value) > 200:
            raise ValueError("Слишком много шагов (максимум 50)")
        seen: set[str] = set()
        cleaned: list[str] = []
        for raw in value:
            step = raw.strip()
            if not step or len(step) > 64 or "\x00" in step:
                raise ValueError("Идентификатор шага должен быть от 1 до 64 символов")
            if step not in seen:
                seen.add(step)
                cleaned.append(step)
        if len(cleaned) > 50:
            raise ValueError("Слишком много шагов (максимум 50)")
        return cleaned


DEFAULT_TIMELINE_YEAR = 2026
DEFAULT_TIMELINE_STEPS: tuple[MiniAppTimelineStep, ...] = (
    MiniAppTimelineStep(
        id="docs_submit",
        title="Подать документы",
        deadline="до 25 июля",
        description="Через Госуслуги, личный кабинет вуза или лично",
        is_key=False,
    ),
    MiniAppTimelineStep(
        id="achievements_check",
        title="Проверить индивидуальные достижения",
        deadline="до 25 июля",
        description="ГТО, олимпиады, аттестат с отличием и волонтёрство",
        is_key=False,
    ),
    MiniAppTimelineStep(
        id="lists_publish",
        title="Проверить конкурсные списки",
        deadline="27 июля",
        description="Публикуются ранжированные списки поступающих",
        is_key=False,
    ),
    MiniAppTimelineStep(
        id="original_submit",
        title="Подать согласие / оригинал на основной этап",
        deadline="до 3 августа 12:00 МСК",
        description="Ключевой дедлайн для зачисления на бюджет",
        is_key=True,
    ),
    MiniAppTimelineStep(
        id="enrollment_order",
        title="Дождаться приказа о зачислении",
        deadline="7 августа",
        description="Выход приказов основного этапа на бюджетные места",
        is_key=False,
    ),
    MiniAppTimelineStep(
        id="dorm_apply",
        title="Подать заявление на общежитие",
        deadline="после 7 августа",
        description="Оформляется после выхода приказа о зачислении",
        is_key=False,
    ),
)

DEFAULT_SUGGESTIONS: tuple[MiniAppSuggestionItem, ...] = (
    MiniAppSuggestionItem(
        label="Программы обучения",
        question="Какие программы и направления подготовки есть в университете?",
    ),
    MiniAppSuggestionItem(
        label="Подача документов",
        question="Какие документы нужны для поступления и в какие сроки их подавать?",
    ),
    MiniAppSuggestionItem(
        label="Проходные баллы",
        question="Какие проходные баллы были на бюджет и платные места?",
    ),
    MiniAppSuggestionItem(
        label="Общежитие",
        question="Как получить место в общежитии и кому оно предоставляется?",
    ),
)


def _as_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def _parse_settings_list[T: BaseModel](
    raw: str | None, model: type[T], key: str
) -> list[T] | None:
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        logger.warning("Невалидный JSON в настройке %s", key)
        return None
    if not isinstance(parsed, list) or not parsed:
        return None
    try:
        return [model.model_validate(item) for item in parsed]
    except ValidationError:
        logger.warning("Невалидная схема элементов в настройке %s", key)
        return None


def _suggestion_label(question: str, max_len: int = 40) -> str:
    text = " ".join(question.split())
    if len(text) <= max_len:
        return text
    cut = text[: max_len - 1].rsplit(" ", 1)[0]
    if not cut:
        cut = text[: max_len - 1]
    return f"{cut}…"


async def _applications_response(
    session: AsyncSession, user_id: int
) -> MiniAppApplicationsResponse:
    user = await UserService(session).get_user(user_id)
    rows = (
        await session.execute(
            select(UserRating, Leaderboard)
            .join(Leaderboard, UserRating.leaderboard_id == Leaderboard.id)
            .where(UserRating.user_id == user_id)
            .order_by(UserRating.place.asc(), Leaderboard.direction.asc())
        )
    ).all()
    stats_row = (
        await session.execute(
            select(
                func.count(Leaderboard.id),
                func.max(Leaderboard.last_parsed_at),
            ).where(Leaderboard.is_active.is_(True))
        )
    ).one()
    leaderboards_count = int(stats_row[0] or 0)
    last_parsed_at = _as_utc(stats_row[1])
    items = [
        MiniAppApplicationItem(
            leaderboard_id=lb.id,
            direction=lb.direction,
            url=lb.url,
            place=rating.place,
            competition_type=rating.competition_type,
            status=rating.status,
            updated_at=rating.updated_at.replace(tzinfo=UTC)
            if rating.updated_at.tzinfo is None
            else rating.updated_at,
            last_parsed_at=_as_utc(lb.last_parsed_at),
            data_updated_at=_as_utc(lb.data_updated_at),
        )
        for rating, lb in rows
    ]
    return MiniAppApplicationsResponse(
        applicant_id=user.applicant_id if user is not None else None,
        items=items,
        leaderboards_count=leaderboards_count,
        last_parsed_at=last_parsed_at,
    )


@features_router.get("/admission-scores")
async def list_admission_scores(owner: Owner, session: Session) -> list[MiniAppScoreItem]:
    rows = await AdmissionScoreService(session).query_scores(only_active=True)
    rows.sort(key=lambda r: (-r["year"], r["faculty_name"], r["program_name"]))
    return [
        MiniAppScoreItem(
            id=row["id"],
            faculty_name=row["faculty_name"],
            program_name=row["program_name"],
            code=row["code"],
            level=row["level"],
            year=row["year"],
            admission_basis=row["admission_basis"],
            study_form=row["study_form"],
            passing_score=row["passing_score"],
            average_score=row["average_score"],
            seat_count=row["seat_count"],
        )
        for row in rows
    ]


@features_router.get("/applications")
async def get_applications(owner: Owner, session: Session) -> MiniAppApplicationsResponse:
    user_id = await _user_id(session, owner)
    return await _applications_response(session, user_id)


@features_router.put("/applications/applicant-id")
async def update_applicant_id(
    body: UpdateApplicantIdRequest, owner: Owner, session: Session
) -> MiniAppApplicationsResponse:
    cleaned = body.applicant_id.strip() if body.applicant_id is not None else ""
    if not cleaned:
        new_applicant_id: str | None = None
    else:
        if len(cleaned) > 7 or any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
            raise HTTPException(422, "Идентификатор должен быть не длиннее 7 символов")
        new_applicant_id = cleaned

    user_id = await _user_id(session, owner)
    users = UserService(session)
    existing_user = await users.get_user(user_id)
    previous_id = existing_user.applicant_id if existing_user is not None else None

    if not await users.update_applicant_id(user_id, new_applicant_id):
        raise HTTPException(500, "Не удалось обновить идентификатор абитуриента")

    if new_applicant_id is not None and previous_id != new_applicant_id:
        await session.execute(delete(UserRating).where(UserRating.user_id == user_id))
        await session.commit()

    return await _applications_response(session, user_id)


@features_router.delete("/applications/{leaderboard_id}")
async def delete_application(
    leaderboard_id: str, owner: Owner, session: Session
) -> dict[str, bool]:
    user_id = await _user_id(session, owner)
    deleted = await RatingService(session).delete_user_rating(user_id, leaderboard_id)
    if not deleted:
        raise HTTPException(404, "Заявление не найдено")
    return {"deleted": True}


@features_router.get("/timeline")
async def get_timeline(owner: Owner, session: Session) -> MiniAppTimelineResponse:
    raw = await SettingsService(session).get_value("mini_app_timeline")
    custom_steps = _parse_settings_list(raw, MiniAppTimelineStep, "mini_app_timeline")
    steps = custom_steps if custom_steps is not None else list(DEFAULT_TIMELINE_STEPS)
    return MiniAppTimelineResponse(year=DEFAULT_TIMELINE_YEAR, steps=steps)


@features_router.get("/suggestions")
async def get_suggestions(owner: Owner, session: Session) -> list[MiniAppSuggestionItem]:
    raw = await SettingsService(session).get_value("mini_app_suggestions")
    custom = _parse_settings_list(raw, MiniAppSuggestionItem, "mini_app_suggestions")
    if custom is not None:
        return custom

    stmt = (
        select(FaqEntry)
        .where(FaqEntry.verification_status == "confirmed")
        .order_by(FaqEntry.id.asc())
        .limit(4)
    )
    entries = list(await session.scalars(stmt))
    if entries:
        return [
            MiniAppSuggestionItem(
                label=_suggestion_label(entry.question),
                question=entry.question.strip(),
            )
            for entry in entries
            if entry.question.strip()
        ] or list(DEFAULT_SUGGESTIONS)

    return list(DEFAULT_SUGGESTIONS)


@features_router.get("/profile")
async def get_profile(owner: Owner, session: Session) -> MiniAppProfileResponse:
    profile = await _service(session, owner).get_profile()
    if profile is None:
        return MiniAppProfileResponse(exam_score=None, completed_steps=[])
    return MiniAppProfileResponse(
        exam_score=profile.exam_score,
        completed_steps=list(profile.completed_steps or []),
    )


@features_router.put("/profile")
async def update_profile(
    body: UpdateProfileRequest, owner: Owner, session: Session
) -> MiniAppProfileResponse:
    async with session.begin():
        profile = await _service(session, owner).upsert_profile(
            body.exam_score, body.completed_steps
        )
    return MiniAppProfileResponse(
        exam_score=profile.exam_score,
        completed_steps=list(profile.completed_steps or []),
    )
