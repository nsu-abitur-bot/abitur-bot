"""Explicit isolated test entrypoints; never used by normal API/bot deployment."""

import argparse
import hashlib
import inspect
import json
import os
import runpy
from contextlib import ExitStack
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
from typing import Any
from unittest.mock import patch

from tools.admission_usage import IndexingLimit
from tools.release470_budget import Release470Ledger
from tools.release470_owner_guard import attach_owner_guard

FIXED_BUDGET = Path("/reports/release470-budget.sqlite3")
_bot_question: ContextVar[tuple[str, str, str] | None] = ContextVar(
    "release470_verified_bot_question", default=None
)


def instrument_bot_core(function, ledger: Release470Ledger, *, recipient: str):
    """Bind approved user_text before BotCore adds its username prefix.

    This is restricted to the already authorized private Telegram recipient.
    It never strips a prefix supplied directly to the pipeline.
    """
    signature = inspect.signature(function)
    plan = ledger.store.policy["case_plan"]

    @wraps(function)
    async def wrapped(*args, **kwargs):
        arguments = signature.bind(*args, **kwargs).arguments
        text, name = arguments.get("user_text"), arguments.get("user_name")
        if (
            arguments.get("channel") != "telegram"
            or arguments.get("external_user_id") != recipient
            or arguments.get("session_id") != recipient
            or not isinstance(text, str)
            or not isinstance(name, str)
            or not 1 <= len(name) <= 64
            or any(ord(char) < 32 or char in "[]" for char in name)
        ):
            raise IndexingLimit("Unapproved isolated Telegram input")
        raw_digest = hashlib.sha256(text.encode()).hexdigest()
        cases = [case for case, expected in plan.items() if raw_digest == expected]
        if len(cases) != 1:
            raise IndexingLimit("Question is outside the immutable pilot plan")
        formatted_digest = hashlib.sha256(f"[from {name}] {text}".encode()).hexdigest()
        token = _bot_question.set((cases[0], raw_digest, formatted_digest))
        try:
            with ledger.question(cases[0]):
                return await function(*args, **kwargs)
        finally:
            _bot_question.reset(token)

    return wrapped


def instrument_question(function, ledger: Release470Ledger):
    """Label each planned question before intent/FAQ/RAG/background work starts."""
    signature = inspect.signature(function)
    plan = ledger.store.policy["case_plan"]

    @wraps(function)
    async def wrapped(*args, **kwargs):
        arguments = signature.bind(*args, **kwargs).arguments
        message = arguments.get("message")
        if not isinstance(message, str):
            raise IndexingLimit("Unknown pilot message contract")
        digest = hashlib.sha256(message.encode()).hexdigest()
        cases = [case for case, expected in plan.items() if digest == expected]
        bound = _bot_question.get()
        if bound is not None:
            case, raw_digest, formatted_digest = bound
            if plan.get(case) != raw_digest or digest != formatted_digest:
                raise IndexingLimit("BotCore changed the verified question binding")
            cases = [case]
        if len(cases) != 1:
            raise IndexingLimit("Question is outside the immutable pilot plan")
        with ledger.question(cases[0]):
            return await function(*args, **kwargs)

    return wrapped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--component", choices=("api", "bot"), required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--evidence-run")
    parser.add_argument(
        "--evidence-plan", choices=("faq-chain", "recovery"), default="faq-chain"
    )
    args = parser.parse_args()
    if not args.execute:
        parser.error("Separate owner authorization and --execute are required")
    os.environ["PYTHON_DOTENV_DISABLED"] = "1"
    ledger = Release470Ledger(Path("/reports"), budget_path=FIXED_BUDGET)
    if ledger.store.policy["offline_only"]:
        raise IndexingLimit("An offline fixture budget cannot launch live processes")
    attach_owner_guard(ledger)
    with ExitStack() as observations:
        evidence = None
        if args.evidence_run:
            import re

            from tools.release470_live_evidence import Evidence

            if not re.fullmatch(r"[a-z0-9_-]{1,60}", args.evidence_run):
                raise IndexingLimit("Invalid evidence run label")
            # This public manifest is copied from the PR, never from credential files.
            manifest = json.loads(
                Path(f"/reports/followup-{args.evidence_plan}-20261203.json").read_text(
                    encoding="utf-8"
                )
            )
            selected = manifest["case_plan"]
            answers = manifest["expected_answers"]
            if (
                not selected
                or any(
                    case not in {"faq-1", "faq-2", "rag-1"}
                    or ledger.store.policy["case_plan"].get(case) != value
                    for case, value in selected.items()
                )
                or set(answers) != {case for case in selected if case.startswith("faq-")}
                or any(
                    not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value)
                    for value in answers.values()
                )
            ):
                raise IndexingLimit("Followup manifest differs from the approved plan")
            evidence = Evidence(
                Path(f"/reports/{args.evidence_run}-{args.component}.jsonl"),
                args.component,
                selected,
                answers,
                args.evidence_run,
            )
            observations.callback(evidence.close)
        launch(args.component, ledger, observations, evidence)


def launch(
    component: str, ledger: Release470Ledger, observations: ExitStack, evidence: Any
) -> None:
    # Install hooks before provider clients, routes or handlers can retain aliases.
    with ledger.capture():
        from db.postgres.db import engine

        if (engine.url.host, engine.url.database) != ("postgres", "eval470"):
            raise IndexingLimit("Only the fixed isolated database is allowed")
        if evidence is not None:
            import asyncio

            from tools.release470_followup_preflight import preflight

            # Validate before API import workers or any channel supervisor starts.
            asyncio.run(preflight())
        from pipeline import llm_client

        llm_client.ask_local_llm = instrument_question(llm_client.ask_local_llm, ledger)
        if evidence is not None:
            from tools.release470_live_evidence import observe_answer, observe_graph

            llm_client.ask_local_llm = observe_answer(llm_client.ask_local_llm, evidence)
            for name in ("query_graph_with_sources", "query_graph_with_crag"):
                observations.enter_context(
                    patch.object(
                        llm_client,
                        name,
                        observe_graph(getattr(llm_client, name), evidence),
                    )
                )
        ledger.context("setup", "setup")
        if component == "api":
            import uvicorn

            application: Any
            if evidence is None:
                application = "api.main:app"
            else:
                from api.main import app
                from api.services.faq import FaqService
                from faq.matcher import get_faq_matcher
                from tools.release470_live_evidence import (
                    ObserveAPI,
                    observe_faq_update,
                    observe_lifespan,
                )

                observations.enter_context(
                    patch.object(
                        FaqService,
                        "update",
                        observe_faq_update(FaqService.update, evidence, get_faq_matcher),
                    )
                )
                observations.enter_context(
                    patch.object(
                        app.router,
                        "lifespan_context",
                        observe_lifespan(
                            app.router.lifespan_context, evidence, get_faq_matcher
                        ),
                    )
                )
                application = ObserveAPI(app, evidence)
            uvicorn.run(application, host="0.0.0.0", port=8000, workers=1)
        else:
            from bot.core import BotCore

            # Routing metadata remains private and is never added to reports.
            recipient = json.loads(Path("/run/eval470/recipient.json").read_text())
            recipient_id = recipient.get("chat_id")
            if type(recipient_id) is not int or recipient_id <= 0:
                raise IndexingLimit("A verified private Telegram recipient is required")
            BotCore.handle_message = instrument_bot_core(
                BotCore.handle_message, ledger, recipient=str(recipient_id)
            )
            if evidence is not None:
                from aiogram import Bot, Dispatcher

                from bot.streaming import TelegramStreamer
                from config.instance import get_setting
                from faq.matcher import FAQMatcher, get_faq_matcher
                from tools.release470_live_evidence import (
                    observe_finalize,
                    observe_polling,
                    observe_refresh,
                    observe_send,
                    observe_update,
                )

                polling = observe_polling(
                    Dispatcher.start_polling, evidence, get_faq_matcher
                )

                async def checked_polling(*args, **kwargs):
                    if (
                        get_setting("MAX_ENABLED") == "true"
                        or any(
                            get_setting(key) != "cloudru"
                            for key in (
                                "FAQ_EMBEDDING_PROVIDER",
                                "LIGHTRAG_EMBEDDING_PROVIDER",
                            )
                        )
                        or get_setting("DEEPSEEK_MODEL") != "deepseek-flash"
                    ):
                        raise IndexingLimit(
                            "Unexpected isolated channel/provider profile"
                        )
                    return await polling(*args, **kwargs)

                for target, name, replacement in (
                    (Dispatcher, "start_polling", checked_polling),
                    (
                        Dispatcher,
                        "feed_update",
                        observe_update(
                            Dispatcher.feed_update,
                            evidence,
                            recipient_id,
                            get_faq_matcher,
                        ),
                    ),
                    (
                        Bot,
                        "send_message",
                        observe_send(Bot.send_message, evidence, recipient_id),
                    ),
                    (
                        TelegramStreamer,
                        "finalize",
                        observe_finalize(TelegramStreamer.finalize, evidence),
                    ),
                    (
                        FAQMatcher,
                        "refresh_from_db",
                        observe_refresh(FAQMatcher.refresh_from_db, evidence),
                    ),
                ):
                    observations.enter_context(patch.object(target, name, replacement))
            runpy.run_module("main", run_name="__main__")


if __name__ == "__main__":
    main()
