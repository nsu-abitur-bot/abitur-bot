"""Bounded real-polling FAQ continuation using the existing isolated runner.

Run prepare/listen/cleanup through the installed metered pilot worker. The tiny
HTTP subprocess has no provider credentials and talks only to the isolated API.
"""

import argparse
import asyncio
import contextlib
import hashlib
import http.client
import importlib.util
import json
import logging
import os
import re
import secrets
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

REPORTS = Path("/reports")
OWNED = REPORTS / "faq-live-records-20261204.json"
RESULT = REPORTS / "faq-live-result-20261204.json"
PLAN = REPORTS / "pilot-plan-approved-2026-11-21.json"
RUN_ID = "20261204"
V1 = "EVAL470 synthetic answer v1"
V2 = "EVAL470 synthetic answer v2"


def load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).with_name(filename)
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Missing reviewed continuation module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def now() -> str:
    return datetime.now(UTC).isoformat()


def validate_answer(event: str, fields: dict, expected: dict, payloads: dict) -> None:
    case = fields.get("case_id")
    if event == "pipeline_returned" and (
        not fields.get("faq_matched") or fields.get("answer_sha256") != expected[case]
    ):
        raise RuntimeError("Pipeline did not return the expected FAQ version")
    if (
        event == "delivery_accepted"
        and fields.get("formatted_sha256") not in payloads[case]
    ):
        raise RuntimeError("Telegram accepted a different answer body")
    if event == "answer_finalized" and (
        fields.get("parts") != 1 or fields.get("answer_sha256") != expected[case]
    ):
        raise RuntimeError("Expected one complete control-answer message")


def observe_telegram_calls(function, result: dict, save):
    async def called(bot, method, *args, **kwargs):
        value = await function(bot, method, *args, **kwargs)
        if type(method).__name__ == "GetUpdates":
            result["successful_polling_cycles"] = (
                result.get("successful_polling_cycles", 0) + 1
            )
            result["last_poll_completed_at_utc"] = now()
            save()
        return value

    return called


def http_operation(operation: str) -> dict:
    # This subprocess receives credentials only for the native API login. No
    # model key, session, password or JWT is written to its public receipt.
    credentials = json.load(sys.stdin)
    manifest = json.loads(OWNED.read_text())
    plan = json.loads(PLAN.read_text())
    if manifest.get("cleaned") or manifest.get("network_pending"):
        raise RuntimeError("Previous API write needs reconciliation")
    connection = http.client.HTTPConnection("api", 8000, timeout=30)
    token = ""

    def request(method: str, path: str, body=None) -> tuple[int, dict]:
        headers = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = "Bearer " + token
        connection.request(
            method, path, json.dumps(body) if body is not None else None, headers
        )
        response = connection.getresponse()
        data = response.read(1_000_001)
        if len(data) > 1_000_000:
            raise RuntimeError("Unexpected API response size")
        return response.status, json.loads(data) if data else {}

    try:
        status, body = request("POST", "/api/v1/auth/login", credentials)
        if status != 200:
            raise RuntimeError("Isolated login failed")
        token = body["access_token"]
        status, body = request("GET", "/api/v1/faq")
        owned = [row for row in body["items"] if row["id"] == manifest["faq_id"]]
        if (
            status != 200
            or len(owned) != 1
            or owned[0]["question"] != plan["questions"]["faq-1"]
        ):
            raise RuntimeError("Unverified owned FAQ")
        if owned[0]["answer"] != (V1 if operation == "update" else V2):
            raise RuntimeError("Unexpected owned FAQ version")
        manifest["network_pending"] = operation
        OWNED.write_text(json.dumps(manifest))
        started = now()
        if operation == "update":
            status, body = request(
                "PUT",
                f"/api/v1/faq/{manifest['faq_id']}",
                {
                    "question": plan["questions"]["faq-1"],
                    "aliases": [plan["questions"]["faq-2"]],
                    "answer": V2,
                },
            )
            if status != 200 or body["answer"] != V2:
                raise RuntimeError("FAQ update not confirmed")
        else:
            status, _ = request("DELETE", f"/api/v1/faq/{manifest['faq_id']}")
            if status != 204:
                raise RuntimeError("FAQ cleanup not confirmed")
            manifest["cleaned"] = True
        manifest["network_pending"] = None
        OWNED.write_text(json.dumps(manifest))
        return {
            "operation": operation,
            "status": status,
            "started_at_utc": started,
            "completed_at_utc": now(),
            "network_api_used": True,
            "provider_calls_by_http_client": 0,
        }
    finally:
        connection.close()


async def network(operation: str, credentials: dict) -> dict:
    def execute():
        result = subprocess.run(
            [sys.executable, __file__, "--http", operation, "--run-id", RUN_ID],
            input=json.dumps(credentials),
            capture_output=True,
            text=True,
            timeout=100,
            env={"PATH": "/usr/local/bin:/usr/bin:/bin", "PYTHON_DOTENV_DISABLED": "1"},
        )
        if result.returncode:
            raise RuntimeError("Isolated HTTP client failed; reconcile owned manifest")
        return json.loads(result.stdout)

    return await asyncio.to_thread(execute)


async def listen(plan: dict, ledger, result: dict, save) -> None:
    from aiogram import Bot, Dispatcher
    from sqlalchemy import func, select

    from api.auth.security import hash_password
    from bootstrap.runtime_settings import runtime_settings
    from bot import core, telegram_bot
    from bot.streaming import TelegramStreamer
    from config.instance import get_setting
    from db.postgres.db import AsyncSessionLocal, engine
    from db.postgres.models import Admin, FaqEntry
    from faq.matcher import FAQMatcher, get_faq_matcher
    from faq.updates import watch_faq_updates
    from pipeline import llm_client

    observers = load("live470_observers", "release470_live_evidence_20261204.py")
    case_plan = {key: plan["case_plan"][key] for key in ("faq-1", "faq-2")}
    expected = {
        key: hashlib.sha256(value.encode()).hexdigest()
        for key, value in (("faq-1", V1), ("faq-2", V2))
    }
    footer = getattr(core.BotReply, "_with_feedback_footer", lambda text: text)
    payloads = {
        key: {expected[key], hashlib.sha256(footer(value).encode()).hexdigest()}
        for key, value in (("faq-1", V1), ("faq-2", V2))
    }
    events = observers.Evidence(
        REPORTS / f"live-{RUN_ID}-bot.jsonl", "bot", case_plan, expected, f"live-{RUN_ID}"
    )
    recipient = json.loads(Path("/run/eval470/recipient.json").read_text())["chat_id"]
    if type(recipient) is not int or recipient <= 0:
        raise RuntimeError("Unverified private recipient")
    completed = {case: asyncio.Event() for case in case_plan}
    original_record = events.record

    def record(event, **fields):
        original_record(event, **fields)
        # Publish only this already-filtered observer's events. Avoid a later
        # privileged read of the private journal to export our own evidence.
        result.setdefault("events", []).append(
            {"event": event, "at_utc": now(), **fields}
        )
        validate_answer(event, fields, expected, payloads)
        if event == "question_received":
            result["received_questions"] = result.get("received_questions", 0) + 1
            save()
        if event == "answer_finalized":
            completed[fields["case_id"]].set()
            result.setdefault("delivered", []).append(
                {"case_id": fields["case_id"], "at_utc": now()}
            )
            save()

    events.record = record

    async def monitor():
        while True:
            memory = int(Path("/sys/fs/cgroup/memory.current").read_text())
            result["worker_peak_memory_bytes"] = max(
                result.get("worker_peak_memory_bytes", 0), memory
            )
            for line in Path("/proc/self/status").read_text().splitlines():
                if line.startswith("VmHWM:"):
                    result["worker_peak_rss_kib"] = int(line.split()[1])
            available = (
                int(
                    next(
                        line.split()[1]
                        for line in Path("/proc/meminfo").read_text().splitlines()
                        if line.startswith("MemAvailable:")
                    )
                )
                / 1024
            )
            result["minimum_host_available_mib"] = min(
                result.get("minimum_host_available_mib", available), available
            )
            await asyncio.sleep(0.5)

    watcher = polling = None
    monitoring = asyncio.create_task(monitor())
    admin_id = None
    username, password = "EVAL470-live-" + secrets.token_hex(8), secrets.token_urlsafe(24)
    try:
        async with runtime_settings():
            if (
                get_setting("FAQ_EMBEDDING_PROVIDER") != "cloudru"
                or get_setting("DEEPSEEK_MODEL") != "deepseek-flash"
                or (engine.url.host, engine.url.database) != ("postgres", "eval470")
            ):
                raise RuntimeError("Unexpected isolated runtime")
            matcher = get_faq_matcher()
            await matcher.refresh_from_db()
            async with AsyncSessionLocal() as db:
                admin = Admin(
                    username=username,
                    password_hash=hash_password(password),
                    role="admin",
                    is_active=True,
                )
                db.add(admin)
                await db.commit()
                await db.refresh(admin)
                admin_id = admin.id
                private = json.loads(OWNED.read_text())
                private["live_admin_id"] = str(admin_id)
                OWNED.write_text(json.dumps(private))
            observed = observers.observe_answer(llm_client.ask_local_llm, events)
            polling_original = observers.observe_polling(
                Dispatcher.start_polling, events, get_faq_matcher
            )

            async def native_polling(dispatcher, *bots, **kwargs):
                result["bot_username"] = (await bots[0].get_me()).username
                result["waiting_for"] = "faq-1"
                save()
                return await polling_original(dispatcher, *bots, **kwargs)

            with contextlib.ExitStack() as patches:
                for target, name, value in (
                    (core, "ask_local_llm", observed),
                    (Dispatcher, "start_polling", native_polling),
                    (Bot, "__call__", observe_telegram_calls(Bot.__call__, result, save)),
                    (
                        Dispatcher,
                        "feed_update",
                        observers.observe_update(
                            Dispatcher.feed_update, events, recipient, get_faq_matcher
                        ),
                    ),
                    (
                        Bot,
                        "send_message",
                        observers.observe_send(Bot.send_message, events, recipient),
                    ),
                    (
                        TelegramStreamer,
                        "finalize",
                        observers.observe_finalize(TelegramStreamer.finalize, events),
                    ),
                    (
                        FAQMatcher,
                        "refresh_from_db",
                        observers.observe_refresh(FAQMatcher.refresh_from_db, events),
                    ),
                ):
                    patches.enter_context(patch.object(target, name, value))
                watcher = asyncio.create_task(
                    watch_faq_updates(
                        matcher,
                        engine.url.render_as_string(hide_password=False).replace(
                            "postgresql+asyncpg://", "postgresql://", 1
                        ),
                    )
                )
                polling = asyncio.create_task(telegram_bot.run_telegram_bot())
                await asyncio.wait_for(completed["faq-1"].wait(), 360)
                tasks = list(llm_client._background_tasks)
                if tasks:
                    async with asyncio.timeout(120):
                        await asyncio.gather(*tasks)
                state = ledger.store.snapshot()
                if state["halted"] or state["pending_or_uncertain"]:
                    raise RuntimeError("Unresolved provider accounting")
                result["api_update"] = await network(
                    "update", {"username": username, "password": password}
                )
                save()
                for _ in range(120):
                    if events.faq_ready(matcher, "faq-2"):
                        break
                    await asyncio.sleep(0.5)
                else:
                    raise RuntimeError("Native NOTIFY did not refresh the bot cache")
                result["waiting_for"] = "faq-2"
                result["bot_cache_v2_at_utc"] = now()
                save()
                await asyncio.wait_for(completed["faq-2"].wait(), 360)
                tasks = list(llm_client._background_tasks)
                if tasks:
                    async with asyncio.timeout(120):
                        await asyncio.gather(*tasks)
                result["api_cleanup"] = await network(
                    "cleanup", {"username": username, "password": password}
                )
                async with AsyncSessionLocal() as db:
                    count = await db.scalar(select(func.count()).select_from(FaqEntry))
                result["faq_baseline_restored"] = count == private["baseline_faq_count"]
                result["completed"] = result["faq_baseline_restored"]
    finally:
        for task in (polling, watcher, monitoring):
            if task:
                task.cancel()
        await asyncio.gather(
            *(task for task in (polling, watcher, monitoring) if task),
            return_exceptions=True,
        )
        if admin_id:
            async with AsyncSessionLocal() as db:
                own = await db.get(Admin, admin_id)
                if own and own.username == username:
                    await db.delete(own)
                    await db.commit()
            result["temporary_admin_removed"] = True
        events.close()
        await llm_client.cleanup_redis()


def main() -> None:
    global RUN_ID, OWNED, RESULT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="20261204")
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--http", choices=("update", "cleanup"))
    operation.add_argument("--phase", choices=("prepare", "listen", "cleanup"))
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9-]{1,40}", args.run_id):
        parser.error("Expected a short unique public run label")
    RUN_ID = args.run_id
    OWNED = REPORTS / f"faq-live-records-{RUN_ID}.json"
    RESULT = REPORTS / f"faq-live-result-{RUN_ID}.json"
    os.environ["PYTHON_DOTENV_DISABLED"] = "1"
    logging.disable(logging.CRITICAL)
    try:
        if args.http:
            print(json.dumps(http_operation(args.http)))
            return
        plan = json.loads(PLAN.read_text())
        continuation = load("live470_continuation", "release470_continue.py")
        original_loader = continuation.load_file

        def reviewed_loader(name, filename):
            if filename == "release470_owner_guard.py":
                return load(name, "release470_owner_guard_20261204.py")
            return original_loader(name, filename)

        setattr(continuation, "load_file", reviewed_loader)
        ledger = continuation.connect_fix(plan, probe=args.phase != "listen")
        if args.phase in ("prepare", "cleanup"):
            helper = load("live470_faq", "release470_faq_api.py")

            async def preparation():
                from sqlalchemy import func, select

                from db.postgres.db import AsyncSessionLocal, engine
                from db.postgres.models import ContentProposal, FaqEntry

                if (engine.url.host, engine.url.database) != ("postgres", "eval470"):
                    raise RuntimeError("Unexpected isolated SQL target")
                async with AsyncSessionLocal() as db:
                    queued = await db.scalar(
                        select(func.count())
                        .select_from(ContentProposal)
                        .where(ContentProposal.status.in_(("queued", "processing")))
                    )
                    exists = await db.scalar(
                        select(func.count())
                        .select_from(FaqEntry)
                        .where(FaqEntry.question == plan["questions"]["faq-1"])
                    )
                if queued or (args.phase == "prepare" and exists):
                    raise RuntimeError("Import queue or control FAQ is not clean")
                if args.phase == "cleanup" and json.loads(OWNED.read_text()).get(
                    "network_pending"
                ):
                    raise RuntimeError("Reconcile the unknown API write before cleanup")
                return await helper.operate(
                    "create" if args.phase == "prepare" else "cleanup",
                    manifest_path=OWNED,
                    application=continuation.faq_application(),
                )

            value = asyncio.run(preparation())
            path = REPORTS / f"faq-live-{args.phase}-{RUN_ID}.json"
            with path.open("x") as output:
                json.dump(value, output)
            print(json.dumps(value))
            return
        with RESULT.open("x"):
            pass
        result = {
            "started_at_utc": now(),
            "completed": False,
            "ingress": "native Telegram polling",
            "budget_before": ledger.store.snapshot(),
        }

        def save():
            result["budget_after"] = ledger.store.snapshot()
            result["memory_current_bytes"] = int(
                Path("/sys/fs/cgroup/memory.current").read_text()
            )
            temporary = RESULT.with_suffix(".tmp")
            temporary.write_text(json.dumps(result, indent=2))
            temporary.replace(RESULT)

        try:
            save()
            asyncio.run(listen(plan, ledger, result, save))
        except BaseException as error:
            result["failed"] = type(error).__name__
        finally:
            result["finished_at_utc"] = now()
            save()
            print(json.dumps(result))
        if not result["completed"]:
            raise SystemExit(1)
    except Exception as error:
        print(json.dumps({"failed": type(error).__name__}))
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
