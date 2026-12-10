"""Offline observation contracts, no app imports, provider calls or credentials."""

import json
import tempfile
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

from tools.admission_usage import IndexingLimit
from tools.release470_live_evidence import (
    Evidence,
    ObserveAPI,
    digest,
    observe_answer,
    observe_faq_update,
    observe_finalize,
    observe_lifespan,
    observe_polling,
    observe_refresh,
    observe_send,
    observe_update,
)


class LiveEvidenceTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "evidence.jsonl"
        self.question = "owned synthetic question"
        self.alias = "owned synthetic alias"
        self.plan = {"faq-1": digest(self.question), "faq-2": digest(self.alias)}
        self.evidence = Evidence(
            self.path,
            "bot",
            self.plan,
            {
                "faq-1": digest("version one"),
                "faq-2": digest("version two"),
            },
        )
        self.addCleanup(self.evidence.close)
        self.matcher = SimpleNamespace(
            _index=(
                [self.question, self.alias],
                ["version one", "version one"],
                [],
            )
        )

    def rows(self):
        return [json.loads(line) for line in self.path.read_text().splitlines()]

    def incoming(self, *, update_id=1, recipient=123, text=None):
        return SimpleNamespace(
            update_id=update_id,
            message=SimpleNamespace(
                text=self.question if text is None else text,
                chat=SimpleNamespace(id=recipient, type="private"),
                from_user=SimpleNamespace(id=recipient),
            ),
        )

    async def test_complete_native_call_chain_records_accept_and_finalize(self):
        delivered = []

        async def send(chat_id, text):
            delivered.append(text)
            return object()

        observed_send = observe_send(send, self.evidence, 123)

        async def finalize(text):
            await observed_send(123, text)

        async def pipeline(message):
            return SimpleNamespace(
                text="version one", sources=[], trace=SimpleNamespace(faq_matched=True)
            )

        answer = observe_answer(pipeline, self.evidence)
        final = observe_finalize(finalize, self.evidence)

        async def dispatch(update):
            result = await answer(update.message.text)
            await final(result.text)

        update = observe_update(dispatch, self.evidence, 123, lambda: self.matcher)

        async def poll():
            await update(self.incoming())
            await update(self.incoming(update_id=2))  # Same case is not resent.

        await observe_polling(poll, self.evidence, lambda: self.matcher)()
        events = [row["event"] for row in self.rows()]
        self.assertEqual(delivered, ["version one"])
        self.assertEqual(events.count("question_received"), 1)
        self.assertLess(
            events.index("delivery_accepted"), events.index("answer_finalized")
        )
        self.assertFalse(self.evidence.polling)
        exported = self.path.read_text()
        self.assertNotIn(self.question, exported)
        self.assertNotIn("version one", exported)
        self.assertNotIn("chat_id", exported)

    async def test_synthetic_unknown_recipient_and_early_v2_never_dispatch(self):
        called = AsyncMock()

        async def dispatch(update):
            await called(update)

        update = observe_update(dispatch, self.evidence, 123, lambda: self.matcher)
        await update(self.incoming())
        self.evidence.polling = True
        await update(self.incoming(recipient=456))
        await update(self.incoming(text="unapproved"))
        await update(self.incoming(text=self.alias))  # Cache still contains v1.
        called.assert_not_awaited()
        self.matcher._index[1][1] = "version two"
        await update(self.incoming(text=self.alias))
        called.assert_awaited_once()

    async def test_pipeline_without_ingress_is_refused(self):
        original = AsyncMock()
        with self.assertRaises(IndexingLimit):
            await observe_answer(original, self.evidence)("synthetic")
        original.assert_not_awaited()

    async def test_failed_delivery_does_not_finalize_a_partial_answer(self):
        async def send(chat_id, text):
            raise RuntimeError("do-not-export-provider-detail")

        sending = observe_send(send, self.evidence, 123)

        async def finalize(text):
            await sending(123, text)

        async def pipeline(message):
            return SimpleNamespace(
                text="version one", sources=[], trace=SimpleNamespace(faq_matched=True)
            )

        answering = observe_answer(pipeline, self.evidence)
        finalizing = observe_finalize(finalize, self.evidence)

        async def dispatch(update):
            answer = await answering(update.message.text)
            await finalizing(answer.text)

        self.evidence.polling = True
        with self.assertRaises(RuntimeError):
            await observe_update(dispatch, self.evidence, 123)(self.incoming())
        events = [row["event"] for row in self.rows()]
        self.assertNotIn("delivery_accepted", events)
        self.assertNotIn("answer_finalized", events)
        self.assertNotIn("do-not-export-provider-detail", self.path.read_text())

    async def test_no_arbitrary_strings_or_extra_fields_or_overwrite(self):
        with self.assertRaises(IndexingLimit):
            self.evidence.record("service_ready", token="do-not-export")
        with self.assertRaises(IndexingLimit):
            self.evidence.record("pipeline_returned", answer_sha256="do-not-export")
        with self.assertRaises(FileExistsError):
            Evidence(self.path, "bot", self.plan)

    async def test_api_edit_and_cache_observation_preserve_native_result(self):
        self.evidence.component = "api"
        result = SimpleNamespace(answer="version two")

        async def updating(item):
            return result

        original = observe_faq_update(updating, self.evidence, lambda: self.matcher)

        async def application(scope, receive, send):
            self.assertIs(await original(SimpleNamespace(question=self.question)), result)
            await send({"type": "http.response.start", "status": 200})
            await send({"type": "http.response.body", "body": b"{}"})

        sent = []
        await ObserveAPI(application, self.evidence)(
            {"type": "http", "method": "PUT", "path": "/api/v1/faq/private-fixture-id"},
            AsyncMock(),
            AsyncMock(side_effect=sent.append),
        )
        rows = self.rows()
        self.assertEqual(rows[-1]["event"], "api_response_complete")
        self.assertEqual(rows[-1]["status"], 200)
        self.assertEqual(rows[-1]["answer_sha256"], digest("version two"))
        cache = next(row for row in rows if row["event"] == "cache_snapshot")
        self.assertEqual(cache["answer_sha256"], digest("version one"))
        self.assertNotIn("private-fixture-id", self.path.read_text())

    async def test_observers_do_not_add_refresh_or_lifespan_work(self):
        refresh = AsyncMock(return_value="unchanged-result")
        result = await observe_refresh(refresh, self.evidence)(self.matcher)
        self.assertEqual(result, "unchanged-result")
        refresh.assert_awaited_once_with(self.matcher)

        @asynccontextmanager
        async def lifespan(app):
            yield {"native": True}

        async with observe_lifespan(lifespan, self.evidence, lambda: self.matcher)(
            object()
        ) as state:
            self.assertEqual(state, {"native": True})
        self.assertEqual(self.rows()[-1]["event"], "service_ready")
