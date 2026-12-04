"""HTTP write uncertainty and scope contracts without an app or live network."""

import asyncio
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import release470_live_run as live


class LiveClientTests(unittest.TestCase):
    def test_only_exact_faq_body_with_optional_native_footer_is_accepted(self):
        expected = {"faq-1": "pipeline-hash"}
        payloads = {"faq-1": {"plain-hash", "native-footer-hash"}}
        for payload in payloads["faq-1"]:
            live.validate_answer(
                "delivery_accepted",
                {"case_id": "faq-1", "formatted_sha256": payload},
                expected,
                payloads,
            )
        with self.assertRaises(RuntimeError):
            live.validate_answer(
                "delivery_accepted",
                {"case_id": "faq-1", "formatted_sha256": "unrelated-body"},
                expected,
                payloads,
            )
        with self.assertRaises(RuntimeError):
            live.validate_answer(
                "pipeline_returned",
                {
                    "case_id": "faq-1",
                    "answer_sha256": "pipeline-hash",
                    "faq_matched": False,
                },
                expected,
                payloads,
            )
        with self.assertRaises(RuntimeError):
            live.validate_answer(
                "answer_finalized",
                {"case_id": "faq-1", "answer_sha256": "pipeline-hash", "parts": 0},
                expected,
                payloads,
            )

    def test_no_implicit_live_run_without_an_explicit_operation(self):
        with (
            patch.object(live.sys, "argv", ["live_run"]),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            with self.assertRaises(SystemExit) as failure:
                live.main()
        self.assertEqual(failure.exception.code, 2)

    def test_only_successful_native_get_updates_is_counted(self):
        async def run():
            calls = []
            result = {}
            value = []

            async def native(bot, method):
                if getattr(method, "fail", False):
                    raise RuntimeError("network failure")
                return value

            observed = live.observe_telegram_calls(
                native, result, lambda: calls.append(1)
            )
            update = type("GetUpdates", (), {})()
            self.assertIs(await observed(None, update), value)
            await observed(None, object())
            update.fail = True
            with self.assertRaises(RuntimeError):
                await observed(None, update)
            self.assertEqual(result["successful_polling_cycles"], 1)
            self.assertEqual(calls, [1])

        asyncio.run(run())

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        directory = Path(temporary.name)
        self.owned, self.plan = directory / "owned.json", directory / "plan.json"
        self.owned.write_text(json.dumps({"faq_id": "own-record", "cleaned": False}))
        self.plan.write_text(
            json.dumps({"questions": {"faq-1": "owned question", "faq-2": "owned alias"}})
        )
        self.requests = []
        self.answer = live.V1
        self.fail_update = False
        outer = self

        class Connection:
            def __init__(self, host, port, timeout):
                outer.assertEqual((host, port, timeout), ("api", 8000, 30))

            def request(self, method, path, body, headers):
                outer.requests.append((method, path))
                if path.endswith("/login"):
                    status, payload = 200, {"access_token": "never-export-token"}
                elif method == "GET":
                    status, payload = (
                        200,
                        {
                            "items": [
                                {
                                    "id": "own-record",
                                    "question": "owned question",
                                    "answer": outer.answer,
                                }
                            ]
                        },
                    )
                elif method == "PUT":
                    outer.answer = live.V2
                    status, payload = (
                        (500, {}) if outer.fail_update else (200, {"answer": live.V2})
                    )
                else:
                    status, payload = 204, None
                self.status, self.payload = (
                    status,
                    json.dumps(payload).encode() if payload else b"",
                )

            def getresponse(self):
                return self

            def read(self, size):
                return self.payload

            def close(self):
                pass

        self.connection = Connection

    def run_operation(self, operation):
        with (
            patch.object(live, "OWNED", self.owned),
            patch.object(live, "PLAN", self.plan),
            patch.object(
                live.sys,
                "stdin",
                io.StringIO(
                    '{"username":"synthetic","password":"never-export-password"}'
                ),
            ),
            patch.object(live.http.client, "HTTPConnection", self.connection),
        ):
            return live.http_operation(operation)

    def test_native_network_update_cleanup_and_no_credentials_in_receipt(self):
        update = self.run_operation("update")
        cleanup = self.run_operation("cleanup")
        self.assertEqual(update["status"], 200)
        self.assertEqual(cleanup["status"], 204)
        self.assertTrue(json.loads(self.owned.read_text())["cleaned"])
        self.assertNotIn("never-export", json.dumps([update, cleanup]))
        self.assertNotIn("own-record", json.dumps([update, cleanup]))

    def test_unknown_update_is_not_retried_or_silently_deleted(self):
        self.fail_update = True
        with self.assertRaises(RuntimeError):
            self.run_operation("update")
        self.assertEqual(json.loads(self.owned.read_text())["network_pending"], "update")
        with self.assertRaises(RuntimeError):
            self.run_operation("cleanup")
        self.assertEqual(sum(method == "PUT" for method, _ in self.requests), 1)
        self.assertFalse(any(method == "DELETE" for method, _ in self.requests))

    def test_wrong_version_or_existing_pending_prevents_any_mutation(self):
        self.answer = "not the owned version"
        with self.assertRaises(RuntimeError):
            self.run_operation("update")
        self.assertFalse(any(method in {"PUT", "DELETE"} for method, _ in self.requests))
