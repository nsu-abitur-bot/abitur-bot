"""HTTP write uncertainty and scope contracts without an app or live network."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import release470_live_run as live


class LiveClientTests(unittest.TestCase):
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
