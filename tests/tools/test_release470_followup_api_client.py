"""Network API client contracts using only synthetic credentials and MockTransport."""

import json
import tempfile
import unittest
from pathlib import Path

import httpx

from tools.release470_followup_api_client import operate


class APIClientTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.login = root / "login-fixture.json"
        self.login.write_text(
            json.dumps({"username": "synthetic", "password": "private-password"})
        )
        self.owned = root / "owned.json"
        self.fixture = {
            "question": "control question",
            "aliases": ["control alias"],
            "answer_v1": "one",
            "answer_v2": "two",
        }
        self.plan = {"fixture": self.fixture}
        self.rows = []
        self.writes = []
        self.uncertain_create = False
        self.auth_ok = True

    def request(self, request):
        if request.url.path == "/api/v1/auth/login":
            self.assertEqual(json.loads(request.content)["password"], "private-password")
            return (
                httpx.Response(200, json={"access_token": "private-token"})
                if self.auth_ok
                else httpx.Response(401)
            )
        self.assertEqual(request.headers["Authorization"], "Bearer private-token")
        if request.method == "GET":
            return httpx.Response(200, json={"items": self.rows})
        self.writes.append(request.method)
        if request.method == "POST":
            self.rows = [{**json.loads(request.content), "id": "private-owned-id"}]
            if self.uncertain_create:
                return httpx.Response(500)
            return httpx.Response(201, json=self.rows[0])
        if request.method == "PUT":
            self.rows[0].update(json.loads(request.content))
            return httpx.Response(200, json=self.rows[0])
        self.rows = []
        return httpx.Response(204)

    def client(self):
        client = httpx.Client(
            base_url="http://api:8000", transport=httpx.MockTransport(self.request)
        )
        self.addCleanup(client.close)
        return client

    def test_create_update_cleanup_preserve_native_statuses_and_privacy(self):
        client = self.client()
        results = [operate(client, "create", self.plan, self.login, self.owned)]
        results.append(operate(client, "update", self.plan, self.login, self.owned))
        with self.assertRaises(RuntimeError):
            operate(client, "update", self.plan, self.login, self.owned)
        results.append(operate(client, "cleanup", self.plan, self.login, self.owned))
        self.assertEqual([row["http_status"] for row in results], [201, 200, 204])
        self.assertTrue(results[-1]["faq_baseline_count_restored"])
        self.assertEqual(self.writes, ["POST", "PUT", "DELETE"])
        for marker in ("private-password", "private-token", "private-owned-id"):
            self.assertNotIn(marker, json.dumps(results))

    def test_uncertain_write_is_not_retried_or_adopted(self):
        client = self.client()
        self.uncertain_create = True
        with self.assertRaises(RuntimeError):
            operate(client, "create", self.plan, self.login, self.owned)
        self.assertEqual(json.loads(self.owned.read_text())["pending"], "create")
        with self.assertRaises(RuntimeError):
            operate(client, "create", self.plan, self.login, self.owned)
        with self.assertRaises(RuntimeError):
            operate(client, "cleanup", self.plan, self.login, self.owned)
        self.assertEqual(self.writes, ["POST"])

    def test_failed_auth_does_not_create_any_fixture_or_state(self):
        self.auth_ok = False
        with self.assertRaises(RuntimeError):
            operate(self.client(), "create", self.plan, self.login, self.owned)
        self.assertFalse(self.owned.exists())
        self.assertEqual(self.writes, [])
