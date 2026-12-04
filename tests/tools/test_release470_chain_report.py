"""Do not turn partial, synthetic or single-process evidence into acceptance."""

import copy
import unittest
from datetime import UTC, datetime, timedelta

from tools.release470_chain_report import summarize
from tools.release470_live_evidence import digest


def evidence():
    expected = {"faq-1": digest("v1"), "faq-2": digest("v2")}
    base = datetime(2026, 12, 3, tzinfo=UTC)

    def row(component, event, second, **values):
        return {
            "schema": 1,
            "component": component,
            "instance": component * 12,
            "run_label": "unit-fixture",
            "event": event,
            "at_utc": (base + timedelta(seconds=second)).isoformat(),
            **values,
        }

    api = [
        row("api", "cache_snapshot", 0, case_id="faq-1", answer_sha256=expected["faq-1"]),
        row("api", "service_ready", 0),
        row("api", "faq_write_started", 3, request_id="request"),
        row(
            "api",
            "faq_write_returned",
            4,
            request_id="request",
            answer_sha256=expected["faq-2"],
        ),
        row("api", "api_response_complete", 5, request_id="request", status=200),
    ]
    bot = [
        row("bot", "cache_snapshot", 0, case_id="faq-1", answer_sha256=expected["faq-1"]),
        row("bot", "polling_started", 0),
        row(
            "bot", "cache_snapshot", 3.5, case_id="faq-2", answer_sha256=expected["faq-2"]
        ),
    ]
    for case, start in (("faq-1", 1), ("faq-2", 6)):
        bot.extend(
            [
                row("bot", "question_received", start, case_id=case, flow_id=case),
                row(
                    "bot",
                    "pipeline_returned",
                    start + 0.1,
                    flow_id=case,
                    answer_sha256=expected[case],
                    faq_matched=True,
                ),
                row(
                    "bot",
                    "delivery_accepted",
                    start + 1,
                    flow_id=case,
                    answer_sha256=expected[case],
                    formatted_sha256=expected[case],
                    parts=1,
                ),
                row(
                    "bot",
                    "answer_finalized",
                    start + 1.1,
                    flow_id=case,
                    answer_sha256=expected[case],
                    parts=1,
                ),
            ]
        )
    return api, bot, expected


class ChainReportTests(unittest.TestCase):
    def test_correct_pipeline_with_wrong_telegram_payload_cannot_pass(self):
        api, bot, expected = evidence()
        for row in bot:
            if row["event"] == "delivery_accepted":
                row["formatted_sha256"] = digest("different delivered text")
        with self.assertRaises(ValueError):
            summarize(api, bot, expected)

    def test_bounds_and_stale_api_cache_are_explicit_not_acceptance(self):
        api, bot, expected = evidence()
        result = summarize(api, bot, expected)
        self.assertTrue(result["native_polling_chain_observed"])
        self.assertFalse(result["api_cache_has_new_version"])
        self.assertFalse(result["p95_verified"])
        self.assertFalse(result["release_criteria_accepted"])
        self.assertEqual(result["commit_to_bot_cache_lower_seconds"], 0)
        self.assertEqual(result["commit_to_bot_cache_upper_seconds"], 0.5)
        self.assertEqual(result["faq1_delivery_seconds"], 1)

    def test_partial_delivery_and_missing_warm_cache_cannot_pass(self):
        api, bot, expected = evidence()
        with self.assertRaises(ValueError):
            summarize(
                api, [row for row in bot if row["event"] != "answer_finalized"], expected
            )
        with self.assertRaises(ValueError):
            summarize(api[1:], bot, expected)

    def test_same_process_wrong_version_and_duplicate_inputs_cannot_pass(self):
        api, bot, expected = evidence()
        forged = [{**row, "instance": api[0]["instance"]} for row in bot]
        with self.assertRaises(ValueError):
            summarize(api, forged, expected)
        with self.assertRaises(ValueError):
            summarize(api, bot, {**expected, "faq-2": digest("not-v2")})
        duplicate = copy.deepcopy(bot)
        duplicate.append(next(row for row in bot if row["event"] == "question_received"))
        with self.assertRaises(ValueError):
            summarize(api, duplicate, expected)
