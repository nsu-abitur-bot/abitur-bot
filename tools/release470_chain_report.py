"""Summarize exported public evidence; never contacts an application or provider."""

import argparse
import json
from datetime import datetime
from pathlib import Path


def moment(row: dict) -> datetime:
    value = datetime.fromisoformat(row["at_utc"])
    if value.tzinfo is None:
        raise ValueError("Evidence timestamps must include the timezone")
    return value


def delivery(rows: list[dict], case: str, expected: str) -> dict:
    starts = [
        row
        for row in rows
        if row["event"] == "question_received" and row.get("case_id") == case
    ]
    if len(starts) != 1:
        raise ValueError("Expected exactly one observed input per case")
    started = starts[0]
    flow = [row for row in rows if row.get("flow_id") == started["flow_id"]]
    finalized = [row for row in flow if row["event"] == "answer_finalized"]
    accepted = [row for row in flow if row["event"] == "delivery_accepted"]
    answers = [row for row in flow if row["event"] == "pipeline_returned"]
    if (
        len(finalized) != 1
        or len(answers) != 1
        # These control FAQ answers are short plain text. Verify the actual
        # Telegram payload, not merely the pipeline hash copied into events.
        or len(accepted) != 1
        or accepted[0].get("formatted_sha256") != expected
        or finalized[0]["parts"] != len(accepted)
        or not answers[0].get("faq_matched")
        or any(
            row.get("answer_sha256") != expected
            for row in [*accepted, *answers, *finalized]
        )
        or moment(accepted[-1]) > moment(finalized[0])
        or moment(started) > moment(accepted[-1])
    ):
        raise ValueError("No complete delivery of the expected FAQ version")
    return {
        "started": started,
        "accepted": accepted[-1],
        "seconds": (moment(accepted[-1]) - moment(started)).total_seconds(),
    }


def summarize(api: list[dict], bot: list[dict], expected: dict[str, str]) -> dict:
    if not api or not bot:
        raise ValueError("Two evidence files are required")
    for rows, component, ready in (
        (api, "api", "service_ready"),
        (bot, "bot", "polling_started"),
    ):
        if (
            any(
                row.get("schema") != 1 or row.get("component") != component
                for row in rows
            )
            or len({row.get("instance") for row in rows}) != 1
            or len({row.get("run_label") for row in rows}) != 1
            or not any(row["event"] == ready for row in rows)
        ):
            raise ValueError("Evidence does not describe one ready native service")
    if (
        api[0]["instance"] == bot[0]["instance"]
        or api[0]["run_label"] != bot[0]["run_label"]
    ):
        raise ValueError("Expected independent API/bot processes of the same run")
    first = delivery(bot, "faq-1", expected["faq-1"])
    second = delivery(bot, "faq-2", expected["faq-2"])
    written = [
        row
        for row in api
        if row["event"] == "faq_write_returned"
        and row.get("answer_sha256") == expected["faq-2"]
    ]
    if len(written) != 1:
        raise ValueError("Expected exactly one API edit to version two")
    updated = written[0]
    starts = [
        row
        for row in api
        if row["event"] == "faq_write_started"
        and row.get("request_id") == updated["request_id"]
    ]
    responses = [
        row
        for row in api
        if row["event"] == "api_response_complete"
        and row.get("request_id") == updated["request_id"]
        and row.get("status") == 200
    ]
    if len(starts) != 1 or len(responses) != 1:
        raise ValueError("Missing successful API response for the owned edit")
    beginning = starts[0]
    if (
        not moment(first["accepted"])
        <= moment(beginning)
        <= moment(updated)
        <= moment(second["started"])
    ):
        raise ValueError("FAQ edit and bot deliveries are out of sequence")
    for rows in (api, bot):
        if not any(
            row["event"] == "cache_snapshot"
            and row.get("case_id") == "faq-1"
            and row.get("answer_sha256") == expected["faq-1"]
            and moment(row) < moment(beginning)
            for row in rows
        ):
            raise ValueError("Both independent caches must be warm before the edit")
    refreshed = [
        row
        for row in bot
        if row["event"] == "cache_snapshot"
        and row.get("case_id") == "faq-2"
        and row.get("answer_sha256") == expected["faq-2"]
        and moment(beginning) <= moment(row) <= moment(second["started"])
    ]
    if not refreshed:
        raise ValueError("No observed bot cache refresh before the second question")
    cache = refreshed[0]
    api_refreshed = any(
        row["event"] == "cache_snapshot"
        and row.get("answer_sha256") == expected["faq-2"]
        and moment(row) >= moment(updated)
        for row in api
    )
    return {
        "run_label": api[0]["run_label"],
        "native_polling_chain_observed": True,
        "independent_warm_cache_observations": True,
        "api_cache_has_new_version": api_refreshed,
        "faq1_delivery_seconds": first["seconds"],
        "faq2_delivery_seconds": second["seconds"],
        "commit_to_bot_cache_lower_seconds": max(
            0.0, (moment(cache) - moment(updated)).total_seconds()
        ),
        "commit_to_bot_cache_upper_seconds": (
            moment(cache) - moment(beginning)
        ).total_seconds(),
        "edit_start_to_full_delivery_seconds": (
            moment(second["accepted"]) - moment(beginning)
        ).total_seconds(),
        "p95_verified": False,
        "release_criteria_accepted": False,
    }


def read_events(path: Path) -> list[dict]:
    if path.suffix != ".jsonl" or path.is_symlink() or path.stat().st_size > 5_000_000:
        raise ValueError("Expected a small exported evidence JSONL")
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", type=Path, required=True)
    parser.add_argument("--bot", type=Path, required=True)
    parser.add_argument(
        "--plan",
        type=Path,
        default=Path("docs/reports/release-470-data/followup-faq-chain-20261203.json"),
    )
    args = parser.parse_args()
    if args.plan.suffix != ".json" or args.plan.is_symlink():
        parser.error("Expected the public scenario manifest")
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    print(
        json.dumps(
            summarize(
                read_events(args.api), read_events(args.bot), plan["expected_answers"]
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
