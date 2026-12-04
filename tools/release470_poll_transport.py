"""One read-only Telegram long-poll request, without dispatch or an offset.

This diagnoses transport only. It is not evidence of a user's delivered answer.
Only the approved control-message presence is exported, never update bodies/IDs.
"""

import hashlib
import json
import os
import urllib.request
from datetime import UTC, datetime
from pathlib import Path


def main() -> None:
    plan = json.loads(Path("/reports/pilot-plan-approved-2026-11-21.json").read_text())
    recipient = json.loads(Path("/run/eval470/recipient.json").read_text())["chat_id"]
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({"https": "http://telegram-egress:8080"})
    )
    request = urllib.request.Request(
        "https://api.telegram.org/bot" + os.environ["BOT_TOKEN"] + "/getUpdates",
        data=b"timeout=5&limit=100",
    )
    with opener.open(request, timeout=15) as response:
        body = json.load(response)
        status = response.status
    cases = []
    for update in body.get("result", []):
        message = update.get("message", {})
        if (
            message.get("chat", {}).get("id") != recipient
            or message.get("from", {}).get("id") != recipient
        ):
            continue
        digest = hashlib.sha256(message.get("text", "").encode()).hexdigest()
        cases.extend(key for key, value in plan["case_plan"].items() if digest == value)
    result = {
        "at_utc": datetime.now(UTC).isoformat(),
        "http_status": status,
        "telegram_ok": body.get("ok") is True,
        "approved_control_cases_waiting": cases,
        "provider_calls": 0,
        "messages_sent": 0,
        "handlers_dispatched": 0,
        "offset_sent": False,
    }
    with Path("/reports/poll-transport-20261204.json").open("x") as output:
        json.dump(result, output)
    print(json.dumps(result))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(json.dumps({"failed": type(error).__name__}))
        raise SystemExit(1) from None
