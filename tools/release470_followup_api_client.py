"""Lightweight client for the running isolated API; no second app or provider SDK.

The operator supplies the existing API-login-only mount. No credential, JWT,
FAQ ID or response body is printed or placed in a public receipt.
"""

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any

import httpx

ALLOWED_API = {
    "http://api:8000",
    "http://172.30.100.10:8000",
    "http://172.30.101.10:8000",
}
LOGIN = Path("/run/eval470/admin.json")
PLAN = Path("/reports/followup-faq-chain-20261203.json")
OWNED = Path("/reports/followup-owned-faq-20261203.json")


def login(client: httpx.Client, path: Path) -> str:
    # This file is authorized only as input to the native API login operation.
    credentials = json.loads(path.read_text(encoding="utf-8"))
    if not all(
        isinstance(credentials.get(key), str) and credentials[key]
        for key in ("username", "password")
    ):
        raise RuntimeError("Invalid API login mount")
    response = client.post(
        "/api/v1/auth/login",
        json={key: credentials[key] for key in ("username", "password")},
    )
    if response.status_code != 200:
        raise RuntimeError("Isolated API login failed")
    token = response.json().get("access_token")
    if not isinstance(token, str) or not token:
        raise RuntimeError("No API access token")
    return token


def save_owned(path: Path, state: dict) -> None:
    path.write_text(json.dumps(state), encoding="utf-8")


def operate(
    client: httpx.Client, operation: str, plan: dict, credentials: Path, owned: Path
) -> dict:
    client.headers["Authorization"] = "Bearer " + login(client, credentials)
    fixture = plan["fixture"]

    def items() -> list[dict]:
        response = client.get("/api/v1/faq")
        if response.status_code != 200:
            raise RuntimeError("Cannot verify the isolated FAQ state")
        return response.json()["items"]

    rows = items()
    if operation == "create":
        if any(row["question"] == fixture["question"] for row in rows):
            raise RuntimeError("The control question already exists; do not adopt it")
        fd = os.open(owned, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        os.close(fd)
        state: dict[str, Any] = {
            "baseline_count": len(rows),
            "id": None,
            "pending": "create",
            "cleaned": False,
        }
    else:
        state = json.loads(owned.read_text(encoding="utf-8"))
        if state["cleaned"] or state.get("pending"):
            raise RuntimeError("Record already cleaned or prior write is unconfirmed")
        if operation == "update" and state.get("version") != 1:
            raise RuntimeError("The controlled edit has already been performed")
        selected = [row for row in rows if row["id"] == state["id"]]
        if (
            len(selected) != 1
            or selected[0]["question"] != fixture["question"]
            or selected[0]["aliases"] != fixture["aliases"]
        ):
            raise RuntimeError("The saved ID is not the owned control FAQ")
        if selected[0]["answer"] not in {fixture["answer_v1"], fixture["answer_v2"]}:
            raise RuntimeError("The owned FAQ was modified outside this scenario")
        state["pending"] = operation
    save_owned(owned, state)
    payload = {
        "question": fixture["question"],
        "aliases": fixture["aliases"],
        "answer": fixture["answer_v1"] if operation == "create" else fixture["answer_v2"],
    }
    if operation == "create":
        response = client.post("/api/v1/faq", json=payload)
        if response.status_code != 201:
            raise RuntimeError("Create did not return 201; reconcile before retry")
        body = response.json()
        if any(body.get(key) != value for key, value in payload.items()):
            raise RuntimeError("Unexpected created FAQ; reconcile its ownership")
        state["id"] = body["id"]
        state["version"] = 1
    elif operation == "update":
        response = client.put(f"/api/v1/faq/{state['id']}", json=payload)
        if response.status_code != 200:
            raise RuntimeError("Update did not return 200; reconcile before retry")
        if response.json()["answer"] != fixture["answer_v2"]:
            raise RuntimeError("The API did not return version two")
        state["version"] = 2
    else:
        response = client.delete(f"/api/v1/faq/{state['id']}")
        if response.status_code != 204:
            raise RuntimeError("Cleanup did not return 204; reconcile before retry")
        state["cleaned"] = True
    state["pending"] = None
    save_owned(owned, state)
    result = {
        "operation": operation,
        "http_status": response.status_code,
        "network_api_used": True,
        "provider_calls_by_client": 0,
    }
    if operation == "cleanup":
        result["faq_baseline_count_restored"] = len(items()) == state["baseline_count"]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", choices=sorted(ALLOWED_API), required=True)
    parser.add_argument(
        "--operation", choices=("create", "update", "cleanup"), required=True
    )
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not args.execute:
        parser.error("The isolated scenario must be explicitly authorized")
    logging.disable(logging.CRITICAL)
    try:
        plan = json.loads(PLAN.read_text(encoding="utf-8"))
        with httpx.Client(
            base_url=args.api, timeout=30, follow_redirects=False, trust_env=False
        ) as client:
            print(json.dumps(operate(client, args.operation, plan, LOGIN, OWNED)))
    except BaseException as error:
        print(
            json.dumps(
                {
                    "failed": type(error).__name__,
                    "write_state_may_require_reconciliation": True,
                }
            )
        )
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
