import json
from datetime import UTC, datetime, timedelta

import pytest

from tools import monitor
from tools.monitor_probe import error_counts, probe


def test_alert_repeat_recovery():
    state, message = monitor.transition({}, ["api"], 100)
    assert message is None
    state, message = monitor.transition(state, ["api"], 160)
    assert message == "ALERT: api"
    state, message = monitor.transition(state, ["api"], 220)
    assert message is None
    state, message = monitor.transition(state, ["api"], 1960)
    assert message == "ALERT: api"
    state, message = monitor.transition(state, [], 2020)
    assert message is not None and message.startswith("RESOLVED")
    assert monitor.transition(state, [], 2080)[1] is None


def test_single_failure_does_not_alert():
    state, _ = monitor.transition({}, ["api"], 100)
    assert monitor.transition(state, [], 160)[1] is None


def test_error_windows_ignore_tracebacks_and_old_entries():
    now = datetime.now(UTC)
    logs = "\n".join(
        f"{(now - timedelta(seconds=age)).isoformat()} {message}"
        for age, message in [
            (0, "2026-11-11 - pipeline - ERROR - failed"),
            (299, "ERROR:    ASGI failed"),
            (300, "2026-11-11 - bot - CRITICAL - failed"),
            (600, "ERROR: old"),
            (10, '    raise ValueError("ERROR")'),
            (10, "2026-11-11 - bot - INFO - hello"),
        ]
    )
    assert error_counts(logs, now) == (2, 1)


@pytest.mark.parametrize(
    "errors,previous,alert",
    [(4, 0, False), (5, 0, True), (10, 6, False), (12, 6, True), (20, 30, True)],
)
def test_error_thresholds(monkeypatch, errors, previous, alert):
    class Result:
        stdout = json.dumps({"failed": [], "errors": errors, "previous_errors": previous})

    monkeypatch.setattr(monitor.subprocess, "run", lambda *a, **kw: Result())
    assert bool(monitor.check({"ssh": "test", "urls": []})) == alert


def test_unreachable_host(monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("secret stderr")

    monkeypatch.setattr(monitor.subprocess, "run", fail)
    reasons = monitor.check({"ssh": "test", "urls": []})
    assert len(reasons) == 1
    assert "secret" not in str(reasons)


def test_failed_delivery_retried_with_persistent_state(tmp_path, monkeypatch):
    token = tmp_path / "token"
    token.write_text("test")
    state = tmp_path / "state.json"
    config = {
        "token_file": str(token),
        "chat_ids": ["test"],
        "runbook_url": "runbook",
        "targets": [{"name": "nsu"}],
    }
    monkeypatch.setattr(monitor, "check", lambda target: ["api"])
    monitor.run(config, state)

    def fail(*args):
        raise OSError("offline")

    monkeypatch.setattr(monitor, "send", fail)
    with pytest.raises(RuntimeError):
        monitor.run(config, state)
    assert not json.loads(state.read_text())["nsu:test"].get("active")
    messages = []
    monkeypatch.setattr(monitor, "send", lambda *args: messages.append(args[-1]))
    monitor.run(config, state)
    monitor.run(config, state)
    assert len(messages) == 1
    assert "ALERT" in messages[0]


@pytest.mark.parametrize("array", [True, False])
def test_real_probe_subprocess_missing_stopped_unhealthy(tmp_path, array):
    rows = [
        {"Service": "api", "State": "running", "Health": "unhealthy"},
        {"Service": "redis", "State": "exited", "Health": ""},
        {"Service": "postgres", "State": "running", "Health": "healthy"},
    ]
    payload = json.dumps(rows) if array else "\n".join(map(json.dumps, rows))
    fixture = tmp_path / "ps.json"
    fixture.write_text(payload)
    wrapper = tmp_path / "compose"
    wrapper.write_text(f'#!/bin/sh\nif [ "$1" = ps ]; then cat "{fixture}"; fi\n')
    wrapper.chmod(0o700)
    result = probe(str(wrapper), ["api", "redis", "postgres", "bot"])
    assert result == {
        "failed": ["api", "redis", "bot"],
        "errors": 0,
        "previous_errors": 0,
    }


def test_recipients_retry_independently(tmp_path, monkeypatch):
    token = tmp_path / "token"
    token.write_text("test")
    path = tmp_path / "state.json"
    config = {
        "token_file": str(token),
        "chat_ids": ["first", "second"],
        "runbook_url": "runbook",
        "targets": [{"name": "nsu"}],
    }
    monkeypatch.setattr(monitor, "check", lambda target: ["api"])
    sent = []

    def deliver(token, chat, message):
        if chat == "second":
            raise OSError("offline")
        sent.append(chat)

    monkeypatch.setattr(monitor, "send", deliver)
    monitor.run(config, path)
    for _ in range(2):
        with pytest.raises(RuntimeError):
            monitor.run(config, path)
    assert sent == ["first"]
    monkeypatch.setattr(monitor, "send", lambda token, chat, message: sent.append(chat))
    monitor.run(config, path)
    assert sent == ["first", "second"]


def test_local_recovery_cycle(tmp_path, monkeypatch):
    token = tmp_path / "token"
    token.write_text("test")
    path = tmp_path / "state.json"
    config = {
        "token_file": str(token),
        "chat_ids": ["a", "b"],
        "runbook_url": "docs",
        "targets": [{"name": "demo", "local_recovery": {"instance": "demo"}}],
    }
    lock = tmp_path / "lock"
    lock.touch()
    monkeypatch.setattr(monitor, "LOCK", lock)
    rows = {"api": ("abcd", "start", "TimeoutError", "restart")}
    monkeypatch.setattr(monitor, "snapshot", lambda settings: rows)
    monkeypatch.setattr(monitor, "check", lambda target: [])
    actions, messages = [], []
    monkeypatch.setattr(monitor.subprocess, "run", lambda cmd, **kw: actions.append(cmd))
    monkeypatch.setattr(monitor, "send", lambda *args: messages.append(args[-1]))
    for i in range(7):
        monkeypatch.setattr(monitor.time, "time", lambda: 10000 + i * 60)
        if i == 2:
            rows["redis"] = ("db", "start", "unhealthy", "")
        if i == 3:
            del rows["redis"]
        if i == 6:
            rows.clear()
        monitor.run(config, path)
        assert len(actions) == int(i >= 3)
    assert actions == [["docker", "restart", "abcd"]]
    assert "2/3" in messages[0]
    assert "docker restart api" in messages[2]
    assert "RESOLVED" in messages[-1] and "6 мин" in messages[-1]
    assert "TimeoutError" in messages[-1]


def test_recheck_before_recovery(tmp_path, monkeypatch):
    lock = tmp_path / "lock"
    lock.touch()
    monkeypatch.setattr(monitor, "LOCK", lock)
    bad = {"bot": ("cid", "start", "exited", "start")}
    snapshots = iter([bad, bad, bad, {"bot": ("new", "later", "", "")}])
    monkeypatch.setattr(monitor, "snapshot", lambda settings: next(snapshots))
    monkeypatch.setattr(
        monitor.subprocess, "run", lambda *a, **kw: pytest.fail("unexpected start")
    )
    memory = {}
    for now in (100, 160, 220):
        status = monitor.recover({}, memory, [], now)
    assert "изменилось" in status


@pytest.mark.parametrize("exit_code,action", [(0, ""), (1, "start")])
def test_exited_container_policy(monkeypatch, exit_code, action):
    class Result:
        stdout = "\n".join(
            f"{i} "
            + json.dumps({"Status": "exited", "ExitCode": exit_code, "StartedAt": "time"})
            for i in range(5)
        )

    monkeypatch.setattr(monitor.subprocess, "run", lambda *args, **kw: Result())
    rows = monitor.snapshot({"instance": "test"})
    assert rows["web"][-1] == action
    assert rows["redis"][-1] == rows["postgres"][-1] == ""
