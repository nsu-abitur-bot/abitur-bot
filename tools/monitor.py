"""External monitor. Run once per minute with a systemd timer."""

import argparse
import fcntl
import json
import os
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from pathlib import Path


def transition(state: dict, reasons: list[str], now: float) -> tuple[dict, str | None]:
    state = dict(state)
    state["failures"] = state.get("failures", 0) + 1 if reasons else 0
    message = None
    if reasons and state["failures"] >= 2:
        if not state.get("active") or now - state.get("sent_at", 0) >= 1800:
            message = "ALERT: " + "; ".join(reasons)
            state.update(active=True, sent_at=now)
    elif not reasons and state.get("active"):
        message = "RESOLVED: проверки прошли; проверьте ответ бота вручную"
        state.update(active=False, sent_at=now)
    return state, message


def check(target: dict) -> list[str]:
    reasons = []
    try:
        command = target.get("probe_command") or [
            "ssh",
            "-oBatchMode=yes",
            "-oStrictHostKeyChecking=yes",
            "-oConnectTimeout=10",
            target["ssh"],
            "probe",
        ]
        result = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        data = json.loads(result.stdout)
        if data["failed"]:
            reasons.append("контейнеры: " + ", ".join(data["failed"]))
        current, previous = data["errors"], data["previous_errors"]
        if current >= 20 or (current >= 5 and current >= 2 * max(previous, 1)):
            reasons.append(f"ERROR/CRITICAL за 5 мин: {current}, ранее: {previous}")
    except Exception:
        reasons.append("сервер/SSH/Docker или сбор метрик недоступен")
    for url in target["urls"]:
        issue = http_issue(url)
        if issue:
            parsed = urllib.parse.urlsplit(url)
            reasons.append(f"{parsed.hostname}{parsed.path}: {issue}")
    return reasons


LOCK = Path("/run/lock/abitur-deploy.lock")
APPS = ("api", "web", "bot")


def http_issue(url: str) -> str:
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            return "" if response.status == 200 else f"HTTP {response.status}"
    except urllib.error.HTTPError as error:
        return f"HTTP {error.code}"
    except (TimeoutError, urllib.error.URLError) as error:
        return type(getattr(error, "reason", error)).__name__
    except Exception as error:
        return type(error).__name__


def local_issue(service: str, info: dict, settings: dict) -> str:
    if info["Status"] != "running":
        return f"{info['Status']} (exit {info['ExitCode']})"
    health = info.get("Health", {}).get("Status", "")
    if health and health != "healthy":
        return health
    if service != "bot":
        return http_issue("http://127.0.0.1:" + settings[service])
    result = subprocess.run(
        [
            "nsenter",
            "-t",
            str(info["Pid"]),
            "-n",
            "curl",
            "-q",
            "--noproxy",
            "*",
            "-s",
            "-o",
            "/dev/null",
            "-w",
            "%{http_code}",
            "--max-time",
            "5",
            "http://127.0.0.1:8080/healthz",
        ],
        capture_output=True,
        text=True,
        timeout=8,
    )
    if result.returncode:
        return f"curl {result.returncode}"
    return "" if result.stdout == "200" else f"HTTP {result.stdout}"


def snapshot(settings: dict) -> dict:
    services = (*APPS, "postgres", "redis")
    names = [f"abitur-{settings['instance']}-{service}-1" for service in services]
    raw = subprocess.run(
        [
            "docker",
            "inspect",
            "--type",
            "container",
            "--format",
            "{{.Id}} {{json .State}}",
            *names,
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    ).stdout
    result = {}
    for service, line in zip(services, raw.splitlines(), strict=True):
        cid, data = line.split(" ", 1)
        info = json.loads(data)
        if service in APPS:
            issue = local_issue(service, info, settings)
            action = ""
            if info["Status"] == "exited" and info["ExitCode"] != 0:
                action = "start"
            elif info["Status"] == "running" and (
                issue
                in {
                    "unhealthy",
                    "ConnectionRefusedError",
                    "TimeoutError",
                    "ConnectionResetError",
                    "curl 7",
                    "curl 28",
                    "curl 52",
                    "curl 56",
                }
                or issue.startswith("HTTP 5")
            ):
                action = "restart"
            result[service] = (cid, info["StartedAt"], issue, action)
        elif (
            info["Status"] != "running"
            or info.get("Health", {}).get("Status") != "healthy"
        ):
            result[service] = (
                cid,
                info["StartedAt"],
                info["Status"] + "/" + info.get("Health", {}).get("Status", "?"),
                "",
            )
    return result


def recover(settings: dict, memory: dict, reasons: list[str], now: float) -> str:
    try:
        rows = snapshot(settings)
    except Exception:
        memory.pop("streak", None)
        reasons.append("Локальная проверка Docker недоступна")
        return "автоматика приостановлена"
    previous = memory.get("streak", {})
    memory["streak"] = {}
    candidates = []
    for service, (cid, started, issue, action) in rows.items():
        if not issue:
            continue
        reasons.append(f"{service} локально: {issue}")
        if not action:
            continue
        key = f"{service}/{cid}/{started}/{action}"
        count, last = previous.get(key, [0, 0])
        count = count + 1 if 0 < now - last < 150 else 1
        memory["streak"][key] = [count, now]
        candidates.append((service, count, action))
    if "postgres" in rows or "redis" in rows:
        return "проверьте PostgreSQL и Redis, перезапуск заблокирован"
    if not candidates:
        return "нет оснований для перезапуска"
    for service, count, action in candidates:
        if count < 3 or now - memory.get(service, -1800) < 1800:
            continue
        try:
            with LOCK.open("rb") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fresh = snapshot(settings)
                if (
                    "postgres" in fresh
                    or "redis" in fresh
                    or fresh[service] != rows[service]
                ):
                    return "состояние изменилось, ждём следующей проверки"
                memory[service] = now
                memory["streak"] = {}
                subprocess.run(
                    ["docker", action, rows[service][0]],
                    check=True,
                    capture_output=True,
                    timeout=40,
                )
                return f"docker {action} {service} выполнен, проверка через минуту"
        except Exception:
            if memory.get(service) == now:
                return f"docker {action} {service} не подтверждён, проверьте вручную"
            return "не удалось получить блокировку или перепроверить сервис"
    return ", ".join(
        f"{service}: пауза после попытки"
        if now - memory.get(service, -1800) < 1800
        else f"{service}: сбой {count}/3"
        for service, count, _ in candidates
    )


def send(token: str, chat_id: str, message: str) -> None:
    request = urllib.request.Request(
        f"https://api.telegram.org/bot{token}/sendMessage",
        data=urllib.parse.urlencode({"chat_id": chat_id, "text": message}).encode(),
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=15) as response:
        if not json.load(response).get("ok"):
            raise RuntimeError("delivery failed")


def run(config: dict, path: Path, test: bool = False) -> None:
    token = Path(config["token_file"]).read_text().strip()
    if test:
        for chat_id in config["chat_ids"]:
            send(token, chat_id, "TEST: мониторинг Abitur; " + config["runbook_url"])
        return
    state = json.loads(path.read_text()) if path.exists() else {}
    delivery_failed = False
    for target in config["targets"]:
        name = target["name"]
        reasons = check(target)
        now = time.time()
        action = ""
        if settings := target.get("local_recovery"):
            memory = state.setdefault("recovery/" + name, {})
            action = recover(settings, memory, reasons, now)
            if "docker " in action:
                memory["last_action"] = action.split(",")[0]
            if not reasons:
                action = memory.pop("last_action", "проверки снова проходят")
        for chat_id in config["chat_ids"]:
            key = f"{name}:{chat_id}"
            before = state.get(key, {})
            after, message = transition(before, reasons, now)
            start = before.get("started", now)
            if reasons:
                after.update(started=start, cause=" / ".join(reasons))
                if before.get("active") and action.startswith("docker "):
                    message = "ALERT: " + after["cause"]
                    after["sent_at"] = now
            else:
                after.pop("started", None)

            if message:
                try:
                    stamp = datetime.fromtimestamp(start, UTC).strftime("%d.%m %H:%M UTC")
                    lines = [
                        f"{'🔴' if reasons else '🟢'} {name} · {message}",
                        f"С {stamp} · {int((now - start) // 60)} мин",
                    ]
                    if reasons:
                        lines.append(f"Неудачных проверок подряд: {after['failures']}")
                    elif before.get("cause"):
                        lines.append("Было: " + before["cause"])
                    if action:
                        lines.append("Автовосстановление: " + action)
                    lines.append(config["runbook_url"])
                    send(token, chat_id, "\n".join(lines))
                except Exception:
                    # Retry independently for each recipient after delivery failure.
                    delivery_failed = True
                    continue
            state[key] = after
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state))
    os.replace(temporary, path)
    if delivery_failed:
        raise RuntimeError("delivery failed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument(
        "--state", type=Path, default=Path("/var/lib/abitur-monitor/state.json")
    )
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    try:
        run(json.loads(args.config.read_text()), args.state, args.test)
    except Exception:
        raise SystemExit(
            "monitor failed; check config, access and Telegram delivery"
        ) from None


if __name__ == "__main__":
    main()
