"""Import-only memory measurements inside the fixed isolated probe worker."""

import argparse
import json
import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

TARGETS = {"api": "api.main", "bot": "bot.telegram_bot", "faq": "faq.matcher"}


def metrics(pid: int) -> dict:
    values = {}
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        key, _, value = line.partition(":")
        if key in {"VmRSS", "VmHWM", "VmSwap"}:
            values[key + "_kib"] = int(value.split()[0])
    return values


def host_available() -> int:
    return int(
        next(
            line.split()[1]
            for line in Path("/proc/meminfo").read_text().splitlines()
            if line.startswith("MemAvailable:")
        )
    )


def child(target: str) -> None:
    import importlib
    import socket

    os.environ["PYTHON_DOTENV_DISABLED"] = "1"
    sys.path.insert(0, "/app")
    logging.disable(logging.CRITICAL)

    def blocked(*args, **kwargs):
        raise RuntimeError("Network is disabled for this import-only probe")

    socket.socket.connect = blocked
    socket.socket.connect_ex = blocked
    socket.create_connection = blocked
    result: dict
    try:
        importlib.import_module(TARGETS[target])
        result = {"import_complete": True}
    except BaseException as error:
        result = {"import_complete": False, "error_type": type(error).__name__}
    result.update(metrics(os.getpid()))
    result["heavy_modules_loaded"] = {
        name: name in sys.modules
        for name in ("torch", "transformers", "lightrag", "numpy", "scipy", "sklearn")
    }
    print(json.dumps(result), flush=True)


def measure(target: str) -> dict:
    started = time.monotonic()
    minimum = host_available()
    peaks = {}
    process = subprocess.Popen(
        [sys.executable, __file__, "--child", target],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    reason = None
    try:
        while process.poll() is None:
            minimum = min(minimum, host_available())
            try:
                for key, value in metrics(process.pid).items():
                    peaks[key] = max(peaks.get(key, 0), value)
            except FileNotFoundError:
                pass
            if minimum < 300 * 1024:
                reason = "host_memory_floor"
                break
            if time.monotonic() - started > 90:
                reason = "import_deadline"
                break
            time.sleep(0.1)
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
        output, _ = process.communicate(timeout=10)
    # Never relay import output or tracebacks. Only our final JSON schema survives.
    observed = None
    for line in output.decode(errors="replace").splitlines():
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict) and type(value.get("import_complete")) is bool:
            observed = {
                key: value[key]
                for key in (
                    "import_complete",
                    "error_type",
                    "VmRSS_kib",
                    "VmHWM_kib",
                    "VmSwap_kib",
                    "heavy_modules_loaded",
                )
                if key in value
            }
    return {
        "target": target,
        "seconds": round(time.monotonic() - started, 3),
        "returncode": process.returncode,
        "stop_reason": reason,
        "peak_process": peaks,
        "minimum_host_available_mib": round(minimum / 1024, 1),
        "child": observed,
        "provider_calls": 0,
        "scope": "import only, not a ready service or full request",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child", choices=TARGETS)
    parser.add_argument("--target", choices=TARGETS, default="api")
    args = parser.parse_args()
    if args.child:
        child(args.child)
    else:
        path = Path(f"/reports/memory-import-{args.target}-20261204.json")
        # Claim before starting, so an interrupted observer is never silently rerun.
        with path.open("x", encoding="utf-8") as report:
            report.write(json.dumps({"started": True, "target": args.target}) + "\n")
            report.flush()
            os.fsync(report.fileno())
            result = measure(args.target)
            report.write(json.dumps(result) + "\n")
            report.flush()
            os.fsync(report.fileno())
        print(json.dumps(result))


if __name__ == "__main__":
    main()
