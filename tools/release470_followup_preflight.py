"""Provider-free read-only preflight, only through the fixed isolated runner.

Does not read credentials or change models, schemas, content, indexes or budgets.
"""

import asyncio
import json
import logging
import os
from pathlib import Path


async def preflight() -> dict:
    from sqlalchemy import func, select

    from bootstrap.runtime_settings import runtime_settings
    from config.instance import get_setting
    from db.postgres.db import AsyncSessionLocal, engine
    from db.postgres.models import ContentProposal
    from tools.release470_seed_probe import probe
    from tools.release470_store import BudgetStore

    if (engine.url.host, engine.url.database) != ("postgres", "eval470"):
        raise RuntimeError("Unexpected isolated database")
    store = BudgetStore(Path("/reports/release470-budget.sqlite3"))
    state = store.snapshot()
    if state["halted"] or state["pending_or_uncertain"]:
        raise RuntimeError("Unresolved provider accounting")
    async with runtime_settings():
        profile_ok = (
            get_setting("DEEPSEEK_MODEL") == "deepseek-flash"
            and all(
                get_setting(name) == "cloudru"
                for name in ("FAQ_EMBEDDING_PROVIDER", "LIGHTRAG_EMBEDDING_PROVIDER")
            )
            and str(get_setting("MAX_ENABLED")).lower() not in {"true", "1"}
            and bool(get_setting("TELEGRAM_SOCKS5_PROXY"))
        )
        async with AsyncSessionLocal() as db:
            queued = await db.scalar(
                select(func.count())
                .select_from(ContentProposal)
                .where(ContentProposal.status.in_(("queued", "processing")))
            )
        seed = probe()
    result = {
        "profile_matches": profile_ok,
        "pending_imports": queued,
        "seed": seed,
        "budget": state,
        "policy_caps": store.policy["caps"],
        "policy_question": store.policy["question"],
        "provider_calls": 0,
        "storage_writes": 0,
        "memory_max_bytes": int(Path("/sys/fs/cgroup/memory.max").read_text()),
        "memory_current_bytes": int(Path("/sys/fs/cgroup/memory.current").read_text()),
    }
    if not profile_ok or queued != 0:
        raise RuntimeError("Runtime profile or pending import queue is not ready")
    return result


if __name__ == "__main__":
    os.environ["PYTHON_DOTENV_DISABLED"] = "1"
    logging.disable(logging.CRITICAL)
    try:
        print(json.dumps(asyncio.run(preflight()), indent=2))
    except BaseException as error:
        print(json.dumps({"failed": type(error).__name__, "ready": False}))
        raise SystemExit(1) from None
