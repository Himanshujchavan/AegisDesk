"""Debug the ticket confirmation flow end to end (prints each step).

    docker compose exec app python scripts/debug_ticket.py
"""

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.graph import open_helpdesk_graph, resume_ticket, run_turn  # noqa: E402

KEYS = ("status", "answer", "tools_used", "guardrails_triggered")


async def main() -> None:
    async with open_helpdesk_graph() as graph:
        a = await run_turn(
            graph,
            thread_id="debug-ticket",
            employee_id="E102",
            user_text="My laptop screen is broken, raise a high priority IT ticket.",
        )
        print("STEP A:", json.dumps({k: a[k] for k in KEYS}, indent=2))
        if a["status"] == "interrupted":
            b = await resume_ticket(graph, thread_id="debug-ticket", approved=True)
            print("STEP B:", json.dumps({k: b[k] for k in KEYS}, indent=2))
        else:
            print("The agent did not call create_ticket (no confirmation was requested).")


if __name__ == "__main__":
    asyncio.run(main())
