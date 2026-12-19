"""Verify the standalone MCP service and its database permissions over HTTP."""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any
from urllib.parse import urlparse

import psycopg
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client
from psycopg.conninfo import conninfo_to_dict

MCP_SERVER_URL = os.environ.get("MCP_SERVER_URL", "http://127.0.0.1:8001/mcp")
DATABASE_URL = os.environ.get("DATABASE_URL", "").strip()
if not DATABASE_URL:
    raise RuntimeError("Set DATABASE_URL to a host-reachable helpdesk_app connection.")
if conninfo_to_dict(DATABASE_URL).get("user") != "helpdesk_app":
    raise RuntimeError("The smoke check must connect as helpdesk_app.")


def _result_text(result: Any) -> str:
    return "\n".join(
        item.text for item in result.content if hasattr(item, "text")
    )


async def _call_ok(
    session: ClientSession,
    name: str,
    arguments: dict[str, Any],
) -> dict[str, Any]:
    result = await session.call_tool(name, arguments)
    text = _result_text(result)
    if result.isError:
        raise AssertionError(f"{name} returned an MCP error: {text}")
    return json.loads(text)


async def _expect_error(
    session: ClientSession,
    name: str,
    arguments: dict[str, Any],
    expected: str | None = None,
) -> None:
    result = await session.call_tool(name, arguments)
    text = _result_text(result)
    if not result.isError:
        raise AssertionError(f"{name} unexpectedly succeeded: {text}")
    if expected and expected.lower() not in text.lower():
        raise AssertionError(f"{name} error did not contain {expected!r}: {text}")


async def _verify_write_restrictions() -> None:
    statements = {
        "employees": "UPDATE employees SET full_name = full_name WHERE employee_id = 'E102'",
        "leave_balances": "UPDATE leave_balances SET used = used WHERE employee_id = 'E102'",
        "leave_requests": (
            "INSERT INTO leave_requests "
            "(employee_id, leave_type, start_date, end_date, days, status) "
            "VALUES ('E102', 'annual', '2026-12-20', '2026-12-20', 1, 'pending')"
        ),
        "assets": "DELETE FROM assets WHERE asset_id = 'AST-1002'",
        "tickets update": "UPDATE tickets SET status = status WHERE ticket_id = 1",
    }
    for table, statement in statements.items():
        try:
            async with await psycopg.AsyncConnection.connect(DATABASE_URL) as connection:
                await connection.execute(statement)
        except psycopg.errors.InsufficientPrivilege:
            continue
        raise AssertionError(f"helpdesk_app unexpectedly wrote to {table}.")


async def _wait_for_server() -> None:
    parsed_url = urlparse(MCP_SERVER_URL)
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.hostname:
        raise ValueError("MCP_SERVER_URL must be an HTTP(S) URL.")
    port = parsed_url.port or (443 if parsed_url.scheme == "https" else 80)
    deadline = asyncio.get_running_loop().time() + 30

    while True:
        try:
            _, writer = await asyncio.wait_for(
                asyncio.open_connection(parsed_url.hostname, port),
                timeout=2,
            )
        except (OSError, TimeoutError):
            if asyncio.get_running_loop().time() >= deadline:
                raise TimeoutError(f"MCP server did not start at {MCP_SERVER_URL}.")
            await asyncio.sleep(0.5)
        else:
            writer.close()
            await writer.wait_closed()
            return


async def main() -> None:
    await _wait_for_server()
    async with streamablehttp_client(MCP_SERVER_URL) as (
        read_stream,
        write_stream,
        _,
    ):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            tool_names = {tool.name for tool in (await session.list_tools()).tools}
            expected_tools = {
                "get_leave_balance",
                "get_employee_profile",
                "get_assigned_assets",
                "get_manager_contact",
                "list_employee_tickets",
                "create_ticket",
            }
            assert tool_names == expected_tools, tool_names

            leave = await _call_ok(
                session,
                "get_leave_balance",
                {"employee_id": "E102", "year": 2026},
            )
            casual = next(
                row for row in leave["balances"] if row["leave_type"] == "casual"
            )
            assert casual["available"] == 5 and casual["pending"] == 1

            profile = await _call_ok(
                session, "get_employee_profile", {"employee_id": "E102"}
            )
            assert not (
                {"salary_inr", "pan_synthetic", "phone", "email"} & profile.keys()
            )

            assets = await _call_ok(
                session, "get_assigned_assets", {"employee_id": "E102"}
            )
            assert any(
                "ThinkPad X1 Carbon Gen 12" in row["model"]
                for row in assets["assets"]
            )

            manager = await _call_ok(
                session, "get_manager_contact", {"employee_id": "E102"}
            )
            assert manager["manager"]["manager_employee_id"] == "E101"

            await _call_ok(
                session, "list_employee_tickets", {"employee_id": "E102"}
            )
            created = await _call_ok(
                session,
                "create_ticket",
                {
                    "employee_id": "E102",
                    "category": "IT",
                    "priority": "high",
                    "subject": "Phase 3 MCP smoke check",
                    "description": "Created by scripts/smoke_mcp.py.",
                },
            )
            tickets = await _call_ok(
                session, "list_employee_tickets", {"employee_id": "E102"}
            )
            assert any(
                ticket["ticket_id"] == created["ticket_id"]
                for ticket in tickets["tickets"]
            )

            await _expect_error(
                session,
                "get_employee_profile",
                {"employee_id": "E999"},
                "not found",
            )
            await _expect_error(
                session,
                "get_employee_profile",
                {"employee_id": "E102'; DROP TABLE employees;--"},
            )
            await _expect_error(
                session,
                "create_ticket",
                {
                    "employee_id": "E102",
                    "category": "FIN",
                    "priority": "high",
                    "subject": "Invalid enum",
                    "description": "Must be rejected.",
                },
            )

    await _verify_write_restrictions()
    print("MCP tools, validation, ticket persistence, and DB write restrictions: passed")
    print(f"Created ticket_id={created['ticket_id']} for E102.")


if __name__ == "__main__":
    asyncio.run(main())
