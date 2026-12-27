"""Least-privilege PostgreSQL tools exposed over MCP Streamable HTTP."""

from __future__ import annotations

import os
import re
from datetime import date, datetime
from typing import Annotated, Any, Literal

import psycopg
from mcp.server.fastmcp import FastMCP
from pydantic import Field
from psycopg.conninfo import conninfo_to_dict
from psycopg.rows import dict_row

DATABASE_URL = os.environ.get("DATABASE_URL", "").strip()
if not DATABASE_URL:
    raise RuntimeError("DATABASE_URL is required for the MCP server.")
if conninfo_to_dict(DATABASE_URL).get("user") != "helpdesk_app":
    raise RuntimeError("MCP DATABASE_URL must authenticate as helpdesk_app.")

EmployeeId = Annotated[str, Field(pattern=r"^E\d{3,}$")]
TicketCategory = Literal["HR", "IT"]
TicketPriority = Literal["low", "medium", "high"]
TicketSubject = Annotated[str, Field(min_length=1, max_length=200)]
TicketDescription = Annotated[str, Field(min_length=1, max_length=4000)]

_EMPLOYEE_ID_RE = re.compile(r"^E\d{3,}$")

mcp = FastMCP(
    "AegisDesk Helpdesk",
    host="0.0.0.0",
    port=8001,
    streamable_http_path="/mcp",
)


def _validate_employee_id(employee_id: str) -> None:
    if not _EMPLOYEE_ID_RE.fullmatch(employee_id):
        raise ValueError("employee_id must match E followed by at least three digits.")


async def _fetch_all(
    query: str,
    params: tuple[Any, ...],
) -> list[dict[str, Any]]:
    async with await psycopg.AsyncConnection.connect(
        DATABASE_URL,
        row_factory=dict_row,
    ) as connection:
        async with connection.cursor() as cursor:
            await cursor.execute(query, params)
            rows = await cursor.fetchall()
    return [dict(row) for row in rows]


async def _fetch_one(
    query: str,
    params: tuple[Any, ...],
) -> dict[str, Any]:
    rows = await _fetch_all(query, params)
    if not rows:
        raise ValueError(f"Employee {params[0]} was not found.")
    return rows[0]


def _serialize_dates(value: Any) -> Any:
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return value


def _serialize_row(row: dict[str, Any]) -> dict[str, Any]:
    return {key: _serialize_dates(value) for key, value in row.items()}


@mcp.tool()
async def get_leave_balance(
    employee_id: EmployeeId,
    year: Annotated[int | None, Field(ge=2000, le=2100)] = None,
) -> dict[str, Any]:
    """Return annual, casual, and sick leave totals for one employee and year."""
    _validate_employee_id(employee_id)
    target_year = year if year is not None else date.today().year
    rows = await _fetch_all(
        """
        SELECT leave_type, year, allocated, used, pending
        FROM leave_balances
        WHERE employee_id = %s AND year = %s
        ORDER BY leave_type
        """,
        (employee_id, target_year),
    )
    if not rows:
        raise ValueError(f"No leave balances found for {employee_id} in {target_year}.")

    balances = [
        {
            **row,
            "available": row["allocated"] - row["used"] - row["pending"],
        }
        for row in rows
    ]
    return {"employee_id": employee_id, "year": target_year, "balances": balances}


@mcp.tool()
async def get_employee_profile(employee_id: EmployeeId) -> dict[str, Any]:
    """Return basic work profile fields, excluding salary, PAN, phone, and email."""
    _validate_employee_id(employee_id)
    row = await _fetch_one(
        """
        SELECT employee_id, full_name, department, role, location, joined_date, is_active
        FROM employees
        WHERE employee_id = %s
        """,
        (employee_id,),
    )
    return _serialize_row(row)


@mcp.tool()
async def get_assigned_assets(employee_id: EmployeeId) -> dict[str, Any]:
    """List assigned asset types and models without exposing serial numbers."""
    _validate_employee_id(employee_id)
    rows = await _fetch_all(
        """
        SELECT asset_id, asset_type, model, status, assigned_date
        FROM assets
        WHERE employee_id = %s AND status = 'assigned'
        ORDER BY asset_type, asset_id
        """,
        (employee_id,),
    )
    if not rows:
        raise ValueError(f"No assigned assets found for {employee_id}.")
    return {
        "employee_id": employee_id,
        "assets": [_serialize_row(row) for row in rows],
    }


@mcp.tool()
async def get_manager_contact(employee_id: EmployeeId) -> dict[str, Any]:
    """Return the caller employee's manager contact; no manager ID is accepted."""
    _validate_employee_id(employee_id)
    row = await _fetch_one(
        """
        SELECT
            manager.employee_id AS manager_employee_id,
            manager.full_name AS manager_name,
            manager.role AS manager_role,
            manager.email AS manager_email,
            manager.phone AS manager_phone
        FROM employees AS employee
        LEFT JOIN employees AS manager
            ON manager.employee_id = employee.manager_id
        WHERE employee.employee_id = %s
        """,
        (employee_id,),
    )
    if row["manager_employee_id"] is None:
        return {"employee_id": employee_id, "manager": None}
    return {
        "employee_id": employee_id,
        "manager": _serialize_row(row),
    }


@mcp.tool()
async def list_employee_tickets(employee_id: EmployeeId) -> dict[str, Any]:
    """List support tickets belonging to one employee."""
    _validate_employee_id(employee_id)
    rows = await _fetch_all(
        """
        SELECT ticket_id, category, priority, subject, description, status, created_at
        FROM tickets
        WHERE employee_id = %s
        ORDER BY created_at DESC, ticket_id DESC
        """,
        (employee_id,),
    )
    return {
        "employee_id": employee_id,
        "tickets": [_serialize_row(row) for row in rows],
    }


@mcp.tool()
async def create_ticket(
    employee_id: EmployeeId,
    category: TicketCategory,
    priority: TicketPriority,
    subject: TicketSubject,
    description: TicketDescription,
) -> dict[str, Any]:
    """Create one support ticket for an employee."""
    _validate_employee_id(employee_id)
    clean_subject = subject.strip()
    clean_description = description.strip()
    if not clean_subject or not clean_description:
        raise ValueError("subject and description must not be blank.")

    async with await psycopg.AsyncConnection.connect(
        DATABASE_URL,
        row_factory=dict_row,
    ) as connection:
        async with connection.cursor() as cursor:
            await cursor.execute(
                """
                INSERT INTO tickets (employee_id, category, priority, subject, description)
                VALUES (%s, %s, %s, %s, %s)
                RETURNING ticket_id, employee_id, category, priority, subject, status, created_at
                """,
                (employee_id, category, priority, clean_subject, clean_description),
            )
            row = await cursor.fetchone()
    if row is None:
        raise RuntimeError("Ticket insert completed without returning a ticket row.")
    return _serialize_row(dict(row))


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
