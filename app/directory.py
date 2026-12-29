"""Employee name directory used only by the cross-employee guard.

The agent never sees this data. Names are read once at start-up through the
least-privilege ``helpdesk_app`` role (``DATABASE_URL``) with one fixed query, so the
guard can recognise "Rohan's leave" style requests that contain no employee ID.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from app.config import get_settings

_NAMES_QUERY = "SELECT employee_id, full_name FROM employees WHERE is_active ORDER BY employee_id"


def rows_to_name_map(rows: Iterable[Mapping[str, Any]]) -> dict[str, str]:
    """Convert DB rows to ``{employee_id: full_name}``, skipping blank names."""
    names: dict[str, str] = {}
    for row in rows:
        employee_id = str(row["employee_id"]).strip().upper()
        full_name = str(row["full_name"] or "").strip()
        if employee_id and full_name:
            names[employee_id] = full_name
    return names


async def load_employee_names(database_url: str | None = None) -> dict[str, str]:
    """Load the name map once (call at graph start-up and keep the result)."""
    import psycopg
    from psycopg.rows import dict_row

    url = (database_url or get_settings().database_url).strip()
    if not url:
        raise ValueError("DATABASE_URL is required to load the employee name directory.")
    async with await psycopg.AsyncConnection.connect(url, row_factory=dict_row) as connection:
        async with connection.cursor() as cursor:
            await cursor.execute(_NAMES_QUERY)
            rows = await cursor.fetchall()
    return rows_to_name_map(rows)
