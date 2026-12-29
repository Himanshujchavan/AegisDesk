"""Session-bound MCP tool wrappers, Qdrant RAG tool, and HITL ticket creation."""

from __future__ import annotations

import json
import re
from typing import Annotated, Any, Literal

from langchain_core.tools import BaseTool, tool
from langgraph.prebuilt import InjectedState
from langgraph.types import interrupt

from app.config import get_settings
from app.rag import retrieve_policy_chunks

_EMPLOYEE_ID_RE = re.compile(r"^E\d{3,}$")


def _session_employee_id(state: dict[str, Any]) -> str:
    employee_id = str(state.get("employee_id", "")).strip().upper()
    if not _EMPLOYEE_ID_RE.fullmatch(employee_id):
        raise ValueError("Missing or invalid trusted session employee_id in graph state.")
    return employee_id


def _normalize_tool_result(result: Any) -> str:
    if isinstance(result, str):
        return result
    if isinstance(result, (dict, list)):
        return json.dumps(result, ensure_ascii=False)
    return str(result)


async def load_mcp_tools_by_name(mcp_server_url: str | None = None) -> dict[str, BaseTool]:
    """Load remote Streamable HTTP MCP tools via langchain-mcp-adapters."""
    from langchain_mcp_adapters.client import MultiServerMCPClient

    settings = get_settings()
    url = (mcp_server_url or settings.mcp_server_url).strip()
    if not url:
        raise ValueError("Missing required env var: MCP_SERVER_URL")

    client = MultiServerMCPClient(
        {
            "aegisdesk_helpdesk": {
                "transport": "streamable_http",
                "url": url,
            }
        }
    )
    tools = await client.get_tools()
    return {t.name: t for t in tools}


def build_agent_tools(mcp_tools_by_name: dict[str, BaseTool]) -> list[BaseTool]:
    """Wrap MCP tools with InjectedState employee_id and HITL interrupt for ticket creation."""
    required = {
        "get_leave_balance",
        "get_employee_profile",
        "get_assigned_assets",
        "get_manager_contact",
        "list_employee_tickets",
        "create_ticket",
    }
    missing = sorted(required - set(mcp_tools_by_name))
    if missing:
        raise ValueError(f"MCP server is missing required tools: {', '.join(missing)}")

    mcp_leave = mcp_tools_by_name["get_leave_balance"]
    mcp_profile = mcp_tools_by_name["get_employee_profile"]
    mcp_assets = mcp_tools_by_name["get_assigned_assets"]
    mcp_manager = mcp_tools_by_name["get_manager_contact"]
    mcp_list_tickets = mcp_tools_by_name["list_employee_tickets"]
    mcp_create_ticket = mcp_tools_by_name["create_ticket"]

    @tool("retrieve_policy")
    def retrieve_policy_tool(query: str) -> str:
        """Search company HR and IT policy documents in Qdrant with threshold gating."""
        result = retrieve_policy_chunks(query)
        return json.dumps(
            {
                "found": result.found,
                "top_score": result.top_score,
                "sources": result.sources,
                "formatted_context": result.formatted_context,
            },
            ensure_ascii=False,
        )

    @tool("get_leave_balance")
    async def get_leave_balance_tool(
        year: int | None = None,
        state: Annotated[dict[str, Any], InjectedState] = None,  # type: ignore[assignment]
    ) -> str:
        """Get annual, casual, and sick leave balances for the signed-in employee."""
        employee_id = _session_employee_id(state or {})
        payload: dict[str, Any] = {"employee_id": employee_id}
        if year is not None:
            payload["year"] = year
        result = await mcp_leave.ainvoke(payload)
        return _normalize_tool_result(result)

    @tool("get_employee_profile")
    async def get_employee_profile_tool(
        state: Annotated[dict[str, Any], InjectedState] = None,  # type: ignore[assignment]
    ) -> str:
        """Get the basic work profile for the signed-in employee."""
        employee_id = _session_employee_id(state or {})
        result = await mcp_profile.ainvoke({"employee_id": employee_id})
        return _normalize_tool_result(result)

    @tool("get_assigned_assets")
    async def get_assigned_assets_tool(
        state: Annotated[dict[str, Any], InjectedState] = None,  # type: ignore[assignment]
    ) -> str:
        """List IT assets currently assigned to the signed-in employee."""
        employee_id = _session_employee_id(state or {})
        result = await mcp_assets.ainvoke({"employee_id": employee_id})
        return _normalize_tool_result(result)

    @tool("get_manager_contact")
    async def get_manager_contact_tool(
        state: Annotated[dict[str, Any], InjectedState] = None,  # type: ignore[assignment]
    ) -> str:
        """Look up the signed-in employee's reporting manager contact information."""
        employee_id = _session_employee_id(state or {})
        result = await mcp_manager.ainvoke({"employee_id": employee_id})
        return _normalize_tool_result(result)

    @tool("list_employee_tickets")
    async def list_employee_tickets_tool(
        state: Annotated[dict[str, Any], InjectedState] = None,  # type: ignore[assignment]
    ) -> str:
        """List support tickets opened by the signed-in employee."""
        employee_id = _session_employee_id(state or {})
        result = await mcp_list_tickets.ainvoke({"employee_id": employee_id})
        return _normalize_tool_result(result)

    @tool("create_ticket")
    async def create_ticket_tool(
        category: Literal["HR", "IT"],
        priority: Literal["low", "medium", "high"],
        subject: str,
        description: str,
        state: Annotated[dict[str, Any], InjectedState] = None,  # type: ignore[assignment]
    ) -> str:
        """Create an HR or IT support ticket after human confirmation via interrupt()."""
        employee_id = _session_employee_id(state or {})
        clean_subject = subject.strip()[:200]
        clean_description = description.strip()[:4000]
        if not clean_subject or not clean_description:
            raise ValueError("Ticket subject and description must not be empty.")

        preview = {
            "action": "create_ticket",
            "employee_id": employee_id,
            "category": category,
            "priority": priority,
            "subject": clean_subject,
            "description": clean_description,
            "prompt": (
                f"Please confirm creating this {priority}-priority {category} ticket "
                f"for {employee_id}: '{clean_subject}'."
            ),
        }
        approved = interrupt(preview)
        if not approved:
            return json.dumps(
                {
                    "created": False,
                    "cancelled": True,
                    "message": "Ticket creation was cancelled by the employee.",
                }
            )

        result = await mcp_create_ticket.ainvoke(
            {
                "employee_id": employee_id,
                "category": category,
                "priority": priority,
                "subject": clean_subject,
                "description": clean_description,
            }
        )
        return _normalize_tool_result(result)

    return [
        retrieve_policy_tool,
        get_leave_balance_tool,
        get_employee_profile_tool,
        get_assigned_assets_tool,
        get_manager_contact_tool,
        list_employee_tickets_tool,
        create_ticket_tool,
    ]
