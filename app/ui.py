"""Gradio Blocks UI for AegisDesk (text + voice parity, HITL ticket controls, inspector)."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from typing import Any, Literal

import gradio as gr

from app.config import get_settings
from app.graph import get_pending_interrupt, open_helpdesk_graph, resume_ticket, run_turn
from app.voice import synthesize_speech, transcribe_audio

logger = logging.getLogger(__name__)
_CALLER_IDS = [f"E{i}" for i in range(101, 111)]

_GRAPH_LOCK = asyncio.Lock()
_GRAPH_CM: Any = None
_GRAPH: Any = None


async def _get_graph() -> Any:
    global _GRAPH_CM, _GRAPH
    if _GRAPH is not None:
        return _GRAPH
    async with _GRAPH_LOCK:
        if _GRAPH is None:
            settings = get_settings()
            settings.require_llm_config()
            _GRAPH_CM = open_helpdesk_graph()
            _GRAPH = await _GRAPH_CM.__aenter__()
    return _GRAPH


async def _has_pending_interrupt(graph: Any, thread_id: str) -> bool:
    return await get_pending_interrupt(graph, thread_id) is not None


def _friendly_error(exc: Exception) -> str:
    if isinstance(exc, PermissionError):
        return "This conversation belongs to a different employee. Please start a New Session."
    return (
        "Sorry, something went wrong while processing that request "
        f"({type(exc).__name__}). Please try again in a moment."
    )


def _format_meta(result: dict[str, Any]) -> str:
    guards = ", ".join(result.get("guardrails_triggered") or []) or "none"
    tools = ", ".join(result.get("tools_used") or []) or "none"
    score = result.get("top_rag_score")
    score_str = f"{score:.4f}" if score is not None else "n/a"
    latency = result.get("latency_ms", 0.0)
    stages = result.get("stage_latencies_ms") or {}
    stage_str = ", ".join(f"{k}={v:.0f}ms" for k, v in stages.items()) or "n/a"
    return (
        f"- **Status:** `{result.get('status', 'completed')}`\n"
        f"- **Guardrails Triggered:** `{guards}`\n"
        f"- **Tools Used:** `{tools}`\n"
        f"- **Top RAG Score:** `{score_str}`\n"
        f"- **Total Latency:** `{latency:.1f} ms`\n"
        f"- **Stage Latencies:** `{stage_str}`"
    )


async def _handle_message(
    user_text: str,
    history: list[dict[str, str]],
    employee_id: str,
    thread_id: str,
    channel: Literal["text", "voice"],
    stt_ms: float | None = None,
) -> tuple[list[dict[str, str]], str, Any, str, Any, Any, str | None]:
    clean_text = (user_text or "").strip()
    if not clean_text:
        return (
            history,
            "",
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(visible=False),
            None,
        )

    try:
        graph = await _get_graph()
        result = await run_turn(
            graph,
            thread_id=thread_id,
            employee_id=employee_id,
            user_text=clean_text,
            channel=channel,
        )
    except Exception as exc:  # LLM outage, permission error, ...: never leave the UI hanging
        logger.exception("Turn failed")
        message = _friendly_error(exc)
        failed_history = [
            *history,
            {"role": "user", "content": clean_text},
            {"role": "assistant", "content": message},
        ]
        return (
            failed_history,
            "",
            {},
            "- **Status:** `error`",
            [],
            gr.update(visible=False),
            None,
        )

    stages = dict(result.get("stage_latencies_ms") or {})
    if stt_ms is not None:
        stages["stt_ms"] = round(stt_ms, 1)

    audio_out = None
    if channel == "voice":
        t_tts = time.perf_counter()
        audio_out = await synthesize_speech(result["spoken_text"])
        stages["tts_ms"] = round((time.perf_counter() - t_tts) * 1000.0, 1)

    result["stage_latencies_ms"] = stages
    updated_history = [
        *history,
        {"role": "user", "content": clean_text},
        {"role": "assistant", "content": result["answer"]},
    ]
    show_confirm = result["status"] == "interrupted"
    return (
        updated_history,
        "",
        result.get("guard_verdict") or {},
        _format_meta(result),
        result.get("sources") or [],
        gr.update(visible=show_confirm),
        audio_out,
    )


async def on_text_submit(
    user_text: str,
    history: list[dict[str, str]],
    employee_id: str,
    thread_id: str,
) -> tuple[list[dict[str, str]], str, Any, str, Any, Any, str | None]:
    return await _handle_message(user_text, history, employee_id, thread_id, "text")


async def on_voice_submit(
    audio_path: str | None,
    history: list[dict[str, str]],
    employee_id: str,
    thread_id: str,
) -> tuple[list[dict[str, str]], str, Any, str, Any, Any, str | None]:
    t_stt = time.perf_counter()
    transcript = await asyncio.to_thread(transcribe_audio, audio_path)
    stt_ms = (time.perf_counter() - t_stt) * 1000.0
    if not transcript:
        updated_history = [
            *history,
            {
                "role": "assistant",
                "content": "I could not hear anything in that audio clip. Please try speaking again.",
            },
        ]
        return (
            updated_history,
            "",
            {},
            "- **Status:** `empty_audio`",
            [],
            gr.update(visible=False),
            None,
        )
    return await _handle_message(transcript, history, employee_id, thread_id, "voice", stt_ms=stt_ms)


async def on_ticket_decision(
    approved: bool,
    history: list[dict[str, str]],
    thread_id: str,
) -> tuple[list[dict[str, str]], Any, str, Any, Any]:
    try:
        graph = await _get_graph()
        if not await _has_pending_interrupt(graph, thread_id):
            return history, gr.update(), gr.update(), gr.update(), gr.update(visible=False)
        result = await resume_ticket(graph, thread_id=thread_id, approved=approved)
    except Exception as exc:
        logger.exception("Ticket decision failed")
        return (
            [*history, {"role": "assistant", "content": _friendly_error(exc)}],
            gr.update(),
            "- **Status:** `error`",
            gr.update(),
            gr.update(visible=False),
        )

    label = "Confirm Ticket" if approved else "Cancel Ticket"
    updated_history = [
        *history,
        {"role": "user", "content": f"[{label}]"},
        {"role": "assistant", "content": result["answer"]},
    ]
    return (
        updated_history,
        result.get("guard_verdict") or {},
        _format_meta(result),
        result.get("sources") or [],
        gr.update(visible=False),
    )


def on_reset_session() -> tuple[list[dict[str, str]], str, dict, str, list, Any, None]:
    return [], f"ui-{uuid.uuid4().hex[:10]}", {}, "- **Status:** `ready`", [], gr.update(visible=False), None


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="AegisDesk — HR/IT Helpdesk AI Agent") as demo:
        gr.Markdown(
            "# AegisDesk — Guarded HR/IT Helpdesk Agent\n"
            "Unified text & voice LangGraph pipeline with Qdrant RAG, least-privilege MCP tools, "
            "Presidio PII redaction, and human-in-the-loop ticket confirmation."
        )
        thread_state = gr.State(lambda: f"ui-{uuid.uuid4().hex[:10]}")

        with gr.Row():
            caller_dropdown = gr.Dropdown(
                choices=_CALLER_IDS,
                value="E102",
                label="Signed-in Employee ID",
                scale=2,
            )
            reset_btn = gr.Button("New Session", scale=1)

        with gr.Row():
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(label="Helpdesk Conversation", height=440)

                with gr.Row(visible=False) as ticket_confirm_row:
                    confirm_btn = gr.Button("Confirm Ticket", variant="primary")
                    cancel_btn = gr.Button("Cancel Ticket", variant="stop")

                with gr.Row():
                    text_input = gr.Textbox(
                        placeholder="Ask about HR/IT policies, leave balances, assets, manager contact, or raise a ticket...",
                        show_label=False,
                        scale=5,
                    )
                    send_btn = gr.Button("Send", variant="primary", scale=1)

                with gr.Row():
                    voice_input = gr.Audio(
                        sources=["microphone"],
                        type="filepath",
                        label="Voice Question (STT -> Guarded Graph -> PII Redaction -> TTS)",
                    )
                    voice_btn = gr.Button("Send Voice", variant="secondary")
                    voice_output = gr.Audio(label="Spoken Response", autoplay=True)

            with gr.Column(scale=2):
                gr.Markdown("### Guardrail & Retrieval Inspector")
                meta_md = gr.Markdown("- **Status:** `ready`")
                guard_verdict_box = gr.JSON(label="guard_verdict")
                sources_box = gr.JSON(label="Retrieved Policy Sources")

        text_outputs = [
            chatbot,
            text_input,
            guard_verdict_box,
            meta_md,
            sources_box,
            ticket_confirm_row,
            voice_output,
        ]
        send_btn.click(
            on_text_submit,
            inputs=[text_input, chatbot, caller_dropdown, thread_state],
            outputs=text_outputs,
        )
        text_input.submit(
            on_text_submit,
            inputs=[text_input, chatbot, caller_dropdown, thread_state],
            outputs=text_outputs,
        )
        voice_btn.click(
            on_voice_submit,
            inputs=[voice_input, chatbot, caller_dropdown, thread_state],
            outputs=text_outputs,
        )

        confirm_btn.click(
            lambda hist, tid: on_ticket_decision(True, hist, tid),
            inputs=[chatbot, thread_state],
            outputs=[chatbot, guard_verdict_box, meta_md, sources_box, ticket_confirm_row],
        )
        cancel_btn.click(
            lambda hist, tid: on_ticket_decision(False, hist, tid),
            inputs=[chatbot, thread_state],
            outputs=[chatbot, guard_verdict_box, meta_md, sources_box, ticket_confirm_row],
        )

        reset_outputs = [
            chatbot,
            thread_state,
            guard_verdict_box,
            meta_md,
            sources_box,
            ticket_confirm_row,
            voice_output,
        ]
        reset_btn.click(on_reset_session, outputs=reset_outputs)
        caller_dropdown.change(on_reset_session, outputs=reset_outputs)

    return demo


if __name__ == "__main__":
    build_demo().launch(server_name="0.0.0.0", server_port=7860)
