# AegisDesk# AegisDesk

**AegisDesk** is a guarded HR/IT helpdesk AI agent built for the **GoAified AI Agent Engineer Intern** take-home assignment.

It provides employees with a unified text and voice interface to ask HR/IT policy questions, check their personal employee records safely, and raise support tickets—all protected by layered guardrails.

## What I Am Building

* **Policy Q&A (RAG):** Answers HR and IT policy questions using synthetic policy documents stored in a vector database, with exact source citations and honest fallbacks when information isn't available.

* **Employee Lookups (MCP):** Connects to PostgreSQL through a custom MCP server using fixed, parameterized tools (never raw SQL) to answer employee-specific questions like leave balances and assigned assets.

* **Layered Guardrails:** Blocks prompt-injection attempts, refuses out-of-scope and cross-employee access requests, and redacts PII in outputs before they are displayed or spoken.

* **Voice Interface:** Supports spoken questions via speech-to-text and spoken responses via text-to-speech, running through the exact same guarded agent graph as text input.

* **Ticket Creation (Bonus):** Includes a human-in-the-loop `create_ticket` workflow that asks for confirmation before creating a support ticket in PostgreSQL.

* **Evaluation & Packaging:** Automated 12-question test suite and a reproducible Docker Compose setup.

## Tech Stack

| Layer | Technology | 
| ----- | ----- | 
| **Agent Framework** | LangGraph (`StateGraph` + `PostgresSaver`) | 
| **LLM** | Gemini (free tier via `langchain-google-genai`, with optional Groq/Ollama fallback) | 
| **Embeddings** | `fastembed` (`BAAI/bge-small-en-v1.5`) | 
| **Vector Database** | Qdrant | 
| **Relational Database** | PostgreSQL | 
| **Tool Integration** | Custom Python MCP Server (Streamable HTTP) + `langchain-mcp-adapters` | 
| **Guardrails & PII** | Regex/heuristics, structured LLM classifier, Microsoft Presidio, Pydantic | 
| **Voice (STT / TTS)** | `faster-whisper` (local STT) + `edge-tts` (TTS) | 
| **UI** | Gradio | 
| **Containerization** | Docker & Docker Compose | 

## Current Status

This is a starter README. Detailed setup instructions, architecture diagrams, evaluation results, and demo notes will be added as each build phase is completed.

*Automated evaluation results will be populated here after running the test suite.*