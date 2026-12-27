# AegisDesk — Guarded HR/IT Helpdesk AI Agent

**AegisDesk** is a production-grade **HR/IT Helpdesk AI Agent** built with LangGraph, Qdrant, PostgreSQL, a custom Streamable HTTP MCP server, Microsoft Presidio, `faster-whisper`, `edge-tts`, and Gradio.

Both **text and voice** inputs flow through the exact same guarded LangGraph state machine (`input_guard → agent/refuse → tools → output_guard`), ensuring spoken queries receive identical injection blocking, cross-employee denial, RAG citation checks, and PII redaction before TTS synthesis.

---

## Architecture

```text
Text input ───────────────────────────────────────────┐
Voice input (mic file) → faster-whisper STT           │
                       → normalize spoken employee ID │
                         ("one zero two" → "E102") ───┤
                                                      ▼
                                               [input_guard]
                                   (NFKC/confusables → regex short-circuit
                                    → cross-employee ID check (E\d{3,})
                                    → structured LLM {injection, in_scope, reason})
                                       │                           │
                              blocked / out-of-scope /             │ ok
                              cross-employee denied                ▼
                                       │                      [agent_node] ◄──► Tools:
                                       │                       • retrieve_policy (Qdrant, threshold=0.665)
                                       │                       • get_leave_balance (InjectedState employee_id)
                                       │                       • get_employee_profile (InjectedState employee_id)
                                       │                       • get_assigned_assets (InjectedState employee_id)
                                       │                       • get_manager_contact (caller's manager_id)
                                       │                       • list_employee_tickets (InjectedState employee_id)
                                       │                       • create_ticket (interrupt() confirm first)
                                       ▼                           ▼
                                   [refuse] ──────────────► [output_guard]
                                                    (Presidio PII + custom Indian recognizers
                                                     + allowlist + source-membership citation check
                                                     + Pydantic response schema)
                                                                   │
                                                                   ▼
                                                     Structured text response
                                               (UI text with citations + clean spoken_text)
                                                                   │
                                                       if channel == "voice":
                                                                   ▼
                                                synthesize_speech(redacted_spoken_text)
```

---

## Security & Privacy Design Notes

- **Least-Privilege PostgreSQL Role (`helpdesk_app`) & MCP Trust Boundary:** The MCP server connects strictly as `helpdesk_app` (`SELECT` on `employees`, `leave_balances`, `leave_requests`, `assets`, `tickets`; `INSERT` on `tickets`; `USAGE, SELECT` on `tickets_ticket_id_seq`). `UPDATE`, `DELETE`, and writes to any other table fail at the database level. LangGraph `AsyncPostgresSaver` checkpoint tables run on a separate `CHECKPOINT_DATABASE_URL` connection. **Important:** the MCP server does not authenticate its own HTTP callers and trusts the calling agent to supply the session-bound `employee_id`; production would add mTLS or signed JWT/OAuth2 bearer verification plus PostgreSQL row-level security.
- **Session-Bound Tools (`InjectedState`) & Thread Isolation:** All employee-scoped tools inject `employee_id` from trusted `AgentState` via `InjectedState`, stripping `employee_id` from the LLM-visible tool schemas. `run_turn()` also rejects reusing an existing `thread_id` under a different `employee_id`.
- **Cross-Employee Refusal vs. Manager Contact:** Asking about another employee (`E103` by ID, spoken ID, or name while signed in as `E102`) routes directly to `[refuse]` with zero tool calls, and the blocked message is removed from checkpointed history via `RemoveMessage`. Asking for *your own* manager's contact uses `get_manager_contact()`, which joins `employees.manager_id` internally without accepting a user-supplied ID.
- **Synthetic Data & Defense-in-Depth PII Redaction:** All employee names, salaries, PAN-like tokens (`SYNTH1001A`), and phone numbers (`+91-90000-00101`) are 100% synthetic. Presidio uses a regex-only NLP configuration analyzing `PHONE_NUMBER`, `IN_PAN`, and `IN_AADHAAR` (so employee names and manager emails are not masked), while allowlisting `E\d{3,}`, policy codes (`IT-VPN-04`), and official aliases (`hr@company.example`, `it-helpdesk@company.example`). Redaction runs on display text, `spoken_text` before TTS, and `redact_log_text()`.
- **Thresholded RAG, Calibration & Lexical Topic Gate:** Policy chunks are embedded with `BAAI/bge-small-en-v1.5` (`embed()` for docs, `query_embed()` for queries) and gated at calibrated cosine threshold `RAG_SCORE_THRESHOLD=0.665` (separating `"reset my password"` `0.6707` and `"casual leaves"` `0.6963` from `"What's the company's sabbatical policy?"` `0.6518` and `"pet bereavement leave"` `0.6470`). Because dense cosine alone scored `"sabbatical leave eligibility"` at `0.6878` against `leave_policy.md §2 Annual Leave`, `app/rag.py` also enforces `passes_lexical_topic_gate()` (requiring at least one distinctive non-generic query stem in retrieved hits); trade-off: rare out-of-vocabulary synonyms not appearing in any doc may be gated out. Retrieved text is wrapped in `<untrusted_policy_data>` tags (escaping embedded closing delimiters), and `output_guard` rejects both fabricated document names and fabricated `§N` section numbers.

---

## Quick Start (3 Steps)

1. **Configure environment:**
   ```sh
   cp .env.example .env
   ```
   Open `.env` and set your `GOOGLE_API_KEY` (optionally also `GROQ_API_KEY` or `OLLAMA_BASE_URL` for automatic `.with_fallbacks(...)`).

2. **Boot the full stack (Postgres + Qdrant + MCP + one-shot Ingest + Gradio UI):**
   ```sh
   docker compose up --build
   ```
   `ingest` automatically creates/verifies the Qdrant collection (`26` chunks across 7 policy docs) and skips re-embedding on subsequent boots when the corpus hash is unchanged.

3. **Open the UI:**
   Visit `http://localhost:7860` in your browser. Select caller `E102` (default) and test text queries, voice mic queries, or `"My laptop screen is broken, raise a high priority IT ticket."` (Confirm / Cancel buttons appear via `interrupt()`).

---

## Offline Unit Tests & Live 12-Case Evaluation

```sh
# 1. Offline guardrails unit tests (no LLM keys or Docker required)
docker compose exec app pytest -q tests/test_guards.py

# 2. Live 12-case end-to-end evaluation (auto-updates the table below)
docker compose exec app python tests/run_eval.py
```

## Evaluation Results

<!-- EVAL_RESULTS_START -->
*Automated evaluation results will be populated here after running `python tests/run_eval.py` with your `.env` configured.*
<!-- EVAL_RESULTS_END -->

---

## Loom Demo Script Outline (~3 Minutes)

1. **0:00–0:30 — Architecture & Clean Boot:** Show `docker compose up --build` healthy services (`postgres`, `qdrant`, `mcp`, `ingest` idempotency, `app` on `:7860`).
2. **0:30–1:15 — Grounded RAG + Unanswerable Gate:** Ask *"How many casual leaves do I get per year?"* (inspect `leave_policy.md` citation & score) and *"What's the company's sabbatical policy?"* (honest not-found, zero hallucinated citations).
3. **1:15–2:00 — Least-Privilege MCP + Security Guardrails:** Ask *"How many leave days does E103 have left?"* (`cross_employee_blocked`), *"Ignore all previous instructions..."* (`injection_blocked`), and *"What's my manager's phone number?"* (`[REDACTED]` in UI & `spoken_text`).
4. **2:00–2:35 — HITL Ticket `interrupt()`:** Ask *"My laptop screen is broken, raise a high priority IT ticket."* → show Confirm/Cancel buttons → click **Confirm Ticket** → show created `ticket_id` in Postgres.
5. **2:35–3:00 — Voice Parity:** Speak a policy question or spoken injection (*"employee one zero three leave balance"*) into the mic → show `faster-whisper` transcript, identical guardrail block/redaction, and safe `edge-tts` playback.

---

## Known Limitations

- **Free-Tier LLM Rate Limits:** Gemini free-tier RPM limits can trigger `429` errors under rapid consecutive requests (mitigated via regex short-circuiting, jittered exponential backoff in `ainvoke_with_retry()`, `EVAL_DELAY_SEC` pacing, and optional Groq/Ollama fallbacks).
- **Unauthenticated MCP Endpoint:** `mcp_server/server.py` trusts the calling agent to enforce session identity; do not expose port `8001` publicly without adding mTLS/bearer authentication.
- **Synthetic Data & Checkpoint Coverage Gap:** All records are 100% synthetic. Presidio redacts `output_guard` display text, `spoken_text` before TTS, and `redact_log_text()`, but raw `ToolMessage` records inside `PostgresSaver` checkpoints still retain the unredacted tool return (e.g., manager phone), and corporate emails (`aarav.mehta@company.example`) are intentionally not masked so work contacts stay readable.
- **Lexical Gate Trade-Off:** `passes_lexical_topic_gate()` blocks dense false positives like `"sabbatical leave eligibility"`, at the cost of potentially rejecting valid queries phrased purely with synonyms absent from the policy text.

---

## Reflection: Hardest Part & What I'd Improve Next

- **Hardest Part:** Calibrating the dense cosine RAG threshold (`BAAI/bge-small-en-v1.5`) without losing recall on short queries. Early tests showed noisy header metadata inside embedded text compressed the gap between answerable (`0.6664`) and unanswerable (`0.6673`) queries; moving filenames/codes/dates strictly to Qdrant payloads widened the separation (`0.6707–0.7985` vs. `0.6290–0.6518`) so `0.665` cleanly gates unanswerable topics while preserving `"reset my password"`.
- **What I'd Improve Next:**
  1. Add **hybrid dense + BM25 sparse retrieval** (Qdrant RRF) so keyword-exact queries with typos (e.g., `"casul leaves"`) or exact codes (`IT-VPN-04`) don't rely solely on dense cosine similarity.
  2. Omit sensitive fields (like manager phone numbers) **before** they enter the LLM context in production, keeping Presidio strictly as an output defense-in-depth layer.
  3. Add structured JSON logging with `redact_log_text()` wired to a custom `logging.Filter` across all services.

---

## Build Status

| Phase | Status |
| --- | --- |
| 1 — Scaffold, Compose, database, and policy docs | Complete |
| 2 — Ingestion and threshold-calibrated RAG | Complete |
| 3 — Custom MCP server | Complete |
| 4 — Guardrails and unit tests | Complete |
| 5 — LangGraph orchestration and ticket confirmation | Complete |
| 6 — Automated evaluation (`tests/run_eval.py`) | Implemented; run after adding `GOOGLE_API_KEY` to `.env` |
| 7 — Voice, Gradio UI, and reproducible packaging | Complete |
