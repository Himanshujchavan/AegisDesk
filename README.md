# AegisDesk

AegisDesk is an in-progress HR/IT helpdesk agent for the GoAified AI Agent Engineer Intern take-home assignment. This repository currently contains the Phase 1 database and policy scaffold, Phase 2 policy ingestion and retrieval components, and the standalone Phase 3 MCP server. The guarded LangGraph workflow, voice UI, and end-to-end evaluation are not implemented yet.

All employee records and policy examples in this project are synthetic. Do not use real employee information in the seed data or tests.

## Current implementation

- **PostgreSQL scaffold:** normalized employee, leave, asset, and ticket tables; synthetic E101–E110 seed data; and a least-privilege `helpdesk_app` role. The role has the ticket sequence grant required for inserts.
- **Policy corpus:** seven synthetic Markdown policies, split into numbered sections.
- **Policy ingestion:** header-aware chunks embedded with FastEmbed and upserted into Qdrant. Per-document hashes, chunking version, and embedding model let unchanged documents skip re-embedding.
- **Policy retrieval:** query embeddings use `query_embed()`, results below `RAG_SCORE_THRESHOLD` are rejected, accepted sources retain document/section metadata, and retrieved text is wrapped as untrusted policy data.
- **Calibration:** `scripts/ingest.py --calibrate` prints similarity scores for answerable and unanswerable queries. The `.665` threshold is provisional; calibrate it against the actual corpus before relying on retrieval behavior.
- **Standalone MCP service:** a Streamable HTTP server exposes six fixed PostgreSQL tools using parameterized queries and the least-privilege `helpdesk_app` role. The profile tool omits salary, PAN, phone, and email; manager contact is retrieved only through the employee's own manager relationship.
- **Guardrail foundation:** deterministic injection and cross-employee checks run before the structured LLM classifier; Presidio is restricted to Indian phone, PAN, and Aadhaar patterns, with IDs, policy codes, and official aliases allowlisted. Both display and spoken response fields have a redaction helper.

## Architecture so far

```text
data/policies/*.md
        │
        ▼
scripts/ingest.py ── FastEmbed document embeddings ──► Qdrant
                                                         ▲
                                                         │ query_embed()
                                                         │
                                               app/rag.py
                                       threshold + source metadata
                                       untrusted-data delimiters

db/init.sql ──► PostgreSQL (synthetic records and least-privilege role)

MCP client ── Streamable HTTP (/mcp) ──► mcp_server/server.py
                                             │
                                             └── PostgreSQL as helpdesk_app
```

The database schema and `DATABASE_URL` example currently use the same development-only `helpdesk_app` password. If you change it, update both `db/init.sql` and `DATABASE_URL`; the old `HELPDESK_DB_PASSWORD` variable was removed because it was not consumed by initialization.

## Run the current scaffold

1. Copy `.env.example` to `.env`. The current ingestion service does not need an LLM API key.
2. With Docker Compose available, run:

   ```sh
   docker compose up --build
   ```

   This starts PostgreSQL and Qdrant, waits for their health checks, runs the one-shot ingestion/calibration service, and starts the MCP server on port 8001. The current ingest container installs its Python packages at startup; pinned requirements and a prebuilt image are deferred to the packaging phase.
3. Inspect the ingestion output:

   ```sh
   docker compose logs ingest
   ```

   On a fresh volume, expect chunk statistics, a Qdrant collection creation/update summary, and calibration scores. Run ingestion again to check idempotency; unchanged documents should report that they are up to date.

To confirm the seeded employee count:

```sh
docker compose exec postgres \
  psql -U postgres -d aegisdesk \
  -c "SELECT count(*) AS employees FROM employees;"
```

Expected result: `10`.

To check the least-privilege ticket insert grant, run a test insert inside a transaction. The inserted row is rolled back:

```sh
docker compose exec -T postgres psql -U postgres -d aegisdesk <<'SQL'
BEGIN;
SET ROLE helpdesk_app;
INSERT INTO tickets (employee_id, category, priority, subject, description)
VALUES ('E102', 'IT', 'low', 'Permission check', 'Rolled-back permission test')
RETURNING ticket_id;
ROLLBACK;
SQL
```

For a full Phase 3 HTTP check, install the pinned MCP dependencies, start PostgreSQL and MCP, then run the smoke script. It tests all six tools, malformed IDs, an unknown employee, invalid ticket enums, ticket persistence, and denied writes outside `tickets`. It creates one synthetic smoke-test ticket for E102.

```sh
python3.11 -m venv .venv
.venv/bin/pip install -r requirements-mcp.txt
docker compose up --build -d postgres mcp
DATABASE_URL=postgresql://helpdesk_app:helpdesk_app_pass@127.0.0.1:5433/aegisdesk \
MCP_SERVER_URL=http://127.0.0.1:8001/mcp \
.venv/bin/python scripts/smoke_mcp.py
```

Expected output includes `MCP tools, validation, ticket persistence, and DB write restrictions: passed`.

## Phase 4 guard checks

Install the pinned Phase 4 dependencies in the same virtual environment and run the offline suite; no LLM keys or network calls are needed:

```sh
.venv/bin/pip install -r requirements-guards.txt
.venv/bin/python -m pytest -q tests/test_guards.py
```

The tests cover direct and obfuscated injection, spoken employee IDs, same-employee versus cross-employee references, citation membership, allowlists, and Presidio redaction. The seeded `+91-90000-00101` phone format is detected by the custom recognizer. Tests generate Aadhaar-shaped digits at runtime rather than storing a fixed identifier. Presidio uses a regex-only NLP configuration and analyzes only phone, PAN, and Aadhaar entity types so employee names are not masked.

## Configuration notes

- `RAG_SCORE_THRESHOLD` is a tunable cosine-similarity cutoff, not a universal constant. Use calibration output to compare the lowest answerable scores with the highest unanswerable scores; if they overlap, inspect retrieval/chunking rather than blindly choosing a midpoint.
- Set `AGENT_MODEL` and `GUARD_MODEL` in `.env`; model names are not supplied as code defaults. Gemini is primary when `GOOGLE_API_KEY` is present. Groq and Ollama are added as fallbacks only when their corresponding credentials or base URL are configured.
- Keep all seeded identity and contact data synthetic. In production, sensitive contact fields should be omitted or redacted before entering an LLM prompt, with output redaction retained as defense in depth.
- **MCP trust boundary:** the server authenticates to PostgreSQL as `helpdesk_app`, but does not authenticate its own callers. It trusts the calling agent to bind employee IDs to the logged-in session; do not expose this service directly to untrusted clients. Database grants limit writes to `tickets`, but read tools can access any valid employee ID when called directly.

## Build status

| Phase | Status |
| --- | --- |
| 1 — Scaffold, Compose, database, and policy docs | Implemented; schema, seed data, and ticket sequence insert verified against temporary PostgreSQL |
| 2 — Ingestion and threshold-calibrated RAG | Implemented; calibrate and verify against local Qdrant |
| 3 — Custom MCP server | Implemented; all six tools, malformed IDs/enums, ticket persistence, and DB write restrictions verified over direct HTTP/PostgreSQL |
| 4 — Guardrails and unit tests | Implemented; offline `tests/test_guards.py` passes |
| 5 — LangGraph orchestration and ticket confirmation | Not started |
| 6 — Automated evaluation | Not started |
| 7 — Voice, UI, and reproducible packaging | Not started |

This README documents only the current scaffold; it will be expanded as later phases are implemented and verified.
