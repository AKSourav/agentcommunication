# agentcommunication

Two examples exploring different ways to let multiple agents communicate with each other: one
using the [A2A](https://a2a-protocol.org/) protocol, one using [Temporal](https://temporal.io/)
durable workflows.

## a2a/

Each agent is its own HTTP server speaking A2A, with per-conversation memory (LangGraph +
`InMemorySaver`) and HTTP Basic auth. An orchestrator calls them over JSON-RPC.

```bash
cd a2a
export A2A_USERS='{"orchestrator":"change-me"}'
uv run agent_server.py research 8001
uv run agent_server.py writer 8002

export A2A_USERNAME=orchestrator A2A_PASSWORD=change-me
uv run orchestrator.py "some topic"
```

## temporal/

A single durable Temporal workflow holds the conversation and calls out to agent workers on their
own task queues. The workflow survives restarts and replays its history to pick up where it left
off.

Requires a local Temporal server running (`temporal server start-dev`).

```bash
cd temporal
export A2A_USERS='{"orchestrator":"change-me"}'
uv run agent_worker.py research
uv run agent_worker.py writer
uv run agent_worker.py router
uv run orchestrator.py
uv run uvicorn api:app --port 8000
```

Then: `curl -u orchestrator:change-me -d '{"text":"some topic"}' -H 'Content-Type: application/json' http://localhost:8000/chat`

## Status

Both are working examples of the architecture, not production systems: agent logic is stubbed
(no real LLM calls), and auth/credentials shown above are for local testing only.
