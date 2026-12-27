import asyncio
import os
import sys
import uuid
from typing import TypedDict

import httpx
from a2a.client import ClientConfig, create_client
from a2a.helpers import get_artifact_text, new_text_message
from a2a.types import Role, SendMessageRequest, TaskState
from langgraph.graph import END, START, StateGraph

RESEARCH_URL = os.getenv("RESEARCH_URL", "http://localhost:8001")
WRITER_URL = os.getenv("WRITER_URL", "http://localhost:8002")


async def call_agent(url: str, text: str, context_id: str) -> str:
    auth = (os.environ["A2A_USERNAME"], os.environ["A2A_PASSWORD"])
    async with httpx.AsyncClient(timeout=120, auth=auth) as http:
        client = await create_client(
            url, ClientConfig(httpx_client=http, streaming=False)
        )
        request = SendMessageRequest(
            message=new_text_message(
                text, role=Role.ROLE_USER, context_id=context_id
            )
        )
        async for response in client.send_message(request):
            task = response.task
            if task.status.state != TaskState.TASK_STATE_COMPLETED:
                state = TaskState.Name(task.status.state)
                raise RuntimeError(f"{url} returned {state}")
            return "\n".join(get_artifact_text(a) for a in task.artifacts)
    raise RuntimeError(f"No response from {url}")


class State(TypedDict):
    context_id: str
    topic: str
    notes: str
    report: str


async def research_node(state: State):
    notes = await call_agent(RESEARCH_URL, state["topic"], state["context_id"])
    return {"notes": notes}


async def writer_node(state: State):
    report = await call_agent(WRITER_URL, state["notes"], state["context_id"])
    return {"report": report}


g = StateGraph(State)
g.add_node("research", research_node)
g.add_node("write", writer_node)
g.add_edge(START, "research")
g.add_edge("research", "write")
g.add_edge("write", END)
graph = g.compile()


if __name__ == "__main__":
    topic = sys.argv[1] if len(sys.argv) > 1 else "Kafka"
    context_id = sys.argv[2] if len(sys.argv) > 2 else str(uuid.uuid4())
    result = asyncio.run(graph.ainvoke({"topic": topic, "context_id": context_id}))
    print(result["report"])
    print(f"\nConversation ID: {context_id}")
