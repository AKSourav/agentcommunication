"""python agent_worker.py research
   python agent_worker.py writer
   python agent_worker.py router
"""
import asyncio
import sys

from langgraph.graph import END, START, MessagesState, StateGraph
from temporalio import activity
from temporalio.worker import Worker

from connection import connect
from shared import Message, agent_queue


# state["messages"] holds the whole conversation.
# Replace each body with your LLM call:
#     reply = await llm.ainvoke(state["messages"])
#     return {"messages": [reply]}
async def research(state: MessagesState):
    asked = [m.content for m in state["messages"] if m.type == "human"]
    earlier = ", ".join(asked[:-1]) or "nothing"
    return {"messages": [("ai", f"Facts about: {asked[-1]} (earlier: {earlier})")]}


async def write(state: MessagesState):
    return {"messages": [("ai", f"REPORT\n{state['messages'][-1].content}")]}


# Decides which agent(s) the question actually needs, instead of always
# running the full research -> write pipeline. Replace with an LLM call
# that returns one of "research", "writer", "both":
#     reply = await llm.ainvoke(state["messages"] + [("system", ROUTER_PROMPT)])
#     return {"messages": [reply]}
ROUTER_KEYWORDS = {
    "writer": ("draft", "format this", "turn this into a report"),
    "research": ("just the facts", "no report", "skip the write-up"),
}


async def route(state: MessagesState):
    text = state["messages"][-1].content.lower()
    for name, keywords in ROUTER_KEYWORDS.items():
        if any(k in text for k in keywords):
            return {"messages": [("ai", name)]}
    return {"messages": [("ai", "both")]}


AGENTS = {"research": research, "writer": write, "router": route}


def build_graph(node):
    g = StateGraph(MessagesState)
    g.add_node("work", node)
    g.add_edge(START, "work")
    g.add_edge("work", END)
    return g.compile()  # no checkpointer: the workflow sends the history


def make_activity(graph):
    @activity.defn(name="run_agent")
    async def run_agent(messages: list[Message]) -> str:
        result = await graph.ainvoke(
            {"messages": [(m.role, m.text) for m in messages]}
        )
        return result["messages"][-1].content

    return run_agent


async def main():
    name = sys.argv[1]
    graph = build_graph(AGENTS[name])
    worker = Worker(
        await connect(),
        task_queue=agent_queue(name),
        activities=[make_activity(graph)],
        max_concurrent_activities=10,  # limits parallel LLM calls per worker
    )
    print(f"{name} agent is waiting for work")
    await worker.run()


if __name__ == "__main__":
    asyncio.run(main())
