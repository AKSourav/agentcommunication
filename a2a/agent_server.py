import base64
import binascii
import json
import os
import secrets
import sys

import uvicorn
from a2a.helpers import new_task_from_user_message, new_text_message, new_text_part
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentSkill,
    HTTPAuthSecurityScheme,
    SecurityRequirement,
    SecurityScheme,
    StringList,
)
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from starlette.applications import Starlette
from starlette.authentication import (
    AuthCredentials,
    AuthenticationBackend,
    AuthenticationError,
    SimpleUser,
)
from starlette.middleware import Middleware
from starlette.middleware.authentication import AuthenticationMiddleware
from starlette.responses import JSONResponse

CARD_PATH = "/.well-known/agent-card.json"


def load_users() -> dict[str, str]:
    users = json.loads(os.environ.get("A2A_USERS", "{}"))
    if not users or not all(users.values()):
        sys.exit("""Set A2A_USERS, e.g. export A2A_USERS='{"orchestrator":"..."}'""")
    if any(":" in name for name in users):
        sys.exit("Usernames in A2A_USERS cannot contain ':'")
    return users


class BasicAuth(AuthenticationBackend):
    def __init__(self, users: dict[str, str]):
        self.users = users

    async def authenticate(self, conn):
        if conn.url.path == CARD_PATH:
            return None

        scheme, _, encoded = conn.headers.get("Authorization", "").partition(" ")
        if scheme.lower() != "basic":
            raise AuthenticationError("Basic auth required")
        try:
            decoded = base64.b64decode(encoded, validate=True).decode()
        except (binascii.Error, UnicodeDecodeError):
            raise AuthenticationError("Invalid credentials")

        username, _, password = decoded.partition(":")
        expected = self.users.get(username, "")
        matches = secrets.compare_digest(password.encode(), expected.encode())
        if not expected or not matches:
            raise AuthenticationError("Invalid credentials")
        return AuthCredentials(["authenticated"]), SimpleUser(username)


def unauthorized(conn, exc):
    return JSONResponse(
        {"error": str(exc)},
        status_code=401,
        headers={"WWW-Authenticate": 'Basic realm="a2a"'},
    )


async def research(state: MessagesState):
    asked = [m.content for m in state["messages"] if m.type == "human"]
    earlier = ", ".join(asked[:-1]) or "nothing"
    return {"messages": [("ai", f"Facts about: {asked[-1]} (earlier: {earlier})")]}


async def write(state: MessagesState):
    return {"messages": [("ai", f"REPORT\n{state['messages'][-1].content}")]}


AGENTS = {
    "research": (research, "Researches a topic and returns key facts"),
    "writer": (write, "Turns notes into a short report"),
}


def build_graph(node):
    g = StateGraph(MessagesState)
    g.add_node("work", node)
    g.add_edge(START, "work")
    g.add_edge("work", END)
    return g.compile(checkpointer=InMemorySaver())


class LangGraphExecutor(AgentExecutor):
    def __init__(self, graph):
        self.graph = graph

    async def execute(self, context: RequestContext, event_queue: EventQueue):
        task = context.current_task
        if task is None:
            task = new_task_from_user_message(context.message)
            await event_queue.enqueue_event(task)

        user = context.call_context.user.user_name
        thread_id = f"{user}:{task.context_id}"

        updater = TaskUpdater(event_queue, task.id, task.context_id)
        await updater.start_work()
        try:
            result = await self.graph.ainvoke(
                {"messages": [("user", context.get_user_input())]},
                config={"configurable": {"thread_id": thread_id}},
            )
        except Exception as exc:
            print(f"task {task.id} failed: {exc!r}", file=sys.stderr)
            await updater.failed(new_text_message("Agent failed, see server logs"))
            return
        answer = result["messages"][-1].content
        await updater.add_artifact([new_text_part(answer)], name="result")
        await updater.complete()

    async def cancel(self, context: RequestContext, event_queue: EventQueue):
        await TaskUpdater(event_queue, context.task_id, context.context_id).cancel()


def build_app(name: str, public_url: str) -> Starlette:
    node, description = AGENTS[name]
    card = AgentCard(
        name=f"{name}-agent",
        description=description,
        version="1.1.0",
        supported_interfaces=[
            AgentInterface(
                url=public_url, protocol_binding="JSONRPC", protocol_version="1.0"
            )
        ],
        capabilities=AgentCapabilities(streaming=True),
        default_input_modes=["text/plain"],
        default_output_modes=["text/plain"],
        skills=[AgentSkill(id=name, name=name, description=description, tags=[name])],
        security_schemes={
            "basic": SecurityScheme(
                http_auth_security_scheme=HTTPAuthSecurityScheme(scheme="Basic")
            )
        },
        security_requirements=[SecurityRequirement(schemes={"basic": StringList()})],
    )
    handler = DefaultRequestHandler(
        agent_executor=LangGraphExecutor(build_graph(node)),
        task_store=InMemoryTaskStore(),
        agent_card=card,
    )
    return Starlette(
        routes=[
            *create_agent_card_routes(card),
            *create_jsonrpc_routes(handler, rpc_url="/"),
        ],
        middleware=[
            Middleware(
                AuthenticationMiddleware,
                backend=BasicAuth(load_users()),
                on_error=unauthorized,
            )
        ],
    )


if __name__ == "__main__":
    name, port = sys.argv[1], int(sys.argv[2])
    public_url = os.getenv("PUBLIC_URL", f"http://localhost:{port}/")
    host = os.getenv("HOST", "127.0.0.1")
    uvicorn.run(build_app(name, public_url), host=host, port=port)
