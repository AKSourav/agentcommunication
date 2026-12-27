from dataclasses import dataclass, field

ORCHESTRATOR_QUEUE = "orchestrator"


def agent_queue(agent: str) -> str:
    return f"agent-{agent}"


@dataclass
class Message:
    role: str  # "user" or "assistant"
    text: str


@dataclass
class ConversationState:
    # One message list per agent, e.g. {"research": [...], "writer": [...]}
    history: dict[str, list[Message]] = field(default_factory=dict)
