import json
import os
import secrets
import uuid
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from pydantic import BaseModel, Field
from temporalio.client import WithStartWorkflowOperation, WorkflowUpdateFailedError
from temporalio.common import WorkflowIDConflictPolicy

from connection import connect
from orchestrator import Conversation
from shared import ORCHESTRATOR_QUEUE, ConversationState

USERS: dict[str, str] = json.loads(os.environ["A2A_USERS"])
if not USERS or not all(USERS.values()) or any(":" in name for name in USERS):
    raise RuntimeError("A2A_USERS needs non-empty passwords and no ':' in names")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.temporal = await connect()
    yield


app = FastAPI(lifespan=lifespan)


def current_user(
    credentials: Annotated[HTTPBasicCredentials, Depends(HTTPBasic())],
) -> str:
    expected = USERS.get(credentials.username, "")
    matches = secrets.compare_digest(
        credentials.password.encode(), expected.encode()
    )
    if not expected or not matches:
        raise HTTPException(
            401, "Invalid credentials", headers={"WWW-Authenticate": "Basic"}
        )
    return credentials.username


class ChatRequest(BaseModel):
    text: str = Field(min_length=1)
    conversation_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()), pattern=r"^[A-Za-z0-9_-]{1,64}$"
    )


@app.post("/chat")
async def chat(body: ChatRequest, user: Annotated[str, Depends(current_user)]):
    # The username is part of the ID, so users can't open each other's conversations.
    start = WithStartWorkflowOperation(
        Conversation.run,
        ConversationState(),
        id=f"chat:{user}:{body.conversation_id}",
        task_queue=ORCHESTRATOR_QUEUE,
        id_conflict_policy=WorkflowIDConflictPolicy.USE_EXISTING,
    )
    try:
        # Starts the conversation if it's new, then asks and waits for the answer.
        answer = await app.state.temporal.execute_update_with_start_workflow(
            Conversation.ask, body.text, start_workflow_operation=start
        )
    except WorkflowUpdateFailedError:
        raise HTTPException(502, "An agent failed. See the Temporal UI for details.")
    return {"conversation_id": body.conversation_id, "answer": answer}
