import asyncio
from datetime import timedelta

from temporalio import workflow
from temporalio.common import RetryPolicy
from temporalio.worker import Worker

with workflow.unsafe.imports_passed_through():
    from connection import connect
    from shared import ORCHESTRATOR_QUEUE, ConversationState, Message, agent_queue

MAX_MESSAGES = 20  # per agent; keeps the history and LLM prompts small


@workflow.defn
class Conversation:
    @workflow.init
    def __init__(self, state: ConversationState) -> None:
        self.state = state
        self.lock = asyncio.Lock()
        self.closed = False

    @workflow.run
    async def run(self, state: ConversationState) -> None:
        # Stay open for more questions until closed or the event log gets long.
        await workflow.wait_condition(
            lambda: self.closed or workflow.info().is_continue_as_new_suggested()
        )
        await workflow.wait_condition(workflow.all_handlers_finished)
        if not self.closed:
            workflow.continue_as_new(self.state)  # fresh log, same memory

    @workflow.update
    async def ask(self, text: str) -> str:
        async with self.lock:  # one question at a time per conversation
            routing = await self.call_agent("router", text)
            route = routing[-1].text.strip().lower()
            self.state.history["router"] = routing[-MAX_MESSAGES:]

            if route == "research":
                research = await self.call_agent("research", text)
                self.state.history["research"] = research[-MAX_MESSAGES:]
                return research[-1].text

            if route == "writer":
                writer = await self.call_agent("writer", text)
                self.state.history["writer"] = writer[-MAX_MESSAGES:]
                return writer[-1].text

            # route == "both": the default research -> write pipeline.
            research = await self.call_agent("research", text)
            notes = research[-1].text
            writer = await self.call_agent("writer", notes)

            # Remember the turn only if both agents succeeded.
            self.state.history["research"] = research[-MAX_MESSAGES:]
            self.state.history["writer"] = writer[-MAX_MESSAGES:]
            return writer[-1].text

    @workflow.signal
    def close(self) -> None:
        self.closed = True

    async def call_agent(self, agent: str, text: str) -> list[Message]:
        """Run a remote agent and return its history including the reply."""
        messages = self.state.history.get(agent, []) + [Message("user", text)]
        reply = await workflow.execute_activity(
            "run_agent",
            messages,
            result_type=str,
            task_queue=agent_queue(agent),
            start_to_close_timeout=timedelta(minutes=5),  # one attempt
            schedule_to_close_timeout=timedelta(minutes=20),  # all attempts + queueing
            retry_policy=RetryPolicy(maximum_attempts=3),
        )
        return messages + [Message("assistant", reply)]


async def main():
    worker = Worker(
        await connect(), task_queue=ORCHESTRATOR_QUEUE, workflows=[Conversation]
    )
    print("orchestrator is waiting for work")
    await worker.run()


if __name__ == "__main__":
    asyncio.run(main())
