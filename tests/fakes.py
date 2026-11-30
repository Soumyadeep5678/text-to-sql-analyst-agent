"""Scripted LLMs so both pipelines run offline and deterministically in tests and CI."""

from typing import Any

from crewai.llms.base_llm import BaseLLM
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage


def scripted_langchain(*replies: str) -> GenericFakeChatModel:
    return GenericFakeChatModel(messages=iter([AIMessage(content=r) for r in replies]))


class ScriptedCrewLLM(BaseLLM):
    """CrewAI custom LLM that returns canned replies in order and records the prompts it saw."""

    replies: list[str] = []
    prompts: list[Any] = []

    def call(self, messages, tools=None, callbacks=None, available_functions=None,
             from_task=None, from_agent=None, response_model=None, **kwargs):
        self.prompts.append(messages)
        if not self.replies:
            raise AssertionError("ScriptedCrewLLM ran out of replies")
        return self.replies.pop(0)

    def supports_function_calling(self) -> bool:
        return False

    def get_context_window_size(self) -> int:
        return 16_000


def crew_llm(*replies: str) -> ScriptedCrewLLM:
    return ScriptedCrewLLM(model="scripted", replies=list(replies), prompts=[])


def final(text: str) -> str:
    """CrewAI agents (without tools) expect a ReAct-style 'Final Answer:'."""
    return f"Thought: I now know the final answer\nFinal Answer: {text}"
