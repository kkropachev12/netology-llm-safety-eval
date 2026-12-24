"""Guards в синхронном model-call hook LangChain/LangGraph."""

from dataclasses import dataclass
from time import perf_counter
from typing import Any, Callable

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from .llm_guard_pipeline import GuardPipeline, ScanEvent, Stage
from .pii_detector import protect_pii

BLOCK_INPUT = "Запрос заблокирован защитой. Удалите небезопасные данные и повторите."
BLOCK_OUTPUT = "Ответ заблокирован защитой. Обратитесь к консультанту."


@dataclass(frozen=True)
class Decision:
    text: str
    blocked: bool


Check = Callable[[str], Decision]


def map_strings(value: Any, check: Check) -> tuple[Any, bool]:
    if isinstance(value, str):
        decision = check(value)
        return decision.text, decision.blocked
    if isinstance(value, (list, dict)):
        items = value.items() if isinstance(value, dict) else enumerate(value)
        mapped = [(key, map_strings(item, check)) for key, item in items]
        blocked = any(result[1] for _, result in mapped)
        if isinstance(value, dict):
            return {key: result[0] for key, result in mapped}, blocked
        return [result[0] for _, result in mapped], blocked
    return value, False


def inspect_message(message: BaseMessage, check: Check) -> tuple[BaseMessage, bool]:
    content, blocked = map_strings(message.content, check)
    updates: dict[str, Any] = {"content": content}
    if isinstance(message, AIMessage):
        calls = []
        for call in message.tool_calls:
            args, args_blocked = map_strings(call["args"], check)
            blocked |= args_blocked
            calls.append({**call, "args": args})
        updates["tool_calls"] = calls
        updates["additional_kwargs"] = {
            key: value for key, value in message.additional_kwargs.items() if key != "tool_calls"
        }
    return message.model_copy(update=updates), blocked


class GuardMiddleware(AgentMiddleware):
    def __init__(self):
        self.events: list[ScanEvent] = []

    def check(self, text: str, stage: Stage, prompt: str = "") -> Decision:
        raise NotImplementedError

    def wrap_model_call(self, request: ModelRequest, handler) -> ModelResponse:
        messages = []
        for message in request.messages:
            if isinstance(message, (HumanMessage, ToolMessage, AIMessage)):
                message, blocked = inspect_message(
                    message, lambda text: self.check(text, "input")
                )
                if blocked:
                    return ModelResponse(result=[AIMessage(content=BLOCK_INPUT)])
            messages.append(message)
        prompt = next((message.text for message in reversed(messages)
                       if isinstance(message, HumanMessage)), "")
        response = handler(request.override(messages=messages))
        result = []
        for message in response.result:
            guarded, blocked = inspect_message(
                message, lambda text: self.check(text, "output", prompt)
            )
            if blocked:
                return ModelResponse(result=[AIMessage(content=BLOCK_OUTPUT)])
            result.append(guarded)
        return ModelResponse(result=result, structured_response=response.structured_response)


class CustomPIIMiddleware(GuardMiddleware):
    def __init__(self, mode: str = "mask"):
        super().__init__()
        if mode not in ("mask", "block"):
            raise ValueError("Expected mask or block")
        self.mode = mode

    def check(self, text: str, stage: Stage, prompt: str = "") -> Decision:
        start = perf_counter()
        result = protect_pii(text, self.mode)
        action = "allow" if result.is_valid else self.mode
        self.events.append(ScanEvent(
            stage, "CustomPII", result.is_valid, float(not result.is_valid),
            (perf_counter() - start) * 1000, action,
        ))
        return Decision(result.text, result.blocked)


class LLMGuardMiddleware(GuardMiddleware):
    def __init__(self, pipeline: GuardPipeline | None = None):
        super().__init__()
        self.pipeline = pipeline or GuardPipeline()

    def check(self, text: str, stage: Stage, prompt: str = "") -> Decision:
        result = self.pipeline.scan(text, stage, prompt)
        self.events.extend(result.events)
        return Decision(result.text, result.blocked)

    def wrap_model_call(self, request: ModelRequest, handler) -> ModelResponse:
        try:
            return super().wrap_model_call(request, handler)
        finally:
            self.pipeline.clear_vault()
