from collections.abc import Sequence

from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI

from marginpilot.config import get_settings


class LLMConfigError(RuntimeError):
    pass


def chat_model(model: str) -> ChatOpenAI:
    """OpenAI-compatible chat model served through OpenRouter."""
    s = get_settings()
    if not s.openrouter_api_key.get_secret_value():
        raise LLMConfigError("OPENROUTER_API_KEY is not set.")
    if not model:
        raise LLMConfigError("Model id is empty. Set LLM_*_MODEL in .env.")
    return ChatOpenAI(
        model=model,
        base_url=s.openrouter_base_url,
        api_key=s.openrouter_api_key,
        temperature=0,
        max_tokens=s.llm_max_output_tokens,  # without a cap, providers reserve the model's full output limit
        timeout=s.llm_timeout_s,
        max_retries=s.llm_max_retries,
    )


def router_model() -> ChatOpenAI:
    """Cheap, fast model for intent routing."""
    return chat_model(get_settings().llm_router_model)


def analyst_model(tools: Sequence[BaseTool]) -> Runnable:
    """Tool-calling model that falls back to a second provider on failure.

    Tools are bound before `with_fallbacks` because the fallback wrapper has no `bind_tools`.
    With no tools the plain models are used (some providers reject an empty tool list).
    """
    s = get_settings()
    primary, fallback = chat_model(s.llm_analyst_model), chat_model(s.llm_fallback_model)
    if tools:
        primary, fallback = primary.bind_tools(tools), fallback.bind_tools(tools)
    return primary.with_fallbacks([fallback])
