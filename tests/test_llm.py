import pytest

from marginpilot import llm
from marginpilot.config import Settings


@pytest.fixture
def settings(monkeypatch):
    def use(**values):
        s = Settings(_env_file=None, **values)
        monkeypatch.setattr(llm, "get_settings", lambda: s)
        return s

    return use


def test_missing_api_key_raises(settings):
    settings(openrouter_api_key="", llm_router_model="some/model")
    with pytest.raises(llm.LLMConfigError, match="OPENROUTER_API_KEY"):
        llm.router_model()


def test_missing_model_raises(settings):
    settings(openrouter_api_key="key", llm_router_model="")
    with pytest.raises(llm.LLMConfigError, match="Model id"):
        llm.router_model()


def test_router_model_uses_openrouter(settings):
    settings(openrouter_api_key="key", llm_router_model="some/model")
    model = llm.router_model()
    assert model.model_name == "some/model"
    assert str(model.openai_api_base).startswith("https://openrouter.ai")
    assert model.temperature == 0
    assert model.max_tokens == 2000  # capped, so requests do not reserve the model's full output limit
