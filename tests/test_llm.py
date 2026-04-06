import json

from neurosymbol.llm import LLMClient, LLMConfig, LLMResponse


class TestLLMClient:
    def test_config_defaults(self):
        config = LLMConfig()
        assert config.model == "gemma4:e4b"
        assert config.base_url == "http://localhost:11434"
        assert config.temperature == 0.3

    def test_custom_config(self):
        config = LLMConfig(model="qwen3:32b", temperature=0.7)
        assert config.model == "qwen3:32b"
        assert config.temperature == 0.7

    def test_response_dataclass(self):
        resp = LLMResponse(
            content="hello",
            model="gemma4:e4b",
            prompt_tokens=10,
            completion_tokens=5,
        )
        assert resp.content == "hello"
        assert resp.done

    def test_response_to_dict(self):
        resp = LLMResponse(content="test", model="test-model")
        assert resp.content == "test"

    def test_unavailable_returns_false(self):
        config = LLMConfig(base_url="http://localhost:19999")
        client = LLMClient(config)
        assert not client.is_available()
        client.close()

    def test_context_manager(self):
        config = LLMConfig(base_url="http://localhost:19999")
        with LLMClient(config) as client:
            assert not client.is_available()
