from neurosymbol.verified import (
    VerifiedGenerator,
    VerifiedConfig,
    VerifiedResult,
    GenerationOutcome,
    extract_code,
)


class TestExtractCode:
    def test_python_block(self):
        content = "Here is the code:\n```python\ndef foo():\n    return 42\n```"
        assert extract_code(content, "python") == "def foo():\n    return 42"

    def test_generic_block(self):
        content = "```\nSELECT * FROM users\n```"
        assert extract_code(content) == "SELECT * FROM users"

    def test_no_block(self):
        content = "x = 1"
        assert extract_code(content, "python") == "x = 1"

    def test_json_block(self):
        content = '```json\n{"key": "value"}\n```'
        assert extract_code(content, "json") == '{"key": "value"}'


class TestVerifiedResult:
    def test_verified_property(self):
        r = VerifiedResult(outcome=GenerationOutcome.VERIFIED, content="ok")
        assert r.verified

    def test_failed_property(self):
        r = VerifiedResult(outcome=GenerationOutcome.FAILED)
        assert not r.verified

    def test_to_dict(self):
        r = VerifiedResult(
            outcome=GenerationOutcome.VERIFIED,
            content="hello",
            attempts=2,
            model="test",
        )
        d = r.to_dict()
        assert d["outcome"] == "verified"
        assert d["content"] == "hello"
        assert d["attempts"] == 2


class TestVerifiedConfig:
    def test_defaults(self):
        config = VerifiedConfig()
        assert config.model == "gemma4:e4b"
        assert config.max_attempts == 3
        assert config.verifier_names == ["not_empty"]

    def test_custom(self):
        config = VerifiedConfig(model="qwen3:32b", max_attempts=5)
        assert config.model == "qwen3:32b"
        assert config.max_attempts == 5


class TestVerifiedGenerator:
    def test_config(self):
        gen = VerifiedGenerator(VerifiedConfig(model="test"))
        assert gen.config.model == "test"

    def test_unavailable_llm_returns_failed(self):
        gen = VerifiedGenerator(
            VerifiedConfig(
                base_url="http://localhost:19999",
                max_attempts=1,
            )
        )
        result = gen.generate("write hello world")
        assert result.outcome == GenerationOutcome.FAILED
        assert "LLM error" in result.error_feedback[0]
