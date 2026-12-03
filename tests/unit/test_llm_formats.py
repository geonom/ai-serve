"""backend/llm_formats.py -- Anthropic /v1/messages and OpenAI /v1/responses on the gateway (2026-12-03; until then
LiteLLM translated them to Chat Completions, the gateway answered 405). llama-server speaks both itself; the gateway
only relays and keeps its own rules:
- the gateway's load fields (gpu_id, keep_alive, ctx_size, parallel, mtp) are taken out, not sent upstream;
- thinking is off unless the call asks for it, each format in its own words: Messages `thinking: {type: enabled}`,
  Responses `reasoning: {effort}` (effort "none" = off); the gateway's own `thinking: true|false` works in both;
  an explicit chat_template_kwargs.enable_thinking always wins (applied by gateway._build_chat_template_kwargs)."""
import pytest

from backend import llm_formats as F


def test_load_fields_are_taken_out():
    body = {"model": "m", "messages": [], "gpu_id": 1, "keep_alive": 60, "ctx_size": 8192, "parallel": 2, "mtp": False,
            "temperature": 0.3}
    fwd, load = F.split(body)
    assert fwd == {"model": "m", "messages": [], "temperature": 0.3}
    assert load == {"gpu_id": 1, "keep_alive": 60, "ctx_size": 8192, "parallel": 2, "mtp": False}
    assert body["gpu_id"] == 1                       # the caller's dict is left alone


class TestMessagesThinking:
    def test_absent_is_the_default(self):
        fwd, thinking = F.messages_thinking({"messages": []})
        assert thinking is None and "thinking" not in fwd

    def test_enabled_is_on_and_kept_for_llama_server(self):
        fwd, thinking = F.messages_thinking({"thinking": {"type": "enabled", "budget_tokens": 2000}})
        assert thinking is True and fwd["thinking"] == {"type": "enabled", "budget_tokens": 2000}

    def test_disabled_is_off(self):
        fwd, thinking = F.messages_thinking({"thinking": {"type": "disabled"}})
        assert thinking is False and "thinking" not in fwd

    @pytest.mark.parametrize("value,expected", [(True, True), (False, False)])
    def test_the_gateways_own_bool(self, value, expected):
        fwd, thinking = F.messages_thinking({"thinking": value})
        assert thinking is expected
        assert fwd.get("thinking") == ({"type": "enabled"} if expected else None)

    @pytest.mark.parametrize("value", ["yes", 1, {"type": "sometimes"}, []])
    def test_anything_else_is_refused(self, value):
        with pytest.raises(ValueError):
            F.messages_thinking({"thinking": value})


class TestResponsesThinking:
    def test_absent_is_the_default(self):
        assert F.responses_thinking({"input": "Hi"}) == ({"input": "Hi"}, None)

    @pytest.mark.parametrize("effort", ["low", "medium", "high"])
    def test_an_effort_is_on(self, effort):
        fwd, thinking = F.responses_thinking({"reasoning": {"effort": effort}})
        assert thinking is True and fwd["reasoning"] == {"effort": effort}

    def test_effort_none_is_off(self):
        assert F.responses_thinking({"reasoning": {"effort": "none"}})[1] is False

    def test_reasoning_without_effort_is_on(self):     # e.g. only `summary`
        assert F.responses_thinking({"reasoning": {"summary": "auto"}})[1] is True

    @pytest.mark.parametrize("value", [True, False])
    def test_the_gateways_own_bool_is_taken_out(self, value):
        fwd, thinking = F.responses_thinking({"thinking": value, "input": "Hi"})
        assert thinking is value and fwd == {"input": "Hi"}

    @pytest.mark.parametrize("body", [{"thinking": "yes"}, {"reasoning": "high"}])
    def test_anything_else_is_refused(self, body):
        with pytest.raises(ValueError):
            F.responses_thinking(body)
