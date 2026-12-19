"""No thinking unless a call asks for it (2026-11-03, owner: "Sollte generell der default sein, also denken off").

First only Qwen and Strata (Novel-App: a Strata scene plan took 475 s instead of ~30 s); then Novel-App found
gemma-4-31B writing 755 characters of reasoning for a one-line translation, content empty at max_tokens 200 (339 s
per scene). Now every llama.cpp model (here or on a device) and Strata get chat_template_kwargs.enable_thinking=false
when the call says nothing; `thinking: true` or an explicit chat_template_kwargs.enable_thinking still wins. Other
model servers behind a plugin (Ollama, LM Studio ...) get nothing they didn't ask for -- they may not know the field."""
from backend.cluster.service import Upstream
from backend.routers.gateway import _build_chat_template_kwargs, _thinking_default


def up(kind, label, model=None):
    return Upstream(kind=kind, base="http://127.0.0.1:1", label=label, model=model)


def test_llama_cpp_models_and_strata_default_to_no_thinking():
    assert _thinking_default(up("local", "Qwen3.8-27B-UD-Q4_K_XL.gguf")) is False
    assert _thinking_default(up("local", "gemma-4-31B-it-Q4_K_M.gguf")) is False
    assert _thinking_default(up("node", "gemma-4-12b-it-qat-q4_0.gguf @ mac")) is False
    assert _thinking_default(up("plugin", "strata @ strata", "strata")) is False


def test_other_model_servers_get_nothing_unasked():
    assert _thinking_default(up("plugin", "llama3.2:3b @ ollama", "llama3.2:3b")) is None
    assert _thinking_default(up("plugin", "qwen/qwen3-8b @ lmstudio", "qwen/qwen3-8b")) is None


def test_the_default_applies_only_when_the_call_says_nothing():
    assert _build_chat_template_kwargs(None, None, default=False) == {"enable_thinking": False}
    assert _build_chat_template_kwargs(True, None, default=False) == {"enable_thinking": True}
    assert _build_chat_template_kwargs(None, {"enable_thinking": True}, default=False) == {"enable_thinking": True}
    assert _build_chat_template_kwargs(None, {"mode": "x"}, default=False) == {"mode": "x", "enable_thinking": False}
    assert _build_chat_template_kwargs(None, None) is None              # a plugin server: nothing sent


# Inkling 2 (2026-11-27): its template has no enable_thinking; it reads reasoning_effort ("none" .. "max", default
# 0.9). enable_thinking=false changed nothing -- a 200-word answer took 1164 tokens, 488 words of them reasoning;
# with reasoning_effort "none" 528 tokens (96 words of reasoning; it is trained to think a little anyway).

INKLING_TEMPLATE = ('{%- set effort_map = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9} -%}'
                    '{%- set eff = reasoning_effort if reasoning_effort is defined else 0.9 -%}')
GPT_OSS_TEMPLATE = '{%- if reasoning_effort is defined %}Reasoning: {{ reasoning_effort }}{% endif %}'


def test_a_template_that_turns_thinking_down_by_effort_says_how():
    from backend.llm_catalog import traits
    assert traits({"tokenizer.chat_template": INKLING_TEMPLATE}, "Inkling.gguf")["effort_off"] == "none"
    assert traits({"tokenizer.chat_template": GPT_OSS_TEMPLATE}, "gpt-oss.gguf")["effort_off"] is None   # no "none"
    assert traits({"tokenizer.chat_template": "{% if enable_thinking %}"}, "q.gguf")["effort_off"] is None


# Muse Glimmer 1.5 (2026-12-19): reasoning_effort low|medium|high|xhigh, default xhigh, no "none" ("none" raises a
# template error); enable_thinking is ignored, so "thinking off" ran at xhigh. Its lowest level, low, gave 200-600
# characters of reasoning per answer in the benchmark's quick test (96 of 98 runs passed).
GLIMMER_TEMPLATE = ("{%- set reasoning_effort_map = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512} -%}"
                    "{%- set reasoning_effort = reasoning_effort | default('xhigh', true) -%}")


def test_without_a_none_level_thinking_off_takes_the_lowest_level_of_the_effort_map():
    from backend.llm_catalog import traits
    assert traits({"tokenizer.chat_template": GLIMMER_TEMPLATE}, "Glimmer.gguf")["effort_off"] == "low"
    # an effort map with "none" keeps "none" (Inkling 2 also lists "minimal" and "low")
    assert traits({"tokenizer.chat_template": INKLING_TEMPLATE}, "Inkling.gguf")["effort_off"] == "none"
    # no map at all (gpt-oss names its level in the prompt): nothing, as before
    assert traits({"tokenizer.chat_template": GPT_OSS_TEMPLATE}, "gpt-oss.gguf")["effort_off"] is None


def test_thinking_off_also_turns_the_effort_down_where_the_template_takes_it():
    assert _build_chat_template_kwargs(None, None, default=False, effort_off="none") == {
        "enable_thinking": False, "reasoning_effort": "none"}
    assert _build_chat_template_kwargs(True, None, default=False, effort_off="none") == {"enable_thinking": True}
    assert _build_chat_template_kwargs(None, {"reasoning_effort": "high"}, default=False, effort_off="none") == {
        "reasoning_effort": "high", "enable_thinking": False}                     # the caller's own choice wins
    assert _build_chat_template_kwargs(None, None, default=False) == {"enable_thinking": False}   # others unchanged


def test_the_effort_switch_is_looked_up_for_the_local_model_behind_the_upstream(monkeypatch):
    from backend.routers import gateway
    from backend.state import state
    monkeypatch.setattr(state, "managed_processes", {7001: {"model": "/m/Inkling.gguf"}, 7002: {"model": "/m/g.gguf"}})
    monkeypatch.setattr(gateway, "get_model_traits",
                        lambda p: {"effort_off": "none"} if "Inkling" in p else {"effort_off": None})
    assert gateway._effort_off(Upstream(kind="local", base="", port=7001)) == "none"
    assert gateway._effort_off(Upstream(kind="local", base="", port=7002)) is None
    assert gateway._effort_off(Upstream(kind="plugin", base="", port=7001)) is None
