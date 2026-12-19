"""Thinking asked for in a way the model can't take (owner 2026-12-19: "gute Defaults und Rückmeldungen für thinking,
falls falsch aufgerufen"). Where the meaning is clear the gateway corrects it and says so (a notice: response header
X-AI-Serve-Notice and backend.log); where it isn't, a 400 that names what the model takes. Rules pure in
backend/thinking_rules.py.

Templates as found 2026-12-19: Muse Glimmer 1.5 takes reasoning_effort low|medium|high|xhigh only (anything else, "none"
too, is a template error; default xhigh; enable_thinking ignored). Inkling 2 takes none|minimal|low|medium|high|xhigh|max
or a number 0.0..0.99. gpt-oss reads any string unchecked (no map: nothing known, nothing changed). Qwen/Gemma read
enable_thinking only."""
import pytest

from backend.thinking_rules import DROP, MISSING, ModelThinking, ThinkingRefused, model_thinking, settle

GLIMMER = ModelThinking(levels=("low", "medium", "high", "xhigh"), reads_effort=True, thinks=True, effort_off="low")
INKLING = ModelThinking(levels=("none", "minimal", "low", "medium", "high", "xhigh", "max"), numeric=True,
                        reads_effort=True, thinks=True, effort_off="none")
QWEN = ModelThinking(reads_effort=False, thinks=True)
PLAIN = ModelThinking(reads_effort=False, thinks=False)          # a template without thinking
UNKNOWN = ModelThinking()                                         # a plugin / device: nothing known


def s(model, thinking=None, kwargs=None, top=MISSING, default=False):
    return settle(thinking, kwargs, top, default=default, model=model)


# -- the defaults stay as they were -------------------------------------------------------------------------------

def test_nothing_asked_means_thinking_off_in_the_models_own_words():
    assert s(GLIMMER).kwargs == {"enable_thinking": False, "reasoning_effort": "low"} and not s(GLIMMER).notices
    assert s(INKLING).kwargs == {"enable_thinking": False, "reasoning_effort": "none"}
    assert s(QWEN).kwargs == {"enable_thinking": False} and not s(QWEN).notices
    assert s(UNKNOWN, default=None).kwargs is None                # other model servers get nothing unasked


def test_a_valid_level_passes_as_it_is_and_reaches_the_template():
    r = s(GLIMMER, top="high")
    assert r.kwargs["reasoning_effort"] == "high" and r.top_effort == "high" and not r.notices
    r = s(GLIMMER, kwargs={"reasoning_effort": "medium"})
    assert r.kwargs["reasoning_effort"] == "medium" and r.top_effort is MISSING and not r.notices
    assert s(INKLING, top=0.5).kwargs["reasoning_effort"] == 0.5           # Inkling also takes a number


def test_a_level_only_at_the_top_never_meets_a_contrary_default():
    """Before: top-level reasoning_effort "high" plus the gateway's own chat_template_kwargs "low" for thinking off."""
    r = s(GLIMMER, top="high")
    assert r.kwargs["reasoning_effort"] == "high"


# -- corrected, with a notice -------------------------------------------------------------------------------------

def test_none_or_off_on_a_model_without_it_becomes_its_lowest_level():
    for word in ("none", "off", "minimal", "disabled", "NONE "):
        r = s(GLIMMER, top=word)
        assert r.kwargs["reasoning_effort"] == "low" and r.top_effort == "low", word
        assert "low" in r.notices[0] and "lowest" in r.notices[0]
    r = s(GLIMMER, top=False)
    assert r.kwargs["reasoning_effort"] == "low" and r.notices


def test_max_on_a_model_without_it_becomes_its_highest_level():
    r = s(GLIMMER, kwargs={"reasoning_effort": "max"})
    assert r.kwargs["reasoning_effort"] == "xhigh" and "xhigh" in r.notices[0]
    assert s(INKLING, top="max").kwargs["reasoning_effort"] == "max"        # Inkling has its own max


def test_case_and_spaces_are_forgiven_silently():
    r = s(GLIMMER, top=" High")
    assert r.kwargs["reasoning_effort"] == "high" and r.top_effort == "high" and not r.notices


def test_two_different_levels_the_one_in_chat_template_kwargs_wins():
    r = s(GLIMMER, kwargs={"reasoning_effort": "medium"}, top="high")
    assert r.kwargs["reasoning_effort"] == "medium" and r.top_effort == "medium"
    assert "medium" in r.notices[0] and "high" in r.notices[0]


def test_enable_thinking_as_a_string_is_read_as_the_boolean_it_names():
    r = s(QWEN, kwargs={"enable_thinking": "false"})
    assert r.kwargs == {"enable_thinking": False} and "boolean" in r.notices[0]
    assert s(QWEN, kwargs={"enable_thinking": "True"}).kwargs == {"enable_thinking": True}


def test_thinking_off_and_a_level_together_the_level_wins_and_that_is_said():
    r = s(GLIMMER, thinking=False, top="high")
    assert r.kwargs["reasoning_effort"] == "high" and "high" in r.notices[0]
    assert not s(GLIMMER, thinking=False, top="low").notices           # no contradiction: low is its off


def test_a_level_for_a_model_that_ignores_it_is_named():
    r = s(QWEN, top="low")
    assert "enable_thinking" in r.notices[0] or "thinking" in r.notices[0]
    assert r.top_effort == "low" and "reasoning_effort" not in (r.kwargs or {})   # left as it was, harmless


def test_thinking_on_for_a_model_that_cannot_think_is_named():
    r = s(PLAIN, thinking=True)
    assert r.notices and "think" in r.notices[0]


# -- refused: the meaning isn't clear -----------------------------------------------------------------------------

def test_an_unknown_level_is_refused_with_the_levels_the_model_takes():
    with pytest.raises(ThinkingRefused) as e:
        s(GLIMMER, top="turbo")
    assert "low, medium, high, xhigh" in str(e.value)


def test_a_number_for_a_model_that_takes_words_only_is_refused():
    with pytest.raises(ThinkingRefused) as e:
        s(GLIMMER, top=0.2)
    assert "low, medium, high, xhigh" in str(e.value)
    with pytest.raises(ThinkingRefused):
        s(INKLING, top=1.5)                                              # outside Inkling's 0.0..0.99


def test_enable_thinking_that_names_no_boolean_is_refused():
    with pytest.raises(ThinkingRefused):
        s(QWEN, kwargs={"enable_thinking": "maybe"})


# -- nothing known: nothing changed -------------------------------------------------------------------------------

def test_a_model_whose_levels_are_unknown_gets_the_callers_level_untouched():
    r = s(UNKNOWN, top="turbo", default=None)
    assert r.top_effort == "turbo" and r.kwargs is None and not r.notices


# -- what the template says about itself --------------------------------------------------------------------------

GLIMMER_TEMPLATE = ("{%- set reasoning_effort = reasoning_effort | default('xhigh', true) -%}"
                    "{%- set reasoning_effort_map = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512} -%}"
                    "{%- if not (reasoning_effort is string and reasoning_effort in reasoning_effort_map) -%}")
INKLING_TEMPLATE = ('{%- set effort_map = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, '
                    '"xhigh": 0.99, "max": 0.99} -%}{%- set role_token = {"user": "<|message_user|>"} -%}'
                    '{%- set eff = reasoning_effort if reasoning_effort is defined else 0.9 -%}'
                    '{%- set num = eff | float -%}{%- if enable_thinking %}')
GPT_OSS_TEMPLATE = '{%- if reasoning_effort is not defined %}{%- set reasoning_effort = "medium" %}{% endif %}'


def _from(template):
    from backend.llm_catalog import traits
    return model_thinking(traits({"tokenizer.chat_template": template}, "m.gguf"))


def test_the_levels_are_read_from_the_templates_effort_map_in_its_order():
    g = _from(GLIMMER_TEMPLATE)
    assert g.levels == ("low", "medium", "high", "xhigh") and not g.numeric and g.reads_effort
    assert g.effort_off == "low" and g.thinks
    i = _from(INKLING_TEMPLATE)
    assert i.levels == ("none", "minimal", "low", "medium", "high", "xhigh", "max") and i.numeric
    o = _from(GPT_OSS_TEMPLATE)
    assert o.levels == () and o.reads_effort                          # reads it, takes anything: nothing checked
    q = _from("{% if enable_thinking %}<think>{% endif %}")
    assert q.levels == () and not q.reads_effort and q.thinks
    assert model_thinking(None) == UNKNOWN                            # no traits (plugin, device): nothing known


# -- told before the first call: the model catalog (/v1/llm/models, field "reasoning") ----------------------------

def test_the_catalog_says_per_model_how_thinking_is_steered():
    from backend.thinking_rules import describe
    g = describe(GLIMMER)
    assert g["switch"] == "reasoning_effort" and g["levels"] == ["low", "medium", "high", "xhigh"]
    assert g["off"] == "low" and g["can_turn_off"] is False and "low" in g["note"]
    i = describe(INKLING)
    assert i["off"] == "none" and i["can_turn_off"] is True and i["numbers"] is True
    assert describe(QWEN) == {"switch": "enable_thinking", "can_turn_off": True}
    assert describe(PLAIN)["switch"] is None
    assert describe(UNKNOWN) is None
    o = describe(ModelThinking(reads_effort=True, thinks=True))       # gpt-oss: reads it, levels unknown
    assert o["switch"] == "reasoning_effort" and o["levels"] is None


# -- both switches (Qwen3.8, 2026-12-19): enable_thinking turns it off; with thinking on, reasoning_effort
#    xhigh (default) | medium | low, "high" read as xhigh, anything else a template error ---------------------------

QWEN38_TEMPLATE = ("{%- if enable_thinking is undefined or enable_thinking is true %}"
                   "{%- set resolved_reasoning_effort = reasoning_effort|default('xhigh') %}"
                   "{%- if resolved_reasoning_effort == 'high' %}{%- set resolved_reasoning_effort = 'xhigh' %}{% endif %}"
                   "{%- if resolved_reasoning_effort not in ('xhigh', 'medium', 'low') %}"
                   "{{- raise_exception('Unexpected reasoning effort') }}{% endif %}{% endif %}")
QWEN38 = ModelThinking(levels=("low", "medium", "high", "xhigh"), reads_effort=True, thinks=True, enable_switch=True)


def test_levels_listed_as_a_tuple_and_compared_are_read_too_in_the_scales_order():
    q = _from(QWEN38_TEMPLATE)
    assert q.levels == ("low", "medium", "high", "xhigh") and q.enable_switch and q.effort_off is None


def test_with_an_off_switch_none_means_thinking_off_not_the_lowest_level():
    r = s(QWEN38, top="none")
    assert r.kwargs == {"enable_thinking": False} and r.top_effort is DROP
    assert "enable_thinking" in r.notices[0]
    assert not s(QWEN38, kwargs={"enable_thinking": False}).notices
    r = s(QWEN38, kwargs={"reasoning_effort": "off"})
    assert r.kwargs == {"enable_thinking": False}


def test_with_an_off_switch_a_level_asks_for_thinking_as_responses_effort_does():
    r = s(QWEN38, top="medium")                       # a level is asking for thinking (Responses: effort != none)
    assert r.kwargs == {"enable_thinking": True, "reasoning_effort": "medium"} and not r.notices
    r = s(QWEN38, thinking=True, top="medium")
    assert r.kwargs == {"enable_thinking": True, "reasoning_effort": "medium"} and not r.notices
    with pytest.raises(ThinkingRefused):
        s(QWEN38, thinking=True, top="turbo")


def test_with_an_off_switch_thinking_off_said_outright_wins_over_a_level():
    r = s(QWEN38, thinking=False, top="medium")
    assert r.kwargs == {"enable_thinking": False} and r.top_effort is DROP and "medium" in r.notices[0]
    r = s(QWEN38, kwargs={"enable_thinking": False, "reasoning_effort": "low"})
    assert r.kwargs == {"enable_thinking": False} and r.notices


# Qwen4 (2026-12-19): xhigh|high|low|off; enable_thinking=false with a level other than off is a template error, and
# so is enable_thinking=true with off -- before, a call with only reasoning_effort "high" failed that way.
QWEN4_TEMPLATE = ("{%- set reasoning_effort = reasoning_effort | default(none) -%}"
                  "{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}"
                  "{%- if enable_thinking is false and reasoning_effort != 'off' -%}")
QWEN4 = ModelThinking(levels=("off", "low", "high", "xhigh"), reads_effort=True, thinks=True, enable_switch=True)


def test_qwen4s_off_level_is_read_and_kept_in_step_with_enable_thinking():
    q = _from(QWEN4_TEMPLATE)
    assert q.levels == ("off", "low", "high", "xhigh") and q.enable_switch
    r = s(QWEN4, top="high")
    assert r.kwargs == {"enable_thinking": True, "reasoning_effort": "high"}       # no "false with high" error
    r = s(QWEN4, top="none")
    assert r.kwargs == {"enable_thinking": False, "reasoning_effort": "off"} and r.top_effort == "off"
    r = s(QWEN4, thinking=True, top="off")
    assert r.kwargs == {"enable_thinking": False, "reasoning_effort": "off"} and r.notices
    assert s(QWEN4).kwargs == {"enable_thinking": False}                           # the default as before


def test_a_scale_word_the_model_lacks_takes_the_nearest_level_upwards():
    cap = ModelThinking(levels=("low", "medium", "xhigh"), reads_effort=True, thinks=True, enable_switch=True)
    r = s(cap, top="high")
    assert r.kwargs["reasoning_effort"] == "xhigh" and "xhigh" in r.notices[0]
    r = s(QWEN4, top="medium")
    assert r.kwargs["reasoning_effort"] == "high" and r.notices


def test_the_catalog_names_both_switches():
    from backend.thinking_rules import describe
    d = describe(QWEN38)
    assert d["switch"] == "enable_thinking" and d["can_turn_off"] is True
    assert d["levels"] == ["low", "medium", "high", "xhigh"] and "thinking on" in d["note"]


def test_an_explicit_enable_thinking_wins_over_the_gateways_thinking_flag():
    """docs/contracts/v1.md: an explicit chat_template_kwargs.enable_thinking wins."""
    assert s(QWEN, thinking=True, kwargs={"enable_thinking": False}).kwargs == {"enable_thinking": False}
    assert s(QWEN, thinking=False, kwargs={"enable_thinking": True}).kwargs == {"enable_thinking": True}
