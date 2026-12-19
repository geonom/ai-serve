"""How much a model thinks, as asked for by the caller, in the words its template takes (pure; tests
tests/unit/test_thinking_rules.py; owner 2026-12-19: good defaults, and word back when a call asks wrongly).

Templates differ: Qwen/Gemma read `enable_thinking`; Inkling 2 reads `reasoning_effort` from a map
none..max or a number 0.0..0.99; Muse Glimmer 1.5 reads `reasoning_effort` low|medium|high|xhigh only (anything else
is a template error, default xhigh, enable_thinking ignored); gpt-oss reads any string unchecked. A caller can't know
that, so:
- where the meaning is clear the call is corrected and a notice says what was done ("none" on Glimmer -> its lowest
  level; "max" -> its highest; " High" -> "high"; enable_thinking "false" -> false; a level given twice -> the one in
  chat_template_kwargs);
- where it isn't, ThinkingRefused (the gateway's 400) names what the model takes;
- where nothing is known about the model (plugins, devices, a template without an effort map) nothing is changed.
The default stays the gateway's: thinking off unless asked (gateway._thinking_default), said as enable_thinking=false
plus, for an effort template, its lowest level (effort_off)."""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple


class _Missing:
    def __repr__(self) -> str:
        return "MISSING"


MISSING: Any = _Missing()      # the caller sent no top-level reasoning_effort
DROP: Any = type("_Drop", (), {"__repr__": lambda self: "DROP"})()   # take the caller's top-level level out

OFF_WORDS = {"none", "off", "disabled", "disable", "minimal", "false", "no", "0"}
# the effort words in rising order; a word a model lacks takes its nearest level, upwards on a tie
EFFORT_SCALE = ("off", "none", "minimal", "low", "medium", "high", "xhigh", "max")
MAX_WORDS = {"max", "maximum", "highest", "xhigh", "very high"}


class ThinkingRefused(ValueError):
    """The call asks for thinking in a way this model can't take and whose meaning isn't clear."""


@dataclass(frozen=True)
class ModelThinking:
    levels: Tuple[str, ...] = ()       # the template's effort map, in its order; () = none known
    numeric: bool = False              # the template also takes a number (Inkling 2: 0.0..0.99)
    reads_effort: bool = False         # the template reads reasoning_effort at all
    thinks: Optional[bool] = None      # the template can think; None = unknown (plugin, device)
    effort_off: Optional[str] = None   # its level for thinking off (backend/llm_catalog.effort_off)
    enable_switch: bool = False        # enable_thinking turns it off; reasoning_effort counts with thinking on (Qwen3.8)


def model_thinking(traits: Optional[Mapping[str, Any]]) -> ModelThinking:
    if not traits:
        return ModelThinking()
    return ModelThinking(levels=tuple(traits.get("effort_levels") or ()), numeric=bool(traits.get("effort_numeric")),
                         reads_effort=bool(traits.get("reads_effort")), thinks=bool(traits.get("thinking")),
                         effort_off=traits.get("effort_off"), enable_switch=bool(traits.get("reads_enable_thinking")))


@dataclass
class Settled:
    kwargs: Optional[Dict[str, Any]]           # chat_template_kwargs to send (None: send none)
    top_effort: Any = MISSING                  # the top-level reasoning_effort: MISSING leave as sent, DROP take out
    notices: List[str] = field(default_factory=list)


def describe(model: ModelThinking) -> Optional[Dict[str, Any]]:
    """For the model catalog: how a caller steers this model's thinking. None when nothing is known."""
    if model.thinks is None:
        return None
    if not model.thinks:
        return {"switch": None, "can_turn_off": True, "note": "this model does not think"}
    if model.enable_switch:
        d: Dict[str, Any] = {"switch": "enable_thinking", "can_turn_off": True}
        if model.levels:
            d.update(levels=list(model.levels), note="with thinking on, reasoning_effort picks how much")
        return d
    if model.levels:
        off = model.effort_off or model.levels[0]
        return {"switch": "reasoning_effort", "levels": list(model.levels), "numbers": model.numeric,
                "off": off, "can_turn_off": off == "none",
                "note": None if off == "none" else f"thinking can't be switched off; '{off}' is its least"}
    if model.reads_effort:
        return {"switch": "reasoning_effort", "levels": None, "numbers": False, "off": None, "can_turn_off": None,
                "note": "reads reasoning_effort; its levels aren't listed in the template"}
    return {"switch": "enable_thinking", "can_turn_off": True}


def _bool(value: Any, notices: List[str]) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in ("true", "false"):
        b = value.strip().lower() == "true"
        notices.append(f"enable_thinking must be a JSON boolean; read {value!r} as {str(b).lower()}")
        return b
    raise ThinkingRefused(f"enable_thinking must be true or false, not {value!r}")


def _level(value: Any, model: ModelThinking, notices: List[str]) -> Any:
    levels = model.levels
    names = ", ".join(levels)
    lowest = model.effort_off or levels[0]
    if isinstance(value, bool):
        if not value:
            notices.append(f"reasoning_effort false: used '{lowest}', this model's lowest level")
            return lowest
        raise ThinkingRefused(f"reasoning_effort true is not a level; this model takes one of: {names}")
    if isinstance(value, (int, float)):
        if model.numeric and 0.0 <= value <= 0.99:
            return value
        extra = " or a number from 0.0 to 0.99" if model.numeric else ""
        raise ThinkingRefused(f"reasoning_effort {value!r} doesn't fit this model; it takes one of: {names}{extra}")
    if not isinstance(value, str):
        raise ThinkingRefused(f"reasoning_effort must be one of: {names}")
    key = value.strip().lower()
    if key in levels:
        return key
    if key in OFF_WORDS:
        notices.append(f"this model has no reasoning_effort {value.strip()!r}; used '{lowest}', its lowest level")
        return lowest
    if key in MAX_WORDS - set(EFFORT_SCALE):
        notices.append(f"this model has no reasoning_effort {value.strip()!r}; used '{levels[-1]}', its highest level")
        return levels[-1]
    on_scale = [lv for lv in levels if lv in EFFORT_SCALE and lv not in OFF_WORDS]
    if key in EFFORT_SCALE and on_scale:
        i = EFFORT_SCALE.index(key)
        near = min(on_scale, key=lambda lv: (abs(EFFORT_SCALE.index(lv) - i), -EFFORT_SCALE.index(lv)))
        notices.append(f"this model has no reasoning_effort {value.strip()!r}; used '{near}', its nearest level "
                       f"(levels: {names})")
        return near
    extra = " or a number from 0.0 to 0.99" if model.numeric else ""
    raise ThinkingRefused(f"reasoning_effort {value!r} is not a level of this model; it takes one of: {names}{extra}")


def _is_off(value: Any) -> bool:
    return value is False or (isinstance(value, str) and value.strip().lower() in OFF_WORDS)


def settle(thinking: Optional[bool], kwargs: Optional[Mapping[str, Any]], top_effort: Any = MISSING, *,
           default: Optional[bool], model: ModelThinking) -> Settled:
    """`thinking`: the gateway's own flag; `kwargs`: the caller's chat_template_kwargs; `top_effort`: the caller's
    top-level reasoning_effort (/v1/responses: reasoning.effort); `default`: gateway._thinking_default.

    Order: enable_thinking read as a boolean; the level checked against the model's (given twice: the one in
    chat_template_kwargs); then thinking on/off settled -- the caller's thinking / enable_thinking said outright wins,
    else a level asks for thinking (as Responses' effort does), else the gateway's default; for a model switched by
    enable_thinking (Qwen3.8, Qwen4) the level is kept in step with it (off -> its "off" level or none at all)."""
    notices: List[str] = []
    out: Dict[str, Any] = dict(kwargs) if kwargs else {}
    if "enable_thinking" in out:
        out["enable_thinking"] = _bool(out["enable_thinking"], notices)
    # on/off said outright; an explicit enable_thinking wins over the gateway flag (docs/contracts/v1.md)
    said = out["enable_thinking"] if "enable_thinking" in out else thinking

    inner = out.get("reasoning_effort", MISSING)
    effort = inner if inner is not MISSING else top_effort
    if effort is not MISSING and model.levels:
        if model.enable_switch and _is_off(effort) and not (isinstance(effort, str)
                                                            and effort.strip().lower() in model.levels):
            effort = "off" if "off" in model.levels else None              # said by enable_thinking false
            if said is not False:
                notices.append(f"reasoning_effort {(inner if inner is not MISSING else top_effort)!r}: this model "
                               f"is switched off by enable_thinking; sent enable_thinking false")
            said = False
        elif inner is not MISSING and top_effort is not MISSING:
            a, b = _level(top_effort, model, []), _level(inner, model, notices)
            if a != b:
                notices.append(f"reasoning_effort given twice ({top_effort!r} at the top, {inner!r} in "
                               f"chat_template_kwargs); used {b!r}")
            effort = b
        else:
            effort = _level(effort, model, notices)
        if model.enable_switch and effort is not None:
            if effort == "off":
                if said is True:
                    notices.append("reasoning_effort 'off' with thinking on: sent thinking off")
                said = False
            elif said is False:
                notices.append(f"thinking off said outright; reasoning_effort {effort!r} left out "
                               f"(it counts only with thinking on)")
                effort = None
            elif said is None:
                said = True                                            # a level asks for thinking
        elif not model.enable_switch and said is False and effort != (model.effort_off or model.levels[0]):
            notices.append(f"thinking off and reasoning_effort {effort!r} both given; reasoning_effort wins")
        if effort is None:
            out.pop("reasoning_effort", None)
            top_effort = DROP if top_effort is not MISSING else MISSING
        else:
            out["reasoning_effort"] = effort                       # reaches the template however it was sent
            if top_effort is not MISSING:
                top_effort = effort
    elif effort is not MISSING and model.thinks is not None and not model.reads_effort:
        notices.append("this model's template ignores reasoning_effort; use thinking: true/false "
                       "(chat_template_kwargs.enable_thinking)")

    if said is True and model.thinks is False:
        notices.append("this model does not think; thinking: true has no effect")

    final = said if said is not None else default
    if final is not None:
        out["enable_thinking"] = final
    if (model.effort_off and out.get("enable_thinking") is False and effort is MISSING
            and "reasoning_effort" not in out):
        out["reasoning_effort"] = model.effort_off
    return Settled(kwargs=out or None, top_effort=top_effort, notices=notices)
