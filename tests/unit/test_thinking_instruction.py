"""gateway._inject_thinking_instruction (an explicit `thinking: true|false` adds a line to the system prompt).
Bug 2026-12-03: a system message whose content is a list of parts got the line with `+=` -- a list plus a string
adds every character as its own element, and llama-server refused the request (unsupported content[].type)."""
import pytest

from backend.routers.gateway import _inject_thinking_instruction as inject


def test_string_system_prompt_gets_the_line():
    out = inject([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}], False)
    assert out[0]["content"].startswith("Be brief.\n") and "Do NOT use think tags" in out[0]["content"]


def test_list_system_prompt_gets_one_more_text_part():
    parts = [{"type": "text", "text": "Be brief."}]
    msgs = [{"role": "system", "content": parts}, {"role": "user", "content": "Hi"}]
    out = inject(msgs, True)
    content = out[0]["content"]
    assert isinstance(content, list) and len(content) == 2
    assert content[0] == {"type": "text", "text": "Be brief."}
    assert content[1]["type"] == "text" and "<think>" in content[1]["text"]
    assert all(isinstance(p, dict) and p.get("type") == "text" for p in content)
    assert parts == [{"type": "text", "text": "Be brief."}]          # the caller's message is left alone
    assert msgs[0]["content"] is parts


@pytest.mark.parametrize("content", [None, ""])
def test_empty_system_prompt(content):
    out = inject([{"role": "system", "content": content}], False)
    assert isinstance(out[0]["content"], str) and "Do NOT use think tags" in out[0]["content"]


def test_no_system_prompt_gets_one():
    out = inject([{"role": "user", "content": [{"type": "text", "text": "Hi"}]}], False)
    assert out[0] == {"role": "system", "content": "Do NOT use think tags or output reasoning. Output the answer directly."}


def test_nothing_without_an_explicit_thinking():
    msgs = [{"role": "system", "content": [{"type": "text", "text": "x"}]}]
    assert inject(msgs, None) == msgs


# --- when the line is added at all (2026-12-03, from a harness author): a template that takes enable_thinking or
# reasoning_effort is already switched by chat_template_kwargs; the extra line only changes a carefully built prompt,
# and "write your thinking in <think> tags" can put reasoning into content for models with native reasoning.

from backend.cluster.service import Upstream
from backend.llm_catalog import traits
from backend.routers import gateway


@pytest.mark.parametrize("template,expected", [
    ("{% if enable_thinking %}<think>{% endif %}", True),
    ("{{ reasoning_effort }}", True),
    ("{{ messages }}<think>", False),
    ("", False),
])
def test_thinking_control_trait(template, expected):
    assert traits({"tokenizer.chat_template": template, "general.architecture": "x"}, "m.gguf")["thinking_control"] \
        is expected


@pytest.fixture
def local(monkeypatch):
    def make(control):
        monkeypatch.setitem(gateway.state.managed_processes, 51234, {"model": "/m/x.gguf"})
        monkeypatch.setattr(gateway, "get_model_traits", lambda p: {"thinking_control": control})
        return Upstream(kind="local", base="http://127.0.0.1:51234", port=51234)
    return make


def test_no_line_for_a_template_with_thinking_control(local):
    assert gateway._prompt_line_needed(local(True)) is False


def test_line_for_a_template_without_it(local):
    assert gateway._prompt_line_needed(local(False)) is True


def test_line_for_plugin_servers_and_unknown_devices():
    assert gateway._prompt_line_needed(Upstream(kind="plugin", base="http://127.0.0.1:1")) is True
    assert gateway._prompt_line_needed(Upstream(kind="node", base="http://10.0.0.2:1", label="nope.gguf")) is True



def test_a_device_label_is_looked_up_by_its_model_name(monkeypatch, tmp_path):
    """The device upstream's label is "<file> @ <device>": its traits come from the file name, and no local models
    at all is no error (2026-12-03, CI)."""
    from backend.cluster.service import Upstream
    from backend.routers import gateway
    f = tmp_path / "Qwen.gguf"
    f.write_bytes(b"GGUF")
    seen = []
    monkeypatch.setattr(gateway, "resolve_model_path", lambda n: seen.append(n) or str(f))
    monkeypatch.setattr(gateway, "get_model_traits", lambda p: {"thinking_control": True})
    assert gateway._prompt_line_needed(Upstream(kind="node", base="http://x", label="Qwen.gguf @ Mac")) is False
    assert seen == ["Qwen.gguf"]

    def no_models(n):
        raise gateway.HTTPException(status_code=400, detail="No GGUF models found in configured directories.")
    monkeypatch.setattr(gateway, "resolve_model_path", no_models)
    assert gateway._prompt_line_needed(Upstream(kind="node", base="http://x", label="Qwen.gguf @ Mac")) is True
