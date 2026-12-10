"""backend/llm_adapters.py -- LoRA adapters for language models, picked per request (2026-12-03: harness-hub's adapters
for Qwen3.8-27B, trained inside pi / OpenCode / Hermes Agent). Rules under test:
- a model name `<model>+<adapter>` picks an adapter; only when `<model>+<adapter>` isn't itself a model file;
- an adapter belongs to a model when its base (general.base_model.0.*, else basename + size label) names the model
  itself -- not a fine-tune of the same base (ThinkingCap has the same shapes, but an adapter trained on the base often
  works badly on it): that one is skipped with a warning, never loaded silently;
- the shapes (architecture, layers, width) must fit in any case; an adapter that names no base at all is offered on
  shapes alone, with a warning;
- names come from the file: lower case, base prefix, -lora/-adapter and the precision cut off; two adapters with one
  name for a model: the first (by path) wins, the other is named in a warning;
- per request every loaded adapter gets a scale: 1 for the chosen one, 0 for the rest."""
import pytest

from backend import llm_adapters as A

BASE_META = {"general.architecture": "qwen35", "general.name": "Qwen3.8-27B", "general.basename": "Qwen3.8-27B",
             "general.size_label": "27B", "general.base_model.count": 1, "general.base_model.0.name": "Qwen3.8 27B",
             "general.base_model.0.organization": "Qwen",
             "general.base_model.0.repo_url": "https://huggingface.co/Qwen/Qwen3.8-27B",
             "qwen35.block_count": 65, "qwen35.embedding_length": 5120}
TUNE_META = {**BASE_META, "general.name": "ThinkingCap Qwen3.8 27B", "general.basename": "ThinkingCap-Qwen3.8"}
OTHER_META = {**BASE_META, "general.name": "Qwen3.8-9B", "general.basename": "Qwen3.8-9B",
              "general.base_model.0.name": "Qwen3.8 9B", "qwen35.embedding_length": 4096, "qwen35.block_count": 40}

ADAPTER_META = {"general.architecture": "qwen35", "general.type": "adapter", "adapter.type": "lora",
                "general.name": "Qwen3.8 27B Super Adapter", "general.basename": "Qwen3.8", "general.size_label": "27B"}
SHAPES = {"max_block": 63, "in_dims": {5120, 17408, 6144}}


def adapter(path="/l/Qwen3.8-27B-super-adapter-lora-F16.gguf", meta=None, shapes=None):
    return A.Adapter.from_header(path, meta or ADAPTER_META, shapes or SHAPES)


class TestModelName:
    def test_plus_splits_model_and_adapter(self):
        assert A.split_model_name("Qwen3.8-27B-UD-Q4_K_XL.gguf+super", lambda n: False) == \
            ("Qwen3.8-27B-UD-Q4_K_XL.gguf", "super")

    def test_no_plus(self):
        assert A.split_model_name("gemma.gguf", lambda n: False) == ("gemma.gguf", None)

    def test_a_file_with_a_plus_in_its_name_stays_a_model(self):
        assert A.split_model_name("odd+name.gguf", lambda n: n == "odd+name.gguf") == ("odd+name.gguf", None)

    @pytest.mark.parametrize("bad", ["m+", "+super", "m+Super!", "m+" + "a" * 50, "m+../x"])
    def test_bad_adapter_names_are_refused(self, bad):
        with pytest.raises(ValueError):
            A.split_model_name(bad, lambda n: False)

    def test_adapter_name_is_case_insensitive(self):
        assert A.split_model_name("m.gguf+Super", lambda n: False) == ("m.gguf", "super")


class TestNames:
    @pytest.mark.parametrize("file,name", [
        ("Qwen3.8-27B-super-adapter-lora-F16.gguf", "super"),
        ("Qwen3.8-27B-pi-lora-F16.gguf", "pi"),
        ("Qwen3.8-27B-think-pi-adapted-lora-F16.gguf", "think-pi"),
        ("Qwen3.8-27B-opencode-lora-BF16.gguf", "opencode"),
        ("my-style.gguf", "my-style"),
        ("gemma-4-12B-hermes-lora-F16.gguf", "hermes"),
        ("Inkling-2-Mini-pi-lora-F16.gguf", "inkling-2-mini-pi"),     # no size in the name: kept whole
        ("Qwen3.5-9B-pi-codemode-lora-F16.gguf", "pi-codemode"),
    ])
    def test_name_from_file(self, file, name):
        assert adapter(path=f"/l/{file}").name == name


class TestFit:
    def test_the_base_model_gets_its_adapter(self):
        assert A.fit(adapter(), BASE_META) == ("base", None)

    def test_a_fine_tune_of_the_same_base_is_skipped_with_a_reason(self):
        status, why = A.fit(adapter(), TUNE_META)
        assert status == "finetune" and "ThinkingCap" in why

    def test_another_size_does_not_fit(self):
        assert A.fit(adapter(), OTHER_META)[0] == "other"

    def test_base_model_keys_in_the_adapter_win_over_basename(self):
        meta = {**ADAPTER_META, "general.basename": "Something", "general.base_model.count": 1,
                "general.base_model.0.name": "Qwen3.8 27B"}
        assert A.fit(adapter(meta=meta), BASE_META)[0] == "base"

    def test_an_adapter_naming_no_base_is_offered_on_shapes_with_a_warning(self):
        meta = {k: v for k, v in ADAPTER_META.items() if k not in ("general.basename", "general.size_label",
                                                                   "general.name")}
        status, why = A.fit(adapter(meta=meta), BASE_META)
        assert status == "shapes" and why

    @pytest.mark.parametrize("shapes", [{"max_block": 70, "in_dims": {5120}}, {"max_block": 10, "in_dims": {4096}}])
    def test_wrong_shapes_never_fit(self, shapes):
        assert A.fit(adapter(shapes=shapes), BASE_META)[0] == "shape-mismatch"

    def test_wrong_architecture(self):
        assert A.fit(adapter(meta={**ADAPTER_META, "general.architecture": "gemma4"}), BASE_META)[0] == "other"

    def test_a_model_without_base_model_keys_is_its_own_base(self):
        meta = {k: v for k, v in BASE_META.items() if not k.startswith("general.base_model")}
        assert A.fit(adapter(), meta)[0] == "base"


class TestOffer:
    def test_offer_picks_fitting_adapters_and_warns_about_the_rest(self):
        ads = [adapter(), adapter(path="/l/Qwen3.8-27B-pi-lora-F16.gguf"),
               adapter(path="/l/x/Qwen3.8-27B-pi-lora-F16.gguf"),
               adapter(path="/l/gemma-style.gguf", meta={**ADAPTER_META, "general.architecture": "gemma4"})]
        offered, warnings = A.offer(ads, BASE_META)
        assert [a.name for a in offered] == ["pi", "super"]                 # sorted by name: stable ids
        assert offered[0].path == "/l/Qwen3.8-27B-pi-lora-F16.gguf"           # first path wins
        assert any("pi" in w and "/l/x/" in w for w in warnings)
        assert not any("gemma" in w for w in warnings)                         # other models' adapters: no noise

    def test_fine_tune_gets_warnings_not_adapters(self):
        offered, warnings = A.offer([adapter()], TUNE_META)
        assert offered == [] and len(warnings) == 1 and "super" in warnings[0]


class TestScales:
    def test_chosen_is_one_rest_zero(self):
        assert A.lora_field(["pi", "super"], "super") == [{"id": 0, "scale": 0.0}, {"id": 1, "scale": 1.0}]

    def test_no_adapter_is_all_zero(self):
        """llama.cpp b12818: --lora-init-without-apply leaves the default scale at 1.0 for requests without `lora`
        (found 2026-12-03: the 'base' answers had the adapter on) -- so the base is always sent explicitly."""
        assert A.lora_field(["pi", "super"], None) == [{"id": 0, "scale": 0.0}, {"id": 1, "scale": 0.0}]
        assert A.lora_field([], None) is None

    def test_unknown_adapter(self):
        with pytest.raises(KeyError):
            A.lora_field(["pi"], "super")


def test_catalog_rows_carry_adapters_and_warnings():
    from backend.llm_catalog import build_catalog
    local = [{"name": "Qwen3.8-27B-UD-Q4_K_XL.gguf", "traits": {"kind": "chat"}, "adapters": ["pi", "super"],
              "adapter_warnings": []},
             {"name": "ThinkingCap-Qwen3.8-27B-Q4_K_M.gguf", "traits": {"kind": "chat"}, "adapters": [],
              "adapter_warnings": ["super ... a fine-tune of it -- not loaded"]},
             {"name": "gemma.gguf", "traits": {"kind": "chat"}}]
    rows = {r["id"]: r for r in build_catalog(local, {}, [])["models"]}
    assert rows["Qwen3.8-27B-UD-Q4_K_XL.gguf"]["adapters"] == [
        {"name": "pi", "id": "Qwen3.8-27B-UD-Q4_K_XL.gguf+pi"}, {"name": "super", "id": "Qwen3.8-27B-UD-Q4_K_XL.gguf+super"}]
    assert "adapters" not in rows["ThinkingCap-Qwen3.8-27B-Q4_K_M.gguf"]
    assert rows["ThinkingCap-Qwen3.8-27B-Q4_K_M.gguf"]["adapter_warnings"]
    assert "adapters" not in rows["gemma.gguf"] and "adapter_warnings" not in rows["gemma.gguf"]


def test_an_adapter_converted_with_base_model_id_names_its_base_in_general_name():
    """llama.cpp's convert_lora_to_gguf.py --base-model-id writes only general.name = '<org>/<model>'."""
    meta = {"general.architecture": "gemma4", "general.type": "adapter", "adapter.type": "lora",
            "general.name": "google/gemma-4-12B-it"}
    a = A.Adapter.from_header("/l/gemma-4-12B-hermes-lora-F16.gguf", meta, {"max_block": 47, "in_dims": {3840}})
    model = {"general.architecture": "gemma4", "general.name": "Gemma-4-12B-It", "general.base_model.count": 1,
             "general.base_model.0.name": "Gemma 4 12b It", "gemma4.block_count": 48, "gemma4.embedding_length": 3840}
    assert a.base == "gemma 4 12b it" and a.name == "hermes"
    assert A.fit(a, model) == ("base", None)
    qat = {"general.architecture": "gemma4", "general.name": "12B_qat_it_dequant_safetensors",
           "gemma4.block_count": 48, "gemma4.embedding_length": 3840}
    assert A.fit(a, qat)[0] == "other"                  # another checkpoint (QAT): not silently given the adapter


def test_model_headers_are_read_once_per_file_state(tmp_path, monkeypatch):
    """2026-12-03: /v1/llm/models took 5-7 s -- offers_for read every Qwen/Gemma model's whole GGUF header (tokenizer
    lists included) on every call. Now only the fields the fit needs, cached by (mtime, size)."""
    import os
    reads = []
    model = tmp_path / "Qwen3.8-27B-UD-Q4_K_XL.gguf"
    model.write_bytes(b"GGUF")

    def header(path):
        reads.append(path)
        return {"metadata": {**BASE_META, "tokenizer.ggml.tokens": ["x"] * 1000}}
    monkeypatch.setattr("backend.response_processing.read_gguf_header", header)
    monkeypatch.setattr(A, "scan", lambda dirs: [adapter()])
    A._meta_cache.clear()
    for _ in range(3):
        out = A.offers_for([(str(model), "qwen35")], ["/l"])
        assert [a.name for a in out[str(model)][0]] == ["super"]
    assert len(reads) == 1
    assert "tokenizer.ggml.tokens" not in A._meta_cache[str(model)][1]       # only what the fit reads is kept
    os.utime(model, (1, 1))                                                    # the file changed: read again
    A.offers_for([(str(model), "qwen35")], ["/l"])
    assert len(reads) == 2


def test_several_adapters_go_to_llama_server_as_one_comma_list():
    """llama.cpp b13004: a repeated --lora keeps only the last one ("use comma-separated values instead"). With the
    Hermes and the super adapter for Qwen3.8 only super was loaded, and the request's lora id 0 meant super
    (2026-12-10). One --lora with a comma list works in b12818 and b13004."""
    from types import SimpleNamespace as A
    from backend.llm_adapters import lora_flags
    a, b = A(path="/l/hermes.gguf", name="hermes"), A(path="/l/super.gguf", name="super")
    assert lora_flags([a, b]) == ["--lora", "/l/hermes.gguf,/l/super.gguf", "--lora-init-without-apply"]
    assert lora_flags([]) == []
    with pytest.raises(ValueError):
        lora_flags([A(path="/l/a,b.gguf", name="x")])     # would split into two paths


def test_a_load_brings_only_the_adapter_the_request_names():
    """Owner 2026-12-10: all fitting adapters with the model didn't fit -- Qwen3.8-27B Q4 at 64k context plus the
    Hermes (0.3 GB) and super (1 GB) adapters ran the RTX 3090 out of memory, llama-server crashed on every load.
    Now a load brings the named adapter only (none for a plain request); another adapter later means a reload."""
    from types import SimpleNamespace as A
    from backend.llm_adapters import to_load
    h, s = A(path="/l/h.gguf", name="hermes"), A(path="/l/s.gguf", name="super")
    assert to_load([h, s], "hermes") == [h]
    assert to_load([h, s], "super") == [s]
    assert to_load([h, s], None) == []
