"""How much VRAM a context needs beside the weights: from the model's header, checked against what was measured
on this machine on 2026-12-05 (contexts of 1.7k to 129k tokens, each loaded on its own)."""
from backend.response_processing import _kv_steps_mb, estimate_kv_overhead_mb, kv_mb_per_1k_tokens

# architecture fields as the files carry them, the context, and the GB measured beside the weights
MEASURED = [
    ({"general.architecture": "gemma4"}, 129200, 3.2),                                        # gemma-4-E4B
    ({"general.architecture": "gemma4"}, 129200, 3.9),                                        # gemma-4-12b
    ({"general.architecture": "gemma4"}, 31200, 1.4),                                         # gemma-4-26B
    ({"general.architecture": "qwen35"}, 129200, 5.9),                                        # Qwen3.5-4B
    ({"general.architecture": "qwen4exp"}, 129200, 5.7),                                      # Qwen4-35B-A3B
    ({"general.architecture": "llama", "llama.block_count": 42, "llama.embedding_length": 2048,
      "llama.attention.head_count": 16, "llama.attention.head_count_kv": 2,
      "llama.attention.key_length": 128, "llama.attention.value_length": 128}, 129200, 5.4),  # MiniCPM5-2B
    ({"general.architecture": "qwen3", "qwen3.block_count": 28, "qwen3.embedding_length": 1024,
      "qwen3.attention.head_count": 16, "qwen3.attention.head_count_kv": 8,
      "qwen3.attention.key_length": 128, "qwen3.attention.value_length": 128}, 31200, 3.7),   # Qwen3-0.6B
]


def test_the_estimate_covers_what_was_measured_without_asking_for_far_more():
    for meta, ctx, measured_gb in MEASURED:
        gb = (1024 + kv_mb_per_1k_tokens(meta) * ctx / 1000) / 1024
        assert measured_gb <= gb <= measured_gb + 2.5, (meta["general.architecture"], ctx, gb)


def test_long_contexts_are_no_longer_refused_for_three_times_their_need():
    meta, ctx, measured_gb = MEASURED[0]
    assert _kv_steps_mb(ctx) / 1024 > 3 * measured_gb                  # what the steps asked for
    assert (1024 + kv_mb_per_1k_tokens(meta) * ctx / 1000) / 1024 < 2 * measured_gb


def test_a_plain_transformer_follows_the_formula_and_per_layer_heads_are_read():
    plain = MEASURED[5][0]
    assert 40 < kv_mb_per_1k_tokens(plain) < 43                         # 42 layers x 256 x 2 heads x 2 bytes
    cut = dict(plain, **{"llama.attention.head_count_kv": {"_type": "array", "length": 42, "preview": [2, 2, 4]}})
    assert kv_mb_per_1k_tokens(cut) > kv_mb_per_1k_tokens(plain)        # the cut-short array is repeated
    assert kv_mb_per_1k_tokens({"general.architecture": "new"}) is None


def test_without_a_readable_file_the_steps_by_context_size_stay(tmp_path):
    assert estimate_kv_overhead_mb(4096) == 1024 and estimate_kv_overhead_mb(100000) == 14336
    broken = tmp_path / "x.gguf"
    broken.write_bytes(b"not a model")
    assert estimate_kv_overhead_mb(100000, str(broken)) == 14336
    assert estimate_kv_overhead_mb(100000, str(tmp_path / "missing.gguf")) == 14336


# Muse Glimmer 1.5 (2026-12-19): 52 layers, 2 KV heads x 128; only every fourth layer holds the whole context, the
# other three a sliding window of 2048 tokens (header: attention.sliding_window + a per-layer bool pattern, True =
# windowed). Counted as if all 52 held 97k tokens, a load asked for ~6 GB of context and -- with its drafter and
# picture part now counted too -- 24.7 GB, refused on a 24 GB card where it ran in 20.7 GB.
GLIMMER = {"general.architecture": "muse-glimmer", "muse-glimmer.block_count": 52,
           "muse-glimmer.embedding_length": 6656, "muse-glimmer.attention.head_count": 32,
           "muse-glimmer.attention.head_count_kv": 2, "muse-glimmer.attention.key_length": 128,
           "muse-glimmer.attention.value_length": 128, "muse-glimmer.attention.sliding_window": 2048,
           "muse-glimmer.attention.sliding_window_pattern": {"_type": "array", "length": 52,
                                                              "preview": [True, True, True, False] * 2 + [True, True]}}


def test_windowed_layers_hold_only_their_window(monkeypatch):
    from backend import response_processing as rp
    monkeypatch.setattr(rp, "read_gguf_header", lambda path, full_keys=(): {"metadata": dict(GLIMMER)})
    est = rp.estimate_kv_overhead_mb(97536, "glimmer.gguf")
    full_only = 13 * (128 + 128) * 2 * 2 * 97536 / (1024 * 1024)     # 13 full layers over the whole context
    assert full_only < est < full_only + 2500                       # + base and the windows, not 52 full layers
    assert est < rp.estimate_kv_overhead_mb(97536, None)             # far under the steps for unknown models
    # what it ran in, measured: 20.7 GB at 32k with model 14960 MB + drafter 1797 + picture part 1960 (MiB)
    assert 14960 + 1797 + 1960 + rp.estimate_kv_overhead_mb(32768, "glimmer.gguf") >= 20700 - 1500
    assert 14960 + 1797 + 1960 + est <= 23456                         # 97k fits the card's free 23.4 GB again


def test_a_header_without_a_window_pattern_counts_every_layer_as_before(monkeypatch):
    from backend import response_processing as rp
    meta = {k: v for k, v in GLIMMER.items() if "sliding" not in k}
    monkeypatch.setattr(rp, "read_gguf_header", lambda path, full_keys=(): {"metadata": dict(meta)})
    assert rp.estimate_kv_overhead_mb(97536, "x.gguf") == int(rp._KV_BASE_MB + rp.kv_mb_per_1k_tokens(meta) * 97.536)


def test_a_measured_figure_is_not_cut_again_for_its_windows(monkeypatch):
    """Gemma 4's figure was measured with its sliding windows in it; its header has a window pattern too."""
    from backend import response_processing as rp
    meta = {"general.architecture": "gemma4", "gemma4.block_count": 30, "gemma4.attention.sliding_window": 512,
            "gemma4.attention.sliding_window_pattern": [True] * 25 + [False] * 5}
    monkeypatch.setattr(rp, "read_gguf_header", lambda path, full_keys=(): {"metadata": dict(meta)})
    assert rp.estimate_kv_overhead_mb(65536, "g.gguf") == int(rp._KV_BASE_MB + rp.kv_mb_per_1k_tokens(meta) * 65.536)
