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
