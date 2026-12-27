"""A model in several files (`<stem>-NNNNN-of-MMMMM.gguf`) is one model: its size and its VRAM need count every part
(2026-12-05: Qwen4-35B-A3B-UD-Q4_K_XL in two parts, 24.7 + 11.5 GB, was reserved from the first part alone)."""
import pytest

from backend import gguf_split, gpu_share
from backend.response_processing import estimate_kv_overhead_mb, is_loadable_gguf
from tests.unit.test_moe_offload import MB, write_gguf

P1, P2 = "Big-A3B-Q4-00001-of-00002.gguf", "Big-A3B-Q4-00002-of-00002.gguf"


def layer(i, expert=8 * MB):
    return [(f"blk.{i}.attn_q.weight", 1 * MB)] + [(f"blk.{i}.ffn_{k}_exps.weight", expert) for k in ("up", "down")]


def two_parts(folder):
    """Layers 0-1 in part 1, layers 2-3 (experts too) and the output in part 2: 2 + 34 MB, 34 + 2 MB."""
    write_gguf(folder / P1, [("token_embd.weight", 2 * MB)] + layer(0) + layer(1))
    write_gguf(folder / P2, layer(2) + layer(3) + [("output.weight", 2 * MB)])
    return str(folder / P1)


def test_part_names_any_part_gives_all_in_order():
    names = [P2, "other.gguf", P1, "Big-A3B-Q4-mmproj-F16.gguf"]
    assert gguf_split.part_names(P1, names) == [P1, P2]
    assert gguf_split.part_names(P2, names) == [P1, P2]


def test_part_names_only_the_same_stem_and_the_same_total():
    names = [P1, P2, "Big-A3B-Q4-00002-of-00003.gguf", "Big-A3B-Q8-00002-of-00002.gguf",
             "xBig-A3B-Q4-00002-of-00002.gguf", "Big-A3B-Q4-00002-of-00002.gguf.part",
             "Big-A3B-Q4-00003-of-00002.gguf", "Big-A3B-Q4-00000-of-00002.gguf"]
    assert gguf_split.part_names(P1, names) == [P1, P2]


def test_part_names_single_file_and_missing_part():
    assert gguf_split.part_names("plain.gguf", ["plain.gguf", P1, P2]) == ["plain.gguf"]
    assert gguf_split.part_names(P1, [P1]) == [P1]
    assert gguf_split.part_names("A-00001-of-00003.gguf", ["A-00003-of-00003.gguf", "A-00001-of-00003.gguf"]) == \
        ["A-00001-of-00003.gguf", "A-00003-of-00003.gguf"]


def test_split_parts_on_disk(tmp_path):
    first = two_parts(tmp_path)
    (tmp_path / "sub").mkdir()
    write_gguf(tmp_path / "sub" / P2, layer(2))                 # another folder never counts
    write_gguf(tmp_path / "plain.gguf", layer(0))
    assert gguf_split.split_parts(first) == [first, str(tmp_path / P2)]
    assert gguf_split.split_parts(str(tmp_path / P2)) == [first, str(tmp_path / P2)]
    assert gguf_split.split_parts(str(tmp_path / "plain.gguf")) == [str(tmp_path / "plain.gguf")]
    assert gguf_split.split_parts(str(tmp_path / "missing.gguf")) == [str(tmp_path / "missing.gguf")]
    assert gguf_split.split_parts(str(tmp_path / "nowhere" / P1)) == [str(tmp_path / "nowhere" / P1)]
    assert gguf_split.total_size(first) == (tmp_path / P1).stat().st_size + (tmp_path / P2).stat().st_size
    assert gguf_split.total_size(str(tmp_path / "missing.gguf")) == 0


def test_need_of_a_split_model_covers_both_parts(tmp_path):
    first = two_parts(tmp_path)
    need, purpose = gpu_share.start_need(first, 8192, -1, None)
    assert need == 72 - 2 + estimate_kv_overhead_mb(8192)        # 36 MB + 36 MB, the 2 MB token table in RAM (own output layer)
    assert purpose == f"llm:{P1}@8192"                           # the key stays the first part's name


def test_n_cpu_moe_subtracts_the_experts_of_both_parts(tmp_path):
    first = two_parts(tmp_path)
    kv = estimate_kv_overhead_mb(8192)
    assert gpu_share.start_need(first, 8192, -1, 2)[0] == 70 - 32 + kv      # layers 0-1: part 1's experts
    assert gpu_share.start_need(first, 8192, -1, 3)[0] == 70 - 48 + kv      # layer 2 lives in part 2
    assert gpu_share.start_need(first, 8192, -1, 99)[0] == 70 - 64 + kv
    # -ngl 1: layers 0-2 stay in RAM, counted over both parts (4 layers in all, not part 1's 2)
    assert gpu_share.start_need(first, 8192, 1, None)[0] == 70 - 3 * 17 + kv


def test_a_single_file_model_is_unchanged(tmp_path):
    f = tmp_path / "Single-A3B.gguf"
    write_gguf(f, [("token_embd.weight", 2 * MB)] + layer(0) + layer(1))
    two_parts(tmp_path)                                          # a split model next to it changes nothing
    kv = estimate_kv_overhead_mb(8192)
    assert gpu_share.start_need(str(f), 8192, -1, None) == (36 + kv, "llm:Single-A3B.gguf@8192")
    assert gpu_share.start_need(str(f), 8192, -1, 1)[0] == 36 - 16 + kv


def test_a_missing_second_part_does_not_crash(tmp_path):
    first = two_parts(tmp_path)
    (tmp_path / P2).unlink()
    kv = estimate_kv_overhead_mb(8192)
    assert gpu_share.start_need(first, 8192, -1, None)[0] == 36 + kv
    assert gpu_share.start_need(first, 8192, -1, 99)[0] == 36 - 32 + kv


def test_a_part_without_a_readable_table_counts_whole(tmp_path):
    first = two_parts(tmp_path)
    (tmp_path / P2).write_bytes(b"GGUF" + b"\0" * (4 * MB - 4))
    kv = estimate_kv_overhead_mb(8192)
    assert gpu_share.start_need(first, 8192, -1, 99)[0] == pytest.approx(36 + 4 - 32 + kv, abs=1)


def test_model_manager_size_sums_the_parts(tmp_path):
    from backend.model_manager import get_model_size_mb
    first = two_parts(tmp_path)
    assert int(get_model_size_mb(first)) == 72
    assert get_model_size_mb(str(tmp_path / "missing.gguf")) == 0.0


def test_later_parts_are_not_models_of_their_own():
    assert is_loadable_gguf(P1) and not is_loadable_gguf(P2)


def test_a_table_that_stays_in_ram_is_not_reserved_on_the_card(tmp_path):
    """Qwen4-35B-A3B (2026-12-05): its second part is one 10.7 GB per-layer token table; llama.cpp keeps it in RAM.
    Measured: 5 GB on the card with every expert in RAM, 14.8 GB with 21 of 41 expert layers on the card."""
    first = tmp_path / "Table-A3B-00001-of-00002.gguf"
    write_gguf(first, [("token_embd.weight", 2 * MB)] + layer(0) + layer(1))
    write_gguf(tmp_path / "Table-A3B-00002-of-00002.gguf", [("per_layer_token_embd.weight", 40 * MB)])
    kv = estimate_kv_overhead_mb(8192)
    assert gpu_share.start_need(str(first), 8192, -1, None)[0] == 36 + kv         # the table is not counted
    assert gpu_share.start_need(str(first), 8192, -1, 99)[0] == 36 - 32 + kv      # nor with experts in RAM
    assert round(gpu_share.vram_size_mb(str(first))) == 36
    plain = tmp_path / "Plain.gguf"
    write_gguf(plain, [("token_embd.weight", 2 * MB)] + layer(0))
    assert round(gpu_share.vram_size_mb(str(plain))) == 19                        # a model without one: its file
