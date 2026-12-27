"""Several llama.cpp versions side by side (owner 2026-12-10) -- the pure rules in backend/llamacpp_runtimes.py.

Qwen4 needs llama.cpp >= b13004 ("unknown pre-tokenizer type: 'qwen4'" on b12818) while the other models were
verified on b12818. So: several versions, a default, a per-model choice by the owner, and an automatic fallback when
a version cannot run a model -- only for that reason, never for memory, missing files, ports or GPUs."""
import os

import pytest

from backend import llamacpp_runtimes as L


# ------------------------------------------------------------------ where the llama-server of a folder is

def _exe(path, text="#!/bin/sh\necho 'version: 1 (build 13004, commit abc)'\n"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)
    return path


class TestFindServer:
    def test_an_own_build_lies_in_build_bin(self, tmp_path):
        exe = _exe(tmp_path / "llama.cpp-b13004" / "build" / "bin" / "llama-server")
        assert L.find_server(str(tmp_path / "llama.cpp-b13004"), "build") == str(exe)

    @pytest.mark.parametrize("rel", ["llama-server", "bin/llama-server"])
    def test_other_plain_layouts(self, tmp_path, rel):
        exe = _exe(tmp_path / "rt" / rel)
        assert L.find_server(str(tmp_path / "rt"), "build") == str(exe)

    def test_a_release_folder_is_searched_a_few_levels_deep(self, tmp_path):
        exe = _exe(tmp_path / "b13050-cuda-12.4" / "files" / "llama-b13050" / "llama-server")
        assert L.find_server(str(tmp_path / "b13050-cuda-12.4"), "release") == str(exe)

    def test_an_own_build_is_not_searched_deeply(self, tmp_path):
        _exe(tmp_path / "f" / "a" / "b" / "llama-server")
        with pytest.raises(L.RuntimeRefused):
            L.find_server(str(tmp_path / "f"), "build")

    def test_a_relative_folder_is_refused(self):
        with pytest.raises(L.RuntimeRefused, match="absolute"):
            L.find_server("llama.cpp-b13004", "build")

    def test_a_missing_folder_is_refused(self, tmp_path):
        with pytest.raises(L.RuntimeRefused, match="folder"):
            L.find_server(str(tmp_path / "nope"), "build")

    def test_a_symlink_pointing_out_of_the_folder_is_refused(self, tmp_path):
        outside = _exe(tmp_path / "elsewhere" / "llama-server")
        (tmp_path / "f" / "build" / "bin").mkdir(parents=True)
        os.symlink(outside, tmp_path / "f" / "build" / "bin" / "llama-server")
        with pytest.raises(L.RuntimeRefused, match="outside"):
            L.find_server(str(tmp_path / "f"), "build")

    def test_a_symlink_inside_the_folder_is_fine(self, tmp_path):
        real = _exe(tmp_path / "f" / "build" / "bin" / "llama-server")
        os.symlink(real, tmp_path / "f" / "llama-server-link")
        (tmp_path / "f" / "bin").mkdir()
        os.symlink(real, tmp_path / "f" / "bin" / "llama-server")
        assert L.find_server(str(tmp_path / "f"), "build") == str(real)

    def test_a_link_to_another_program_is_refused(self, tmp_path):
        other = _exe(tmp_path / "f" / "tools" / "evil")
        (tmp_path / "f" / "build" / "bin").mkdir(parents=True)
        os.symlink(other, tmp_path / "f" / "build" / "bin" / "llama-server")
        with pytest.raises(L.RuntimeRefused, match="llama-server"):
            L.find_server(str(tmp_path / "f"), "build")

    def test_a_folder_symlink_is_followed_to_its_target(self, tmp_path):
        real = _exe(tmp_path / "llama.cpp-b13004" / "build" / "bin" / "llama-server")
        os.symlink(tmp_path / "llama.cpp-b13004", tmp_path / "llama.cpp-latest")
        assert L.find_server(str(tmp_path / "llama.cpp-latest"), "build") == str(real)

    def test_not_executable_is_refused(self, tmp_path):
        exe = _exe(tmp_path / "f" / "llama-server")
        exe.chmod(0o644)
        with pytest.raises(L.RuntimeRefused, match="executable"):
            L.find_server(str(tmp_path / "f"), "build")

    def test_a_directory_named_llama_server_is_refused(self, tmp_path):
        (tmp_path / "f" / "llama-server").mkdir(parents=True)
        with pytest.raises(L.RuntimeRefused):
            L.find_server(str(tmp_path / "f"), "build")

    def test_others_may_not_write_the_binary(self, tmp_path):
        exe = _exe(tmp_path / "f" / "llama-server")
        exe.chmod(0o757)
        with pytest.raises(L.RuntimeRefused, match="writ"):
            L.find_server(str(tmp_path / "f"), "build")

    def test_others_may_not_write_its_folder(self, tmp_path):
        _exe(tmp_path / "f" / "build" / "bin" / "llama-server")
        (tmp_path / "f" / "build" / "bin").chmod(0o777)
        try:
            with pytest.raises(L.RuntimeRefused, match="writ"):
                L.find_server(str(tmp_path / "f"), "build")
        finally:
            (tmp_path / "f" / "build" / "bin").chmod(0o755)


class TestNames:
    @pytest.mark.parametrize("binary,folder", [
        ("/home/x/llama.cpp-b12818/build/bin/llama-server", "/home/x/llama.cpp-b12818"),
        ("/opt/llama/bin/llama-server", "/opt/llama"),
        ("/srv/rt/llama-server", "/srv/rt"),
    ])
    def test_the_folder_of_a_binary(self, binary, folder):
        assert L.folder_of(binary) == folder

    def test_ids_come_from_the_folder_name_and_stay_unique(self):
        assert L.runtime_id("/home/x/llama.cpp-b12818", set()) == "llama.cpp-b12818"
        assert L.runtime_id("/a/llama.cpp", {"llama.cpp"}) == "llama.cpp-2"
        assert L.runtime_id("/a/we ird!name", set()) == "we-ird-name"
        assert L.runtime_id("/", set()) == "llama.cpp"

    @pytest.mark.parametrize("text,build,commit", [
        ("version: 12818 (a38695013)\nbuilt with cc", 12818, "a38695013"),
        ("version: 0.3.0-dev (build 13004, commit 5f1e2d3c4)", 13004, "5f1e2d3c4"),
        ("load_backend: loaded CUDA\nversion: 10820 (deadbeef)", 10820, "deadbeef"),
        ("nonsense", None, None),
    ])
    def test_version_text(self, text, build, commit):
        assert L.parse_version(text) == (build, commit)

    @pytest.mark.parametrize("names,platform,kind", [
        (["libggml-cuda.so", "libggml-cpu.so", "llama-server"], "linux", "cuda"),
        (["libggml-vulkan.so", "llama-server"], "linux", "vulkan"),
        (["libggml-hip.so"], "linux", "rocm"),
        (["libggml-metal.dylib"], "darwin", "metal"),
        (["llama-server"], "darwin", "metal"),
        (["libggml-cpu.so", "llama-server"], "linux", "cpu"),
        (["llama-server"], "linux", "unknown"),
        (["ggml-cuda.dll"], "win32", "cuda"),
    ])
    def test_backend_kind_from_the_libraries_beside_it(self, names, platform, kind):
        assert L.backend_kind(names, platform) == kind


# ------------------------------------------------------------------ why a load failed

UNKNOWN_PRETOKENIZER = """\
llama_model_loader: - kv  32: tokenizer.ggml.pre str = qwen4
llama_model_load: error loading model: error loading model vocabulary: unknown pre-tokenizer type: 'qwen4'
llama_model_load_from_file_impl: failed to load model
common_init_from_params: failed to load model '/m/Qwen4-35B-A3B-UD-Q4_K_XL.gguf'
srv    load_model: failed to load model, '/m/Qwen4-35B-A3B-UD-Q4_K_XL.gguf'
main: exiting due to model loading error
"""

OOM = """\
ggml_backend_cuda_buffer_type_alloc_buffer: allocating 9216.00 MiB on device 0: cudaMalloc failed: out of memory
alloc_tensor_range: failed to allocate CUDA0 buffer of size 9663676416
llama_model_load: error loading model: unable to allocate CUDA0 buffer
main: exiting due to model loading error
"""


class TestClassify:
    def test_unknown_pre_tokenizer_means_this_version_cannot_run_it(self):
        f = L.classify_failure(UNKNOWN_PRETOKENIZER)
        assert f.kind == "unsupported" and "unknown pre-tokenizer type: 'qwen4'" in f.line

    @pytest.mark.parametrize("line", [
        "llama_model_load: error loading model: error loading model architecture: unknown model architecture: 'inkling2_loop'",
        "gguf_init_from_file_impl: tensor 'blk.0.ffn_down.weight' of type 40 has invalid ggml type 40",
        "llama_model_load: error loading model: unsupported tensor type",
        "clip_init: failed to load model: unknown projector type: qwen4vl",
        "llama_model_load: error loading model: done_getting_tensors: wrong number of tensors; expected 853, got 733",
        "llama_model_load: error loading model: missing tensor 'blk.0.attn_gate.weight'",
        "llama_model_load: error loading model: error loading model hyperparameters: key not found in model: qwen4.rope.dimension_sections",
        "error: invalid argument: --spec-draft-n-max",
        "gguf_init_from_file_impl: GGUF version 4 is not supported",
    ])
    def test_version_problems(self, line):
        f = L.classify_failure("some line\n" + line + "\nmain: exiting due to model loading error\n")
        assert f.kind == "unsupported" and f.line == line.strip()

    def test_out_of_memory_is_not_the_versions_fault(self):
        f = L.classify_failure(OOM)
        assert f.kind == "memory" and "out of memory" in f.line

    @pytest.mark.parametrize("text", [
        "Vulkan error: ErrorOutOfDeviceMemory\n",
        "terminate called after throwing an instance of 'std::bad_alloc'\n",
        "llama_init_from_model: failed to allocate compute buffers\n",
    ])
    def test_other_memory_words(self, text):
        assert L.classify_failure(text).kind == "memory"

    def test_memory_wins_when_both_appear(self):
        assert L.classify_failure(OOM + "error loading model hyperparameters: key not found in model: x\n").kind == "memory"

    @pytest.mark.parametrize("text", [
        "gguf_init_from_file: failed to open GGUF file '/m/x.gguf' (No such file or directory)\n",
        "couldn't bind HTTP server socket, hostname: 127.0.0.1, port: 8031\n",
        "ggml_cuda_init: failed to initialize CUDA: no CUDA-capable device is detected\n",
        "",
    ])
    def test_files_ports_and_gpus_are_other_problems(self, text):
        assert L.classify_failure(text).kind == "other"

    def test_the_line_for_other_problems_is_the_last_error_line(self):
        f = L.classify_failure("ok\ncouldn't bind HTTP server socket, port: 8031\nmain: bye\n")
        assert "couldn't bind" in f.line

    def test_colour_codes_and_long_lines_are_cleaned(self):
        f = L.classify_failure("\x1b[31munknown model architecture: 'x'" + "y" * 600 + "\x1b[0m\n")
        assert f.kind == "unsupported" and "\x1b" not in f.line and len(f.line) <= 300


# ------------------------------------------------------------------ speeds from the log of real runs

LOG = """\
slot print_timing: id  0 | task 0 |
prompt eval time =     212.10 ms /   512 tokens (    0.41 ms per token,  2413.95 tokens per second)
       eval time =    1600.00 ms /   200 tokens (    8.00 ms per token,   125.00 tokens per second)
      total time =    1812.10 ms /   712 tokens
slot print_timing: id  0 | task 7 |
prompt eval time =      10.00 ms /     5 tokens (    2.00 ms per token,   500.00 tokens per second)
       eval time =      50.00 ms /     4 tokens (   12.50 ms per token,    80.00 tokens per second)
"""


class TestTimings:
    def test_runs_are_read_from_the_log(self):
        runs = L.parse_timings(LOG)
        assert runs[0] == L.Run(prompt_n=512, prompt_tps=2413.95, gen_n=200, gen_tps=125.0)
        assert len(runs) == 2

    def test_tiny_runs_tell_nothing_about_speed(self):
        tiny = L.parse_timings(LOG)[1]
        assert L.useful_speeds(tiny) == (None, None)
        assert L.useful_speeds(L.parse_timings(LOG)[0]) == (2413.95, 125.0)


# ------------------------------------------------------------------ which version a load uses

def rt(rid, build, source="build"):
    return L.Runtime(id=rid, path=f"/x/{rid}/llama-server", folder=f"/x/{rid}", source=source, build=build)


RTS = [rt("llama.cpp-b12010", 12010), rt("llama.cpp-b12818", 12818), rt("llama.cpp-b13004", 13004)]
DEFAULT = "llama.cpp-b12818"
KEY = "Qwen4-35B.gguf|123"


def make_book(entries):
    b = L.Book({})
    for rid, outcome in entries.items():
        b.record_load(KEY, rid, outcome, None if outcome == "ok" else "unknown pre-tokenizer type: 'qwen4'", now=1.0)
    return b


class TestChoose:
    def test_the_default_when_nothing_is_known(self):
        c = L.choose(KEY, "Qwen4-35B.gguf", RTS, DEFAULT, {}, L.Book({}))
        assert (c.runtime, c.reason) == (DEFAULT, "default")

    def test_the_owners_choice_always_wins(self):
        b = make_book({"llama.cpp-b12010": "unsupported"})
        c = L.choose(KEY, "Qwen4-35B.gguf", RTS, DEFAULT, {"Qwen4-35B.gguf": "llama.cpp-b12010"}, b)
        assert (c.runtime, c.reason) == ("llama.cpp-b12010", "pinned")

    def test_a_choice_naming_a_version_no_longer_listed_falls_back_to_the_rule(self):
        c = L.choose(KEY, "Qwen4-35B.gguf", RTS, DEFAULT, {"Qwen4-35B.gguf": "gone"}, L.Book({}))
        assert c.runtime == DEFAULT and "gone" in c.note

    def test_a_known_good_version_when_the_default_cannot_run_it(self):
        b = make_book({DEFAULT: "unsupported", "llama.cpp-b13004": "ok"})
        c = L.choose(KEY, "Qwen4-35B.gguf", RTS, DEFAULT, {}, b)
        assert (c.runtime, c.reason) == ("llama.cpp-b13004", "known-good")

    def test_the_newest_known_good_one(self):
        b = make_book({DEFAULT: "unsupported", "llama.cpp-b13004": "ok", "llama.cpp-b12010": "ok"})
        assert L.choose(KEY, "Qwen4-35B.gguf", RTS, DEFAULT, {}, b).runtime == "llama.cpp-b13004"

    def test_the_newest_untried_one_when_none_is_known_good(self):
        b = make_book({DEFAULT: "unsupported"})
        c = L.choose(KEY, "Qwen4-35B.gguf", RTS, DEFAULT, {}, b)
        assert (c.runtime, c.reason) == ("llama.cpp-b13004", "newest-untried")

    def test_the_newest_is_tried_once_only(self):
        b = make_book({DEFAULT: "unsupported", "llama.cpp-b13004": "unsupported"})
        c = L.choose(KEY, "Qwen4-35B.gguf", RTS, DEFAULT, {}, b)
        assert (c.runtime, c.reason) == (DEFAULT, "default-anyway")

    def test_versions_without_a_known_build_are_not_the_newest(self):
        rts = RTS + [rt("mystery", None)]
        b = make_book({DEFAULT: "unsupported"})
        assert L.choose(KEY, "Qwen4-35B.gguf", rts, DEFAULT, {}, b).runtime == "llama.cpp-b13004"

    def test_a_default_that_is_not_listed_means_the_first_listed(self):
        c = L.choose(KEY, "Qwen4-35B.gguf", RTS, "gone", {}, L.Book({}))
        assert c.runtime == RTS[0].id

    def test_no_versions_at_all(self):
        assert L.choose(KEY, "x.gguf", [], DEFAULT, {}, L.Book({})) is None

    def test_a_probe_result_counts_like_a_load(self):
        b = L.Book({})
        b.record_load(KEY, DEFAULT, "unsupported", "unknown model architecture", now=1.0)
        b.record_probe(KEY, "llama.cpp-b12010", {"loaded": True, "passed": True}, now=2.0)
        assert L.choose(KEY, "Qwen4-35B.gguf", RTS, DEFAULT, {}, b).runtime == "llama.cpp-b12010"


class TestFallback:
    def test_after_the_default_failed_for_a_version_reason_the_newest_is_tried(self):
        b = make_book({DEFAULT: "unsupported"})
        c = L.fallback(KEY, "Qwen4-35B.gguf", DEFAULT, RTS, DEFAULT, {}, b)
        assert c.runtime == "llama.cpp-b13004"

    def test_never_when_the_owner_chose_the_version(self):
        b = make_book({"llama.cpp-b12010": "unsupported"})
        assert L.fallback(KEY, "Qwen4-35B.gguf", "llama.cpp-b12010", RTS, DEFAULT,
                          {"Qwen4-35B.gguf": "llama.cpp-b12010"}, b) is None

    def test_never_back_to_the_one_that_just_failed(self):
        rts = [rt("only", 13004)]
        b = make_book({"only": "unsupported"})
        assert L.fallback(KEY, "x.gguf", "only", rts, "only", {}, b) is None

    def test_nothing_when_the_newest_was_tried_already(self):
        b = make_book({DEFAULT: "unsupported", "llama.cpp-b13004": "unsupported"})
        assert L.fallback(KEY, "Qwen4-35B.gguf", DEFAULT, RTS, DEFAULT, {}, b) is None

    def test_a_known_good_one_after_a_newest_untried_failed(self):
        b = make_book({DEFAULT: "unsupported", "llama.cpp-b13004": "unsupported", "llama.cpp-b12010": "ok"})
        assert L.fallback(KEY, "x", "llama.cpp-b13004", RTS, DEFAULT, {}, b).runtime == "llama.cpp-b12010"


# ------------------------------------------------------------------ the compatibility book

class TestBook:
    def test_model_identity_is_name_and_size(self):
        assert L.model_key("/m/a/Qwen4.gguf", 123) == "Qwen4.gguf|123"

    def test_a_load_outcome_with_its_error_line(self):
        b = L.Book({})
        b.record_load(KEY, "r", "unsupported", "unknown pre-tokenizer type: 'qwen4'", now=5.0)
        e = b.entries(KEY)["r"]
        assert e["load"] == "unsupported" and e["error"].startswith("unknown") and e["at"] == 5.0

    def test_a_later_success_replaces_a_failure(self):
        b = L.Book({})
        b.record_load(KEY, "r", "unsupported", "x", now=1.0)
        b.record_load(KEY, "r", "ok", None, now=2.0)
        assert b.entries(KEY)["r"]["load"] == "ok" and b.entries(KEY)["r"]["error"] is None

    def test_only_version_outcomes_are_kept(self):
        b = L.Book({})
        with pytest.raises(ValueError):
            b.record_load(KEY, "r", "memory", "out of memory", now=1.0)

    def test_speeds_per_card_are_the_median_of_the_last_runs(self):
        b = L.Book({})
        for g in (100, 120, 110, 90, 130, 125):
            b.record_speed(KEY, "r", "RTX 3090", 2000.0, float(g), now=1.0)
        b.record_speed(KEY, "r", "RTX 4060 Ti", None, 60.0, now=2.0)
        s = b.summary(KEY)["r"]["speeds"]
        assert s["RTX 3090"]["gen"] == 120.0 and s["RTX 3090"]["prompt"] == 2000.0 and s["RTX 3090"]["runs"] == 5
        assert s["RTX 4060 Ti"] == {"prompt": None, "gen": 60.0, "runs": 1, "at": 2.0}

    def test_a_probe_result_is_kept_with_its_time(self):
        b = L.Book({})
        b.record_probe(KEY, "r", {"loaded": True, "passed": True, "answer": "Sofia", "gen_tps": 120.5}, now=3.0)
        p = b.entries(KEY)["r"]["probe"]
        assert p["passed"] and p["at"] == 3.0
        assert b.entries(KEY)["r"]["load"] == "ok"

    def test_a_probe_that_could_not_load_for_a_version_reason_marks_it(self):
        b = L.Book({})
        b.record_probe(KEY, "r", {"loaded": False, "failure": "unsupported", "error": "unknown model architecture"},
                       now=3.0)
        assert b.entries(KEY)["r"]["load"] == "unsupported"

    def test_a_probe_failing_for_another_reason_leaves_the_load_outcome(self):
        b = L.Book({})
        b.record_load(KEY, "r", "ok", None, now=1.0)
        b.record_probe(KEY, "r", {"loaded": False, "failure": "memory", "error": "out of memory"}, now=3.0)
        assert b.entries(KEY)["r"]["load"] == "ok" and b.entries(KEY)["r"]["probe"]["failure"] == "memory"

    def test_it_survives_a_round_trip_and_ignores_rubbish(self):
        b = L.Book({})
        b.record_load(KEY, "r", "ok", None, now=1.0)
        again = L.Book(b.to_json())
        assert again.entries(KEY)["r"]["load"] == "ok"
        assert L.Book({"models": "nonsense"}).entries(KEY) == {}
        assert L.Book(None).entries(KEY) == {}


# ------------------------------------------------------------------ which version a running server is

def test_a_running_servers_version_is_found_by_its_binary(tmp_path):
    exe = _exe(tmp_path / "llama.cpp-b13004" / "build" / "bin" / "llama-server")
    r = L.Runtime(id="llama.cpp-b13004", path=str(exe), folder=str(tmp_path / "llama.cpp-b13004"), source="build")
    os.symlink(exe, tmp_path / "link")
    assert L.runtime_for_binary(str(tmp_path / "link"), [r]) is r
    assert L.runtime_for_binary("/usr/bin/llama-server", [r]) is None
    assert L.runtime_for_binary("", [r]) is None


def test_the_error_line_loses_llama_servers_time_stamp():
    f = L.classify_failure("0.00.419.324 E llama_model_load: error loading model: error loading model vocabulary: "
                           "unknown pre-tokenizer type: 'qwen4'\n")
    assert f.kind == "unsupported" and f.line.startswith("llama_model_load: error loading model")


def test_speeds_are_read_from_todays_timing_lines():
    # real lines of b13004 (2026-12-10): the slot's prefix stands before "eval time"
    log = ("0.11.105.923 I slot print_timing: id  0 | task 0 | prompt eval time =     848.36 ms /    33 tokens "
           "(   25.71 ms per token,    38.90 tokens per second)\n"
           "0.11.105.926 I slot print_timing: id  0 | task 0 |        eval time =     318.69 ms /     4 tokens "
           "(  106.23 ms per token,     9.41 tokens per second)\n")
    got = L.parse_timings(log)
    assert [(round(t.prompt_tps, 2), round(t.gen_tps, 2)) for t in got] == [(38.9, 9.41)]


def test_a_bundled_mtp_head_llama_cpp_cannot_use_is_its_own_kind():
    # GLM-OCR (2026-12-25): its GGUF has nextn tensors, so the gateway turned MTP on, and every load ended here
    log = ("0.00.886.458 E common_speculative_init_result: failed to create MTP context\n"
           "0.00.886.463 E srv    load_model: failed to create MTP context\n"
           "0.00.886.893 E srv  server_run_i: exiting due to model loading error\n")
    f = L.classify_failure(log)
    assert f.kind == "mtp" and "MTP context" in f.line
