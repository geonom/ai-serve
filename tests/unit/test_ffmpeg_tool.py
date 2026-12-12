"""The ffmpeg program the gateway converts voice clips with (backend/ffmpeg_tool.py): a fresh machine or a Mac without
Homebrew has none -- the pip package imageio-ffmpeg brings one (same rules as stt-serve's, found by the CPU smoke test
2026-12-12)."""
import os
import stat

from backend import ffmpeg_tool as ffmpeg


def _program(path):
    path.write_text("#!/bin/sh\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


def test_an_ffmpeg_on_the_path_is_used_as_it_is(tmp_path):
    env = {"PATH": "/usr/bin"}
    got = ffmpeg.ensure(env, folder=str(tmp_path / "bin"), which=lambda n, path=None: "/usr/bin/ffmpeg",
                        bundled=lambda: "/never")
    assert got == "/usr/bin/ffmpeg" and env["PATH"] == "/usr/bin" and not (tmp_path / "bin").exists()


def test_without_one_the_bundled_program_is_put_on_the_path_as_ffmpeg(tmp_path):
    exe = _program(tmp_path / "ffmpeg-linux-x86_64-v7.1")
    env = {"PATH": "/usr/bin"}
    got = ffmpeg.ensure(env, folder=str(tmp_path / "bin"), which=lambda n, path=None: None, bundled=lambda: exe)
    link = tmp_path / "bin" / "ffmpeg"
    assert got == str(link) and os.path.realpath(link) == os.path.realpath(exe)
    assert env["PATH"].split(os.pathsep)[0] == str(tmp_path / "bin")      # child processes (workers) inherit it
    # a second start finds its own link again and doesn't stack the folder on the path
    ffmpeg.ensure(env, folder=str(tmp_path / "bin"), which=lambda n, path=None: None, bundled=lambda: exe)
    assert env["PATH"].split(os.pathsep).count(str(tmp_path / "bin")) == 1


def test_a_link_to_an_old_bundled_program_is_replaced(tmp_path):
    old, new = _program(tmp_path / "old-ffmpeg"), _program(tmp_path / "new-ffmpeg")
    (tmp_path / "bin").mkdir()
    os.symlink(old, tmp_path / "bin" / "ffmpeg")
    ffmpeg.ensure({"PATH": ""}, folder=str(tmp_path / "bin"), which=lambda n, path=None: None, bundled=lambda: new)
    assert os.path.realpath(tmp_path / "bin" / "ffmpeg") == os.path.realpath(new)


def test_no_ffmpeg_at_all_says_how_to_get_one(tmp_path):
    def missing():
        raise ImportError("No module named 'imageio_ffmpeg'")
    env = {"PATH": "/usr/bin"}
    assert ffmpeg.ensure(env, folder=str(tmp_path / "bin"), which=lambda n, path=None: None, bundled=missing) is None
    assert env["PATH"] == "/usr/bin"
    assert "imageio-ffmpeg" in ffmpeg.MISSING
