"""Build and locate the pinned stable-diffusion.cpp Metal runtime."""

import argparse
import os
import platform
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

UPSTREAM = "https://github.com/leejet/stable-diffusion.cpp.git"
REVISION = "5fdf590e4aa44598bdaeec3fbfa956aaed98b609"
METAL_SUBMODULES = ("ggml", "thirdparty/libwebp", "thirdparty/libwebm")


def runtime_home():
    return Path.home() / ".cache" / "silicon-diffusion" / REVISION[:12]


def find_binary(explicit):
    if explicit is not None:
        candidates = (explicit.expanduser(),)
    else:
        candidates = (
            runtime_home() / "bin/sd-cli",
            Path(__file__).resolve().parent.parent / ".runtime/bin/sd-cli",
            shutil.which("sd-cli"),
        )
    for path in candidates:
        if path and Path(path).is_file() and os.access(path, os.X_OK):
            return Path(path).resolve()
    raise ValueError(
        "Run silicon-diffusion setup-metal or pass an executable via --binary"
    )


def prepare_source(source):
    if source is None:
        source = runtime_home() / "source"
        source.mkdir(parents=True, exist_ok=True)
        if not (source / ".git").exists():
            subprocess.run(["git", "init", str(source)], check=True)
        commit = subprocess.run(
            ["git", "-C", str(source), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
        )
        if commit.stdout.strip() != REVISION:
            subprocess.run(
                ["git", "-C", str(source), "fetch", "--depth", "1", UPSTREAM, REVISION],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(source), "checkout", "--detach", REVISION], check=True
            )
        subprocess.run(
            [
                "git",
                "-C",
                str(source),
                "submodule",
                "update",
                "--init",
                "--recursive",
                "--depth",
                "1",
                "--",
                *METAL_SUBMODULES,
            ],
            check=True,
        )
    else:
        source = source.expanduser().resolve()
        commit = subprocess.check_output(
            ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
        ).strip()
        if commit != REVISION:
            raise ValueError(
                f"Expected stable-diffusion.cpp revision {REVISION} at {source}"
            )
    return source


def setup_main(argv):
    parser = argparse.ArgumentParser(
        prog="silicon-diffusion setup-metal", description=__doc__
    )
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument(
        "--source", type=Path, help="reuse a checkout at the pinned revision"
    )
    parser.add_argument("--build-dir", type=Path, help="reuse a CMake build directory")
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        parser.error("setup-metal needs native Apple Silicon macOS")
    destination = runtime_home() / "bin/sd-cli"
    if (
        args.source is None
        and args.build_dir is None
        and os.access(destination, os.X_OK)
    ):
        print(destination)
        return
    if not shutil.which("cmake"):
        parser.error("Install CMake and make it available on PATH")
    try:
        source = prepare_source(args.source)
        build = args.build_dir or runtime_home() / "build"
        subprocess.run(
            [
                "cmake",
                "-S",
                str(source),
                "-B",
                str(build),
                "-DCMAKE_BUILD_TYPE=Release",
                "-DSD_METAL=ON",
                "-DGGML_METAL_EMBED_LIBRARY=ON",
                "-DSD_SERVER_BUILD_FRONTEND=OFF",
            ],
            check=True,
        )
        subprocess.run(
            [
                "cmake",
                "--build",
                str(build),
                "--target",
                "sd-cli",
                "--parallel",
                str(args.jobs),
            ],
            check=True,
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination.parent) as tempdir:
            pending = Path(tempdir) / "sd-cli"
            shutil.copy2(build / "bin/sd-cli", pending)
            pending.replace(destination)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    print(destination)
