"""Generate and benchmark modern distilled models using stable-diffusion.cpp."""

import argparse
import json
import os
import re
import subprocess
import tempfile
import tomllib
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError
from PIL import Image

from .runtime import find_binary


@dataclass(frozen=True)
class Weight:
    repo: str
    revision: str
    filename: str

    def fetch(self, offline):
        return Path(
            hf_hub_download(
                self.repo,
                self.filename,
                revision=self.revision,
                local_files_only=offline,
            )
        )


@dataclass(frozen=True)
class Model:
    diffusion: Weight | Path
    encoder: Weight | Path
    vae: Weight | Path
    steps: int
    sigmas: str | None = None
    tiny_vae: Weight | Path | None = None


MODELS = {
    "flux3-klein": Model(
        Weight(
            "unsloth/flux-3-image-klein-GGUF",
            "12ef13ce920d53f45fe805093910c899668b9e76",
            "flux-3-image-klein-Q4_K_M.gguf",
        ),
        Weight(
            "Qwen/Qwen3-VL-4B-Instruct-GGUF",
            "1cd86afb9a95c410a6038ab3b40d8b578c892266",
            "Qwen3VL-4B-Instruct-Q4_K_M.gguf",
        ),
        Weight(
            "Comfy-Org/flux2-dev",
            "9630c1b4b6e690497ae0c19bb6b1b35d4ebedcb7",
            "split_files/vae/flux2-vae.safetensors",
        ),
        16,
    ),
    "qwen-image-2.1-turbo": Model(
        Weight(
            "unsloth/Qwen-Image-2.1-Turbo-GGUF",
            "bd53e520a64472adaff780da0b2f2d7eb1605e30",
            "qwen-image-2.1-turbo-Q4_K_S.gguf",
        ),
        Weight(
            "Qwen/Qwen3-VL-8B-Instruct-GGUF",
            "f982a07559d4a2f6c8744d840bf6fccab30eea96",
            "Qwen3VL-8B-Instruct-Q4_K_M.gguf",
        ),
        Weight(
            "Comfy-Org/Qwen-Image-2.1",
            "aacf31a6d48e707f352ecba714cee0680da3479b",
            "vae/qwen_image_2.1_vae_bf16.safetensors",
        ),
        8,
        "qwen-image-2.1-turbo",
        Weight(
            "madebyollin/taeqi2_1",
            "5d62f11fee0068b4df7bd699ddab685e32174010",
            "taeqi2_1.safetensors",
        ),
    ),
}

ROLES = ("diffusion", "encoder", "vae")


def read_profile(selection):
    if selection in MODELS:
        return MODELS[selection]
    profile = Path(selection).expanduser().resolve()
    with profile.open("rb") as stream:
        settings = tomllib.load(stream)
    steps = settings.get("steps")
    if type(steps) is not int or steps < 1:
        raise ValueError(f"{profile} needs a positive integer steps value")
    sigmas = settings.get("sigmas")
    if sigmas is not None and (not isinstance(sigmas, str) or not sigmas.strip()):
        raise ValueError(f"{profile} needs a nonempty string for sigmas when specified")
    weights = {}
    roles = (*ROLES, "tiny_vae") if "tiny_vae" in settings else ROLES
    for role in roles:
        source = settings.get(role)
        if isinstance(source, str) and source.strip():
            weights[role] = profile.parent / Path(source).expanduser()
            continue
        keys = ("repo", "revision", "filename")
        if not isinstance(source, dict) or not all(
            isinstance(source.get(key), str) and source[key].strip() for key in keys
        ):
            raise ValueError(
                f"{profile} needs a local path or a repo, revision, and filename for {role}"
            )
        weights[role] = Weight(**{key: source[key] for key in keys})
    return Model(**weights, steps=steps, sigmas=sigmas)


def resolve_assets(model, args, *, tiny=False, reference=True):
    weights = {}
    if tiny and model.tiny_vae is None:
        raise ValueError("This profile has no tiny VAE")
    roles = ROLES if reference else ("diffusion", "encoder")
    if tiny:
        roles = (*roles, "tiny_vae")
    for role in roles:
        weight = getattr(model, role)
        override = getattr(args, role) if role in ROLES else None
        if override:
            path = override.expanduser().resolve()
        elif isinstance(weight, Path):
            path = weight.resolve()
        else:
            path = weight.fetch(args.offline)
        if not path.is_file():
            raise ValueError(f"Missing {role} weights at {path}")
        weights[role] = path
    return weights


def build_command(engine, model, weights, args, output, flash, *, tiny=False):
    cmd = [
        str(engine),
        "--diffusion-model",
        str(weights["diffusion"]),
        "--llm",
        str(weights["encoder"]),
        "--taesd" if tiny else "--vae",
        str(weights["tiny_vae" if tiny else "vae"]),
        "--prompt",
        args.prompt,
        "--seed",
        str(args.seed),
        "--width",
        str(args.width),
        "--height",
        str(args.height),
        "--steps",
        str(model.steps),
        "--cfg-scale",
        "1.0",
        "--sampling-method",
        "euler",
        "--rng",
        "cpu",
        "--mmap",
        "--offload-to-cpu",
        "--flash-attn",
        "off,diffusion=on" if flash else "off",
        "--output",
        str(output),
    ]
    if model.sigmas:
        cmd += ["--sigmas", model.sigmas]
    return cmd


def render(engine, model, weights, args, output, flash, *, tiny=False):
    if output.suffix.lower() != ".png":
        raise ValueError("The output filename must end in .png")
    output.parent.mkdir(parents=True, exist_ok=True)
    log = output.with_suffix(".log")
    print(f"{args.model} generation in progress. Log at {log}", flush=True)
    try:
        with tempfile.TemporaryDirectory(dir=output.parent) as tempdir:
            pending = Path(tempdir) / "image.png"
            cmd = build_command(engine, model, weights, args, pending, flash, tiny=tiny)
            if Path("/usr/bin/time").exists() and os.uname().sysname == "Darwin":
                cmd = ["/usr/bin/time", "-l", *cmd]
            start = perf_counter()
            with log.open("w", encoding="utf-8") as stream:
                subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, check=True)
            wall_ms = (perf_counter() - start) * 1000
            with Image.open(pending) as image:
                image.load()
                pixels = np.asarray(image.convert("RGBA"))
                if image.size != (args.width, args.height) or not np.any(
                    pixels != pixels[0, 0]
                ):
                    raise ValueError(
                        f"The runtime returned an invalid or blank image. See {log}."
                    )
            pending.replace(output)
    except (OSError, subprocess.CalledProcessError) as error:
        raise ValueError(f"Generation failed. See {log}.") from error
    details = log.read_text(encoding="utf-8", errors="replace")
    memory = re.search(r"(\d+)\s+maximum resident set size", details)
    peak = re.search(r"(\d+)\s+peak memory footprint", details)
    stages = {
        "metal_init": (
            r"loaded \d+ libraries from embedded data in ([0-9.]+) sec",
            1000,
        ),
        "load": (r"loading tensors completed, taking ([0-9.]+)s", 1000),
        "encode": (r"computing condition graph completed, taking (\d+) ms", 1),
        "sampling": (r"sampling completed, taking ([0-9.]+)s", 1000),
        "vae": (
            r"computing (?:vae|taesd) decode graph completed, taking ([0-9.]+)s",
            1000,
        ),
    }
    times = {}
    for stage, (pattern, unit) in stages.items():
        matches = re.findall(pattern, details)
        if matches:
            times[stage] = round(sum(map(float, matches)) * unit)
    return {
        "wall_ms": wall_ms,
        "stage_ms": times,
        "max_rss_mib": int(memory[1]) / 2**20 if memory else None,
        "peak_footprint_mib": int(peak[1]) / 2**20 if peak else None,
        "image": str(output),
        "log": str(log),
    }, pixels


def benchmark(engine, model, weights, args):
    results = {"baseline": [], args.compare: []}
    errors = []
    for index in range(args.repeats):
        images = {}
        order = tuple(results) if index % 2 == 0 else tuple(reversed(results))
        for mode in order:
            output = args.output_dir / f"{mode}-{index + 1}.png"
            sample, images[mode] = render(
                engine,
                model,
                weights,
                args,
                output,
                flash=mode == "flash-attention",
                tiny=mode == "tiny-vae",
            )
            results[mode].append(sample)
            print(f"{mode}: {sample['wall_ms'] / 1000:.2f} s", flush=True)
        diff = images["baseline"].astype(np.float32) - images[args.compare]
        errors.append(
            {
                "identical": not np.any(diff),
                "pixel_mae": float(np.mean(np.abs(diff[..., :3]))),
                "alpha_mae": float(np.mean(np.abs(diff[..., 3]))),
            }
        )
    report = {
        "schema_version": 1,
        "model": args.model,
        "steps": model.steps,
        "seed": args.seed,
        "prompt": args.prompt,
        "size": [args.width, args.height],
        "runtime": str(engine),
        "weights": {role: str(path) for role, path in weights.items()},
        "samples": results,
        "median_ms": {
            mode: median(item["wall_ms"] for item in rows)
            for mode, rows in results.items()
        },
        "image_comparison": errors,
    }
    destination = args.output_dir / "benchmark.json"
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(destination)


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(description=__doc__, prog=prog)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list-models")
    fetch = commands.add_parser("prefetch")
    generate = commands.add_parser("generate")
    bench = commands.add_parser("benchmark")
    for command in (fetch, generate, bench):
        command.add_argument(
            "--model",
            default="flux3-klein",
            help="built-in model name or path to a GGUF recipe TOML",
        )
        command.add_argument("--offline", action="store_true")
        for role in ROLES:
            command.add_argument(
                f"--{role}", type=Path, help=f"local replacement for {role} weights"
            )
    for command in (generate, bench):
        command.add_argument("prompt")
        command.add_argument(
            "--binary", type=Path, help="path to an Apple Silicon sd-cli build"
        )
        command.add_argument("--seed", type=int, default=47)
        command.add_argument("--width", type=positive_int, default=512)
        command.add_argument("--height", type=positive_int, default=512)
    generate.add_argument("--output", type=Path, default=Path("outputs/modern.png"))
    generate.add_argument("--flash-attention", action="store_true")
    fetch.add_argument(
        "--tiny-vae", action="store_true", help="also cache the tiny decoder"
    )
    generate.add_argument(
        "--tiny-vae", action="store_true", help="use the profile's preview decoder"
    )
    bench.add_argument("--repeats", type=positive_int, default=1)
    bench.add_argument(
        "--compare", choices=("flash-attention", "tiny-vae"), default="flash-attention"
    )
    bench.add_argument(
        "--output-dir", type=Path, default=Path("outputs/modern-benchmark")
    )
    args = parser.parse_args(argv)
    if args.command == "list-models":
        for name, model in MODELS.items():
            print(f"{name:21} {model.steps:2} steps  {model.diffusion.repo}")
        return
    try:
        model = read_profile(args.model)
        if args.command == "prefetch":
            for role, path in resolve_assets(model, args, tiny=args.tiny_vae).items():
                print(f"{role:10} {path}")
            return
        if args.width % 32 or args.height % 32:
            raise ValueError("Width and height must be multiples of 32")
        if args.command == "benchmark" and args.seed < 0:
            raise ValueError("Benchmarks require a nonnegative seed")
        engine = find_binary(args.binary)
        if args.command == "benchmark":
            weights = resolve_assets(model, args, tiny=args.compare == "tiny-vae")
            benchmark(engine, model, weights, args)
        else:
            weights = resolve_assets(
                model, args, tiny=args.tiny_vae, reference=not args.tiny_vae
            )
            sample, _ = render(
                engine,
                model,
                weights,
                args,
                args.output,
                args.flash_attention,
                tiny=args.tiny_vae,
            )
            decode_ms = sample["stage_ms"].get("vae")
            decode = (
                f" (decode {decode_ms / 1000:.2f} s)" if decode_ms is not None else ""
            )
            print(f"{args.output}: {sample['wall_ms'] / 1000:.2f} s{decode}")
    except (ValueError, OSError, HfHubHTTPError, LocalEntryNotFoundError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
