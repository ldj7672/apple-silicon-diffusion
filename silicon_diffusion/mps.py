"""Generate and benchmark few-step Stable Diffusion models on Apple Silicon."""

import argparse
import gc
import json
import math
import platform
import re
import statistics
import subprocess
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import diffusers
import numpy as np
import torch
from diffusers import (
    AutoencoderKL,
    AutoencoderTiny,
    EulerAncestralDiscreteScheduler,
    StableDiffusionPipeline,
    StableDiffusionXLPipeline,
)
from diffusers.image_processor import VaeImageProcessor
from safetensors import safe_open
from safetensors.torch import save_file

from .profiles import (
    MODELS,
    latent_metadata,
    resolve_latent_profile,
    resolve_profile,
    validate_guidance,
    validate_image_size,
)

MODES = ("baseline", "channels-last", "tiny-vae", "channels-last+tiny-vae")
CASES = (
    (
        "rover",
        "A small yellow research rover on a rocky shoreline, editorial photograph",
        47,
    ),
    (
        "ceramic",
        "Studio photograph of an indigo ceramic teapot on a warm cream background",
        83,
    ),
    (
        "forest",
        "A winding wooden path through a foggy redwood forest, soft morning light",
        121,
    ),
)


def load_pipeline(args, mode):
    profile = args.profile
    preview = profile.preview_vae if "tiny-vae" in mode else None
    if "tiny-vae" in mode and preview is None:
        raise ValueError(f"Profile {profile.name!r} has no preview VAE")
    dtype = device_dtype(args.device)
    cls = (
        StableDiffusionPipeline if profile.family == "sd" else StableDiffusionXLPipeline
    )
    kwargs = {"requires_safety_checker": False} if profile == MODELS["sd-turbo"] else {}
    if args.device.type == "mps" and not args.offload:
        kwargs["device_map"] = "mps"
    pipe = cls.from_pretrained(
        profile.checkpoint.source,
        **profile.checkpoint.load_kwargs(),
        **kwargs,
        dtype=dtype,
        use_safetensors=True,
        local_files_only=args.offline,
    )
    if profile.scheduler == "euler-ancestral-trailing":
        pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(
            pipe.scheduler.config, timestep_spacing="trailing"
        )
    if preview is not None:
        pipe.vae = AutoencoderTiny.from_pretrained(
            preview.source,
            **preview.load_kwargs(),
            dtype=dtype,
            use_safetensors=True,
            local_files_only=args.offline,
        )
        if not args.offload:
            pipe.vae.to(args.device)
    if "channels-last" in mode:
        pipe.unet.to(memory_format=torch.channels_last)
        pipe.vae.to(memory_format=torch.channels_last)
    if args.offload:
        pipe.enable_group_offload(
            onload_device=args.device,
            offload_type="leaf_level",
            exclude_modules=["vae"],
        )
    pipe.set_progress_bar_config(disable=True)
    return pipe


def device_dtype(device):
    return torch.float16 if device.type == "mps" else torch.float32


def synchronize(device):
    if device.type == "mps":
        torch.mps.synchronize()


@torch.inference_mode()
def encode_prompt(pipe, args, prompt):
    embeddings = pipe.encode_prompt(
        prompt,
        device=args.device,
        num_images_per_prompt=1,
        do_classifier_free_guidance=args.guidance_scale > 1
        and pipe.unet.config.time_cond_proj_dim is None,
    )
    names = ("prompt_embeds", "negative_prompt_embeds")
    if args.profile.family == "sdxl":
        names += ("pooled_prompt_embeds", "negative_pooled_prompt_embeds")
    return dict(zip(names, embeddings, strict=True))


@torch.inference_mode()
def render(pipe, args, prompt, seed, embeddings=None, output_type="pil"):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return pipe(
        prompt if embeddings is None else None,
        **(embeddings or {}),
        width=args.width,
        height=args.height,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance_scale,
        generator=generator,
        output_type=output_type,
    ).images


def timed_render(pipe, args, prompt, seed, embeddings=None):
    synchronize(args.device)
    start = perf_counter()
    image = render(pipe, args, prompt, seed, embeddings)[0]
    synchronize(args.device)
    return image, (perf_counter() - start) * 1000


@contextmanager
def profile_stages(pipe, device, stage_ms):
    methods = (
        (pipe, "encode_prompt", "text_encoder"),
        (pipe.unet, "forward", "unet"),
        (pipe.vae, "decode", "vae_decode"),
    )
    originals = []
    unset = object()

    def timed(method, name):
        def wrapper(*args, **kwargs):
            synchronize(device)
            start = perf_counter()
            result = method(*args, **kwargs)
            synchronize(device)
            stage_ms[name] = stage_ms.get(name, 0.0) + (perf_counter() - start) * 1000
            return result

        return wrapper

    try:
        for owner, attribute, stage in methods:
            method = getattr(owner, attribute)
            originals.append((owner, attribute, vars(owner).get(attribute, unset)))
            setattr(owner, attribute, timed(method, stage))
        yield
    finally:
        for owner, attribute, method in originals:
            if method is unset:
                delattr(owner, attribute)
            else:
                setattr(owner, attribute, method)


def compare_images(reference, candidate):
    delta = np.asarray(reference, dtype=np.float32) - np.asarray(
        candidate, dtype=np.float32
    )
    mse = float(np.mean(delta**2))
    return {
        "pixel_mae": float(np.mean(np.abs(delta))),
        "psnr_db": 10 * math.log10(255**2 / mse) if mse else None,
        "identical": mse == 0,
    }


def load_benchmark_cases(path):
    if path is None:
        return CASES
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))
        cases = [(entry["name"], entry["prompt"], entry["seed"]) for entry in entries]
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid benchmark cases {path}: {error}") from error
    if not cases:
        raise ValueError("Provide at least one benchmark case")
    names = set()
    for name, prompt, seed in cases:
        if (
            not isinstance(name, str)
            or not re.fullmatch(r"[A-Za-z0-9_-]+", name)
            or name.casefold() in names
        ):
            raise ValueError(
                "Benchmark case names must be unique and use letters, digits, _ or -"
            )
        if not isinstance(prompt, str) or type(seed) is not int:
            raise ValueError("Each benchmark case needs a text prompt and integer seed")
        names.add(name.casefold())
    return cases


def benchmark_mode(mode, args, reference):
    pipe = load_pipeline(args, mode)
    synchronize(args.device)
    model_mib = (
        torch.mps.current_allocated_memory() / 2**20
        if args.device.type == "mps"
        else None
    )
    _, first_prompt, first_seed = args.cases[0]
    for _ in range(args.warmups):
        render(pipe, args, first_prompt, first_seed)

    samples = {name: [] for name, _, _ in args.cases}
    images = {}
    for _ in range(args.repeats):
        for name, prompt, seed in args.cases:
            images[name], elapsed = timed_render(pipe, args, prompt, seed)
            samples[name].append(elapsed)
    stages = []
    for _, prompt, seed in args.cases:
        per_image = {}
        with profile_stages(pipe, args.device, per_image):
            render(pipe, args, prompt, seed)
        stages.append(per_image)
    median = statistics.median(value for group in samples.values() for value in group)
    result = {
        "median_ms": median,
        "mps_tensor_mib_after_load": model_mib,
        "scheduler_class": type(pipe.scheduler).__name__,
        "samples_ms": samples,
        "stage_median_ms": {
            name: statistics.median(s[name] for s in stages) for name in stages[0]
        },
        "image_comparison": {
            name: compare_images(reference[name], img) for name, img in images.items()
        }
        if reference
        else {},
    }
    for name, image in images.items():
        pixels = np.asarray(image)
        if pixels.shape != (args.height, args.width, 3):
            raise RuntimeError(f"Unexpected image from {mode} for {name}")
        image.save(args.output_dir / f"{name}-{mode}.png")
    print(f"{mode}: median {median:.0f} ms/image", flush=True)
    del pipe
    gc.collect()
    if args.device.type == "mps":
        torch.mps.empty_cache()
    return result, images


def benchmark(args):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results, reference = {}, {}
    available = (
        MODES if args.profile.preview_vae is not None else ("baseline", "channels-last")
    )
    selected = args.mode or available
    if args.reference or "baseline" in selected:
        selected = ("baseline", *selected)
    for mode in dict.fromkeys(selected):
        results[mode], images = benchmark_mode(mode, args, reference)
        if mode == "baseline":
            reference = images
    report = {
        "schema_version": 1,
        "chip": subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
        if platform.system() == "Darwin"
        else platform.machine(),
        "macos": platform.mac_ver()[0],
        "torch": torch.__version__,
        "diffusers": diffusers.__version__,
        "profile": args.profile.name,
        "model": args.profile.checkpoint.source,
        "revision": args.profile.checkpoint.revision,
        "variant": args.profile.checkpoint.variant,
        "preview_vae": args.profile.preview_vae.source
        if args.profile.preview_vae
        else None,
        "preview_vae_revision": args.profile.preview_vae.revision
        if args.profile.preview_vae
        else None,
        "device": str(args.device),
        "dtype": str(device_dtype(args.device)),
        "offload": args.offload,
        "width": args.width,
        "height": args.height,
        "guidance_scale": args.guidance_scale,
        "scheduler": args.profile.scheduler,
        "steps": args.steps,
        "warmups": args.warmups,
        "repeats_per_prompt": args.repeats,
        "cases": [{"name": n, "prompt": p, "seed": s} for n, p, s in args.cases],
        "results": results,
    }
    (args.output_dir / "benchmark.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )


@torch.inference_mode()
def decode_latent(vae, latent, family):
    dtype = vae.dtype
    upcast = family == "sdxl" and dtype == torch.float16 and vae.config.force_upcast
    if upcast:
        vae.to(dtype=torch.float32)
    try:
        latent = latent.to(device=vae.device, dtype=vae.dtype)
        mean = getattr(vae.config, "latents_mean", None)
        std = getattr(vae.config, "latents_std", None)
        if family == "sdxl" and mean is not None and std is not None:
            shape = (1, latent.shape[1], 1, 1)
            mean = latent.new_tensor(mean).view(shape)
            std = latent.new_tensor(std).view(shape)
            latent = latent * std / vae.config.scaling_factor + mean
        else:
            latent = latent / vae.config.scaling_factor
        decoded = vae.decode(latent, return_dict=False)[0]
    finally:
        if upcast:
            vae.to(dtype=dtype)
    return VaeImageProcessor().postprocess(decoded, output_type="pil")[0]


def decode(args):
    with safe_open(args.latent, framework="pt", device="cpu") as saved:
        profile, width, height = resolve_latent_profile(saved.metadata(), args.model)
        latent = saved.get_tensor("latent")
    vae = AutoencoderKL.from_pretrained(
        profile.checkpoint.source,
        **profile.checkpoint.load_kwargs(),
        subfolder="vae",
        dtype=device_dtype(args.device),
        use_safetensors=True,
        local_files_only=args.offline,
    )
    factor = 2 ** (len(vae.config.block_out_channels) - 1)
    expected = (1, vae.config.latent_channels, height // factor, width // factor)
    if (
        height % factor
        or width % factor
        or latent.shape != expected
        or not latent.is_floating_point()
    ):
        raise ValueError(f"Expected a floating-point latent with shape {expected}")
    image = decode_latent(vae.to(args.device), latent, profile.family)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    image.save(args.output)
    print(args.output)


def generate(args):
    pipe = load_pipeline(args, args.mode)
    if args.save_latents and (
        getattr(pipe, "safety_checker", None) or getattr(pipe, "watermark", None)
    ):
        raise ValueError(
            "Saving latents requires a profile that supports VAE-only final decoding"
        )
    embeddings = encode_prompt(pipe, args, args.prompt) if args.count > 1 else None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for index in range(args.count):
        output = args.output
        if args.count > 1:
            output = output.with_stem(f"{output.stem}-{index + 1}")
        seed = args.seed + index
        if args.save_latents:
            latent = render(
                pipe, args, args.prompt, seed, embeddings, output_type="latent"
            )
            image = decode_latent(pipe.vae, latent, args.profile.family)
            save_file(
                {"latent": latent.cpu().contiguous()},
                output.with_suffix(".safetensors"),
                metadata=latent_metadata(args.profile, args.width, args.height),
            )
        else:
            image, elapsed = timed_render(pipe, args, args.prompt, seed, embeddings)
        image.save(output)
        print(output if args.save_latents else f"{output}: {elapsed:.0f} ms")


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(description=__doc__, prog=prog)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list-models", help="list built-in model profiles")
    run = commands.add_parser("generate", help="generate images")
    run.add_argument("prompt")
    run.add_argument("--seed", type=int, default=47)
    run.add_argument(
        "--count",
        type=positive_int,
        default=1,
        help="vary the seed and reuse the same prompt encoding",
    )
    run.add_argument("--mode", choices=MODES, default="baseline")
    run.add_argument("--output", type=Path, default=Path("outputs/turbo.png"))
    run.add_argument(
        "--save-latents",
        action="store_true",
        help="save the denoised latent next to each image",
    )
    bench = commands.add_parser(
        "benchmark", help="compare presets against the original model"
    )
    bench.add_argument("--mode", choices=MODES, action="append")
    bench.add_argument("--warmups", type=positive_int, default=2)
    bench.add_argument("--repeats", type=positive_int, default=3)
    bench.add_argument("--output-dir", type=Path, default=Path("outputs/benchmark"))
    bench.add_argument(
        "--cases", type=Path, help="JSON array of {name, prompt, seed} cases"
    )
    bench.add_argument(
        "--reference",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="include an original-VAE reference when comparing modes",
    )
    for command in (run, bench):
        command.add_argument(
            "--model",
            default="sd-turbo",
            help="built-in model name or path to a TOML profile",
        )
        command.add_argument("--steps", type=positive_int)
        command.add_argument("--width", type=positive_int)
        command.add_argument("--height", type=positive_int)
        command.add_argument("--guidance-scale", type=float)
        command.add_argument(
            "--offload",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="load denoiser and text encoder layers onto MPS as needed",
        )
    final = commands.add_parser(
        "decode", help="render a saved latent with the original VAE"
    )
    final.add_argument("latent", type=Path)
    final.add_argument("--output", type=Path, default=Path("outputs/final.png"))
    final.add_argument(
        "--model", help="TOML profile for a custom model; built-in models are inferred"
    )
    for command in (run, bench, final):
        command.add_argument(
            "--offline",
            action="store_true",
            help="use local weights or the Hugging Face cache",
        )
        command.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    args = parser.parse_args(argv)
    if args.command == "list-models":
        for profile in MODELS.values():
            print(f"{profile.name:12} {profile.checkpoint.source}")
        return
    mps = torch.backends.mps.is_available()
    if args.device == "mps" and not mps:
        parser.error("PyTorch MPS is unavailable")
    args.device = torch.device(
        ("mps" if mps else "cpu") if args.device == "auto" else args.device
    )
    try:
        if args.command == "decode":
            decode(args)
            return
        args.profile = resolve_profile(args.model)
        if args.offload is None:
            original_vae = (
                args.reference
                or not args.mode
                or any("tiny-vae" not in mode for mode in args.mode)
                if args.command == "benchmark"
                else "tiny-vae" not in args.mode
            )
            args.offload = (
                args.device.type == "mps"
                and args.profile.family == "sdxl"
                and original_vae
            )
        if args.offload and args.device.type != "mps":
            parser.error("--offload requires MPS")
        for name in ("width", "height", "steps", "guidance_scale"):
            if getattr(args, name) is None:
                setattr(args, name, getattr(args.profile, name))
        validate_image_size(args.width, args.height)
        validate_guidance(args.guidance_scale)
        if args.command == "benchmark":
            args.cases = load_benchmark_cases(args.cases)
            benchmark(args)
        else:
            generate(args)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
