"""Run and benchmark the original SD-Turbo checkpoint on Apple Silicon."""

import argparse
import gc
import json
import math
import platform
import statistics
import subprocess
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import diffusers
import numpy as np
import torch
from diffusers import AutoencoderKL, AutoencoderTiny, StableDiffusionPipeline
from diffusers.image_processor import VaeImageProcessor
from safetensors import safe_open
from safetensors.torch import save_file


MODEL_ID = "stabilityai/sd-turbo"
MODEL_REVISION = "b261bac6fd2cf515557d5d0707481eafa0485ec2"
VAE_ID = "madebyollin/taesd"
VAE_REVISION = "614f76814bbe30edbe2e627ace1c2234c81a2c0e"
MODES = ("baseline", "channels-last", "tiny-vae", "channels-last+tiny-vae")
CASES = (
    ("rover", "A small yellow research rover on a rocky shoreline, editorial photograph", 47),
    ("ceramic", "Studio photograph of an indigo ceramic teapot on a warm cream background", 83),
    ("forest", "A winding wooden path through a foggy redwood forest, soft morning light", 121),
)


def load_pipeline(mode: str, offline: bool) -> StableDiffusionPipeline:
    pipe = StableDiffusionPipeline.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        variant="fp16",
        dtype=torch.float16,
        use_safetensors=True,
        local_files_only=offline,
        requires_safety_checker=False,
    )
    if "tiny-vae" in mode:
        pipe.vae = AutoencoderTiny.from_pretrained(
            VAE_ID,
            revision=VAE_REVISION,
            dtype=torch.float16,
            use_safetensors=True,
            local_files_only=offline,
        )
    pipe.to("mps")
    if "channels-last" in mode:
        pipe.unet.to(memory_format=torch.channels_last)
        pipe.vae.to(memory_format=torch.channels_last)
    pipe.set_progress_bar_config(disable=True)
    return pipe


@torch.inference_mode()
def encode_prompt(pipe: StableDiffusionPipeline, prompt: str) -> torch.Tensor:
    embeddings, _ = pipe.encode_prompt(
        prompt,
        device=torch.device("mps"),
        num_images_per_prompt=1,
        do_classifier_free_guidance=False,
    )
    return embeddings


@torch.inference_mode()
def render(pipe: StableDiffusionPipeline, prompt: str, seed: int, steps: int, embeddings=None, output_type="pil"):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return pipe(
        prompt if embeddings is None else None,
        prompt_embeds=embeddings,
        width=512,
        height=512,
        num_inference_steps=steps,
        guidance_scale=0.0,
        generator=generator,
        output_type=output_type,
    ).images


def timed_render(pipe, prompt, seed, steps, embeddings=None):
    torch.mps.synchronize()
    start = perf_counter()
    image = render(pipe, prompt, seed, steps, embeddings)[0]
    torch.mps.synchronize()
    return image, (perf_counter() - start) * 1000


@contextmanager
def profile_stages(pipe, stage_ms):
    methods = (
        (pipe, "encode_prompt", "text_encoder"),
        (pipe.unet, "forward", "unet"),
        (pipe.vae, "decode", "vae_decode"),
    )
    originals = []

    def timed(method, name):
        def wrapper(*args, **kwargs):
            torch.mps.synchronize()
            start = perf_counter()
            result = method(*args, **kwargs)
            torch.mps.synchronize()
            stage_ms[name] = stage_ms.get(name, 0.0) + (perf_counter() - start) * 1000
            return result

        return wrapper

    try:
        for owner, attribute, stage in methods:
            method = getattr(owner, attribute)
            originals.append((owner, attribute, method))
            setattr(owner, attribute, timed(method, stage))
        yield
    finally:
        for owner, attribute, method in originals:
            setattr(owner, attribute, method)


def compare_images(reference, candidate):
    delta = np.asarray(reference, dtype=np.float32) - np.asarray(candidate, dtype=np.float32)
    mse = float(np.mean(delta**2))
    return {
        "pixel_mae": float(np.mean(np.abs(delta))),
        "psnr_db": 10 * math.log10(255**2 / mse) if mse else None,
        "identical": mse == 0,
    }


def benchmark_mode(mode, args, reference):
    pipe = load_pipeline(mode, args.offline)
    torch.mps.synchronize()
    model_mib = torch.mps.current_allocated_memory() / 2**20
    for _ in range(args.warmups):
        render(pipe, CASES[0][1], CASES[0][2], args.steps)

    samples = {name: [] for name, _, _ in CASES}
    images = {}
    for _ in range(args.repeats):
        for name, prompt, seed in CASES:
            images[name], elapsed = timed_render(pipe, prompt, seed, args.steps)
            samples[name].append(elapsed)
    stages = []
    for _, prompt, seed in CASES:
        per_image = {}
        with profile_stages(pipe, per_image):
            render(pipe, prompt, seed, args.steps)
        stages.append(per_image)
    median = statistics.median(value for group in samples.values() for value in group)
    result = {
        "median_ms": median,
        "mps_tensor_mib_after_load": model_mib,
        "samples_ms": samples,
        "stage_median_ms": {name: statistics.median(s[name] for s in stages) for name in stages[0]},
        "image_comparison": {name: compare_images(reference[name], img) for name, img in images.items()} if reference else {},
    }
    for name, image in images.items():
        pixels = np.asarray(image)
        if pixels.shape != (512, 512, 3) or not np.ptp(pixels):
            raise RuntimeError(f"Unexpected image from {mode} for {name}")
        image.save(args.output_dir / f"{name}-{mode}.png")
    print(f"{mode}: median {median:.0f} ms/image", flush=True)
    del pipe
    gc.collect()
    torch.mps.empty_cache()
    return result, images


def benchmark(args):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results, reference = {}, {}
    for mode in dict.fromkeys(["baseline", *(args.mode or MODES)]):
        results[mode], images = benchmark_mode(mode, args, reference)
        if mode == "baseline":
            reference = images
    report = {
        "chip": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
        "macos": platform.mac_ver()[0],
        "torch": torch.__version__,
        "diffusers": diffusers.__version__,
        "model": MODEL_ID,
        "revision": MODEL_REVISION,
        "steps": args.steps,
        "warmups": args.warmups,
        "repeats_per_prompt": args.repeats,
        "cases": [{"name": n, "prompt": p, "seed": s} for n, p, s in CASES],
        "results": results,
    }
    (args.output_dir / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


@torch.inference_mode()
def decode_latent(vae, latent):
    decoded = vae.decode(latent / vae.config.scaling_factor, return_dict=False)[0]
    return VaeImageProcessor().postprocess(decoded, output_type="pil")[0]


def decode(args):
    with safe_open(args.latent, framework="pt", device="cpu") as saved:
        if saved.metadata() != {"model": MODEL_ID, "revision": MODEL_REVISION}:
            raise ValueError("The file must contain a latent saved by this SD-Turbo pipeline")
        latent = saved.get_tensor("latent")
    if latent.shape != (1, 4, 64, 64) or latent.dtype != torch.float16:
        raise ValueError("Expected one 512×512 SD-Turbo FP16 latent")
    vae = AutoencoderKL.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        subfolder="vae",
        variant="fp16",
        dtype=torch.float16,
        use_safetensors=True,
        local_files_only=args.offline,
    ).to("mps")
    image = decode_latent(vae, latent.to("mps"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    image.save(args.output)
    print(args.output)


def generate(args):
    pipe = load_pipeline(args.mode, args.offline)
    embeddings = encode_prompt(pipe, args.prompt) if args.count > 1 else None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for index in range(args.count):
        output = args.output
        if args.count > 1:
            output = output.with_stem(f"{output.stem}-{index + 1}")
        seed = args.seed + index
        if args.save_latents:
            latent = render(pipe, args.prompt, seed, args.steps, embeddings, output_type="latent")
            image = decode_latent(pipe.vae, latent)
            save_file(
                {"latent": latent.cpu().contiguous()},
                output.with_suffix(".safetensors"),
                metadata={"model": MODEL_ID, "revision": MODEL_REVISION},
            )
        else:
            image, elapsed = timed_render(pipe, args.prompt, seed, args.steps, embeddings)
        image.save(output)
        print(output if args.save_latents else f"{output}: {elapsed:.0f} ms")


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("generate", help="generate one 512×512 image")
    run.add_argument("prompt")
    run.add_argument("--seed", type=int, default=47)
    run.add_argument("--count", type=positive_int, default=1, help="vary the seed and reuse the same prompt encoding")
    run.add_argument("--mode", choices=MODES, default="baseline")
    run.add_argument("--output", type=Path, default=Path("outputs/turbo.png"))
    run.add_argument("--save-latents", action="store_true", help="save the denoised latent next to each image")
    bench = commands.add_parser("benchmark", help="compare presets against the original model")
    bench.add_argument("--mode", choices=MODES, action="append")
    bench.add_argument("--warmups", type=positive_int, default=2)
    bench.add_argument("--repeats", type=positive_int, default=3)
    bench.add_argument("--output-dir", type=Path, default=Path("outputs/benchmark"))
    for command in (run, bench):
        command.add_argument("--steps", type=positive_int, default=1)
        command.add_argument("--offline", action="store_true", help="use models already in the Hugging Face cache")
    final = commands.add_parser("decode", help="render a saved latent with the original VAE")
    final.add_argument("latent", type=Path)
    final.add_argument("--output", type=Path, default=Path("outputs/final.png"))
    final.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if not torch.backends.mps.is_available():
        parser.error("This project requires PyTorch with MPS on Apple Silicon.")
    if args.command == "benchmark":
        benchmark(args)
    elif args.command == "decode":
        decode(args)
    else:
        generate(args)


if __name__ == "__main__":
    main()
