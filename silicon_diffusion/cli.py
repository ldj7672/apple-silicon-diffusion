"""Dispatch models to the Metal GGUF and Diffusers backends."""

import argparse
import importlib.util
import sys

from . import metal, profiles
from .runtime import setup_main

COMMANDS = {
    "list-models": "List built-in profiles and backends",
    "setup-metal": "Build the pinned stable-diffusion.cpp runtime",
    "prefetch": "Cache the components for a Metal profile",
    "generate": "Generate images from a text prompt",
    "benchmark": "Measure latency and inspect paired images",
    "decode": "Decode a saved Diffusers latent",
}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        prog="silicon-diffusion",
        description="Run and benchmark few-step image diffusion on Apple Silicon.",
    )
    subcommands = parser.add_subparsers(dest="command", required=True)
    for command, description in COMMANDS.items():
        subcommands.add_parser(
            command, help=description, add_help=command == "list-models"
        )
    if not argv or argv[0] not in COMMANDS:
        parser.parse_args(argv)
        return

    command, *remaining = argv
    if command == "setup-metal":
        setup_main(remaining)
        return
    if command == "list-models":
        parser.parse_args(argv)
        for name, model in metal.MODELS.items():
            print(f"{name:21} metal  {model.steps:2} steps  {model.diffusion.repo}")
        for name, profile in profiles.MODELS.items():
            print(
                f"{name:21} mps    {profile.steps:2} steps  {profile.checkpoint.source}"
            )
        return

    options = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    options.add_argument("--backend", choices=("metal", "mps"))
    options.add_argument("--model")
    selection, remaining = options.parse_known_args(remaining)
    model = selection.model
    expected = None
    if model in metal.MODELS or command == "prefetch":
        expected = "metal"
    if model in profiles.MODELS or command == "decode":
        if expected == "metal":
            parser.error(f"{command} is unavailable for the selected model")
        expected = "mps"
    if expected and selection.backend and expected != selection.backend:
        parser.error(f"{model or command} requires the {expected} backend")
    backend = selection.backend or expected or "metal"
    if model is not None:
        remaining = [f"--model={model}", *remaining]
    if backend == "metal":
        metal.main([command, *remaining], prog=parser.prog)
    else:
        if any(
            importlib.util.find_spec(name) is None for name in ("torch", "diffusers")
        ):
            parser.error(
                "Install the Diffusers backend with python -m pip install '.[mps]'"
            )
        from . import mps

        mps.main([command, *remaining], prog=parser.prog)
