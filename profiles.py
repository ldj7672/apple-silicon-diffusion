"""Checkpoint profiles for the text-to-image runner."""

import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Checkpoint:
    source: str
    revision: str | None = None
    variant: str | None = None

    def load_kwargs(self) -> dict:
        return {"revision": self.revision, "variant": self.variant}


@dataclass(frozen=True)
class ModelProfile:
    name: str
    family: str
    checkpoint: Checkpoint
    preview_vae: Checkpoint | None = None
    scheduler: str = "checkpoint"
    width: int = 512
    height: int = 512
    steps: int = 1
    guidance_scale: float = 0.0

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Profile name must be a nonempty string")
        if self.family not in ("sd", "sdxl"):
            raise ValueError("Model family must be sd or sdxl")
        if self.scheduler not in ("checkpoint", "euler-ancestral-trailing"):
            raise ValueError("Scheduler must be checkpoint or euler-ancestral-trailing")
        validate_image_size(self.width, self.height)
        if type(self.steps) is not int or self.steps < 1:
            raise ValueError("Denoising steps must be a positive integer")
        validate_guidance(self.guidance_scale)


def validate_image_size(width, height):
    if any(
        type(value) is not int or value <= 0 or value % 8 for value in (width, height)
    ):
        raise ValueError("Width and height must be positive multiples of 8")


def validate_guidance(scale):
    if type(scale) not in (int, float) or not 0 <= scale < float("inf"):
        raise ValueError("Guidance scale must be finite and nonnegative")


MODELS = {
    "sd-turbo": ModelProfile(
        name="sd-turbo",
        family="sd",
        checkpoint=Checkpoint(
            "stabilityai/sd-turbo", "b261bac6fd2cf515557d5d0707481eafa0485ec2", "fp16"
        ),
        preview_vae=Checkpoint(
            "madebyollin/taesd", "614f76814bbe30edbe2e627ace1c2234c81a2c0e"
        ),
    ),
    "sdxl-turbo": ModelProfile(
        name="sdxl-turbo",
        family="sdxl",
        checkpoint=Checkpoint(
            "stabilityai/sdxl-turbo", "71153311d3dbb46851df1931d3ca6e939de83304", "fp16"
        ),
        preview_vae=Checkpoint(
            "madebyollin/taesdxl", "b20258aaef75ef61e659c1e0f14f251cf0ad153e"
        ),
        scheduler="euler-ancestral-trailing",
    ),
}


def read_checkpoint(config: dict, directory: Path) -> Checkpoint:
    checkpoint = Checkpoint(**config)
    if not isinstance(checkpoint.source, str) or not checkpoint.source.strip():
        raise ValueError("Checkpoint source must be a Hub ID or directory")
    if checkpoint.source.startswith((".", "/", "~")):
        source = (directory / Path(checkpoint.source).expanduser()).resolve()
        return Checkpoint(str(source), checkpoint.revision, checkpoint.variant)
    return checkpoint


def resolve_profile(model: str) -> ModelProfile:
    if model in MODELS:
        return MODELS[model]
    path = Path(model).expanduser()
    if path.suffix.lower() != ".toml":
        raise ValueError(
            f"Unknown model {model!r}. Choose {', '.join(MODELS)} or a TOML profile."
        )
    try:
        with path.open("rb") as file:
            config = tomllib.load(file)
        checkpoint = read_checkpoint(config.pop("checkpoint"), path.parent)
        preview = config.pop("preview_vae", None)
        return ModelProfile(
            checkpoint=checkpoint,
            preview_vae=read_checkpoint(preview, path.parent)
            if preview is not None
            else None,
            **config,
        )
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid model profile {path}: {error}") from error


def latent_metadata(profile: ModelProfile, width: int, height: int) -> dict[str, str]:
    return {
        "format": "apple-silicon-diffusion/1",
        "model": profile.checkpoint.source,
        "revision": profile.checkpoint.revision or "",
        "variant": profile.checkpoint.variant or "",
        "family": profile.family,
        "width": str(width),
        "height": str(height),
    }


def resolve_latent_profile(
    metadata: dict | None, model: str | None
) -> tuple[ModelProfile, int, int]:
    if not metadata:
        raise ValueError("Missing SD latent metadata")
    legacy = MODELS["sd-turbo"]
    if metadata == {
        "model": legacy.checkpoint.source,
        "revision": legacy.checkpoint.revision,
    }:
        metadata = latent_metadata(legacy, 512, 512)
    if metadata.get("format") != "apple-silicon-diffusion/1":
        raise ValueError("Unknown SD latent format")
    try:
        size = int(metadata["width"]), int(metadata["height"])
        validate_image_size(*size)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Invalid latent image dimensions") from error

    def matches(profile):
        expected = latent_metadata(profile, *size)
        return all(
            metadata.get(key) == expected[key]
            for key in ("model", "revision", "variant", "family")
        )

    if model is not None:
        profile = resolve_profile(model)
        if not matches(profile):
            raise ValueError(
                "The selected model does not match the latent's originating checkpoint"
            )
    else:
        profile = next((value for value in MODELS.values() if matches(value)), None)
        if profile is None:
            raise ValueError(
                "Specify --model with the TOML profile used to produce this latent"
            )
    return profile, *size
