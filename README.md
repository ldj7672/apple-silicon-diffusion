# Apple Silicon Diffusion

Run FLUX.3 Image Klein and Qwen-Image 2.1 Turbo locally on Apple Silicon. Compare inference settings on a fixed prompt and seed, with paired images, phase timings and memory measurements. The same CLI runs SD-Turbo and SDXL-Turbo through PyTorch MPS.

## Quick start

From a checkout, use native Apple Silicon Python 3.12, CMake on `PATH`, and Xcode Command Line Tools. The Metal package installs the Hub client, NumPy and Pillow. The runtime is built once and goes in `~/.cache/silicon-diffusion`.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install .
source .venv/bin/activate
silicon-diffusion setup-metal
silicon-diffusion list-models
silicon-diffusion generate "A teal ceramic teapot in a sunlit studio" \
  --model flux3-klein --output outputs/flux3.png
```

The first generation downloads the model into the Hugging Face cache. Run `silicon-diffusion prefetch --model flux3-klein` to download ahead of time, then pass `--offline` to generate without network access.

## FLUX.3 and Qwen-Image 2.1 on Metal

| Profile | Denoising | Weights on disk |
| --- | --- | ---: |
| `flux3-klein` | 16 Euler steps, guidance 1 | about 6.1 GiB |
| `qwen-image-2.1-turbo` | 8 Euler steps, Qwen's Turbo sigma schedule, guidance 1 | about 9.0 GiB |

The profiles use a Q4 GGUF denoiser and Q4 Qwen3-VL text encoder with the corresponding full decoder. Each component is pinned to a Hub revision. The 512 × 512 default makes it possible to start within a laptop memory budget. The runtime maps model weights from disk and offloads inactive weights to host memory. [FLUX.3 runtime guide](https://github.com/leejet/stable-diffusion.cpp/blob/master/docs/models/flux3.md) · [Qwen-Image 2.1 runtime guide](https://github.com/leejet/stable-diffusion.cpp/blob/master/docs/models/qwen_image_2.1.md)

```sh
silicon-diffusion generate "A ceramic teapot in a sunlit studio" \
  --model qwen-image-2.1-turbo --output outputs/qwen21.png
silicon-diffusion benchmark "A ceramic teapot in a sunlit studio" \
  --model flux3-klein --offline --repeats 2 --output-dir outputs/flux3-benchmark
```

The benchmark alternates baseline and denoiser Flash Attention with the same seed, prompt and settings. It saves paired PNGs and a JSON report with process wall time, runtime stage timings when available, macOS memory counters and mean absolute pixel difference. Each sample launches its own process, so wall time includes loading weights. The runtime build is pinned to stable-diffusion.cpp revision `5fdf590e4aa4`. Use `--binary` for a different compatible build, or pass `--diffusion`, `--encoder` or `--vae` to substitute local weights.

Qwen-Image 2.1 Turbo also supports a preview decoder. Use `generate --tiny-vae` for TAEQI2.1 or `benchmark --compare tiny-vae` to compare it against the original decoder. A custom Metal recipe can specify matching `tiny_vae` weights. [TAEQI2.1 model](https://huggingface.co/madebyollin/taeqi2_1)

For a compatible Euler recipe with a GGUF text encoder, pass a TOML file to `--model`. Relative weights resolve from the TOML file's directory. You can also use a table with a Hub `repo`, `revision` and `filename` for any of the three weights.

```toml
steps = 16
diffusion = "./weights/denoiser.gguf"
encoder = "./weights/text-encoder.gguf"
vae = "./weights/decoder.safetensors"
```

Add `sigmas = "qwen-image-2.1-turbo"` for a recipe that uses the Qwen-Image 2.1 Turbo schedule.

## SD and SDXL on PyTorch MPS

`turbo.py` uses the checkpoint's original decoder by default. The `tiny-vae` mode uses [TAESD](https://huggingface.co/madebyollin/taesd) for SD or [TAESDXL](https://huggingface.co/madebyollin/taesdxl) for SDXL.

Use Python 3.12. The CLI selects MPS when available and also supports `--device cpu` for reference runs. The first run caches about 2.6 GB for SD-Turbo or 6.9 GB for SDXL-Turbo. With `--offline`, it uses local weights or an existing Hugging Face cache.

On MPS, resident modes load weights directly onto the device. For full SDXL decoding on the 16 GB MacBook Air, the CLI defaults to loading denoiser and text encoder layers as needed while keeping the decoder on MPS. Paired SDXL benchmarks use the same memory strategy for both decoders. Use `--offload` or `--no-offload` to select a strategy explicitly.

```sh
python -m pip install '.[mps]'
silicon-diffusion generate "A research rover on a rocky shoreline" --model sd-turbo
```

## Preview a few seeds and finalize one image

```sh
silicon-diffusion generate "A research rover on a rocky shoreline" \
  --model sdxl-turbo --mode tiny-vae --count 3 --seed 47 --save-latents --output outputs/rover.png
silicon-diffusion decode outputs/rover-2.safetensors --output outputs/selected.png
```

The first command encodes the prompt once, uses a separate seed per image, and saves each denoised latent. The second command recognizes the built-in checkpoint from the latent metadata and uses the original VAE alone. Use the original decoder to reproduce baseline output. With either built-in profile, the default is one step at 512 × 512 and zero guidance. Set `--steps`, `--width`, `--height`, or `--guidance-scale` to experiment.

## Add a checkpoint profile

Use [example-profile.toml](example-profile.toml) as a template. Keep the declared family consistent with the checkpoint's Diffusers text-to-image pipeline, set the source to a Hub model ID or a local Diffusers directory, and specify the default generation settings. Local paths beginning with `./` or `../` resolve relative to the TOML file. The optional preview VAE section sets the checkpoint used by `tiny-vae`.

```sh
silicon-diffusion generate "A ceramic teapot" --backend mps --model example-profile.toml \
  --width 384 --height 512
```

For custom checkpoints, pass the same TOML profile to `decode --model`. Latent metadata records the checkpoint, revision, family, and image size used to produce it.

## SD-Turbo on an M3 MacBook Air

Apple M3, 16 GB, macOS 15.5, PyTorch 2.15.0 and Diffusers 0.43.0. Each median covers 15 warm images across three paired prompts and seeds. Generation uses FP16, 512 × 512, one denoising step and a guidance scale of zero. End-to-end timing starts after warmup and measures prompt encoding, denoising, decoding and conversion to an image. Stage measurements synchronize MPS separately.

| Mode | Median time per image | Median VAE time |
| --- | ---: | ---: |
| Original VAE | 1,029 ms | 713 ms |
| TAESD | 384 ms | 48 ms |
| Original VAE, channels-last | 1,189 ms | 775 ms |
| TAESD, channels-last | 454 ms | 45 ms |

TAESD reduced total latency by 63% on this run. Its pixel PSNR against the baseline ranged from 22.4 to 29.3 dB across the three examples. Use the paired PNGs to inspect changes in image details.

For six seeds on one prompt, caching its encoding changed TAESD's median generation time from 375 ms to 332 ms, with pixel-identical output for each pair. Decoding the saved latents with the original VAE reproduced the baseline pixels for all three benchmark prompts.

On the same Mac, isolated SDXL-Turbo decoding of one saved 512 × 512 latent took a median of 892 ms with the original decoder and 49 ms with TAESDXL over five alternating runs. The preview measured 33.3 dB PSNR against the full decode. The original VAE reproduced the complete pipeline's pixels for that latent.

## Reproduce

```sh
silicon-diffusion benchmark --model sd-turbo --repeats 5
silicon-diffusion benchmark --model sdxl-turbo --mode tiny-vae --output-dir outputs/sdxl
silicon-diffusion benchmark --model sdxl-turbo --mode tiny-vae --no-reference --output-dir outputs/sdxl-preview
```

The command saves raw timings, phase measurements, prompts and paired PNGs under `outputs/benchmark` by default. Supply `--cases` with a JSON array of objects containing `name`, `prompt`, and `seed` to benchmark your own inputs. The built-in checkpoint revisions are pinned in `silicon_diffusion/profiles.py`.

```sh
.venv/bin/python -m unittest discover -s tests
```
