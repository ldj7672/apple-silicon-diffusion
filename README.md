# Few-step diffusion on Apple Silicon

Run and benchmark [SD-Turbo](https://huggingface.co/stabilityai/sd-turbo), [SDXL-Turbo](https://huggingface.co/stabilityai/sdxl-turbo), and compatible SD or SDXL checkpoints on PyTorch MPS. The default mode uses the checkpoint's original decoder. The `tiny-vae` mode uses a model-specific preview decoder, [TAESD](https://huggingface.co/madebyollin/taesd) for SD or [TAESDXL](https://huggingface.co/madebyollin/taesdxl) for SDXL.

## Setup

Use Python 3.12. The CLI selects MPS when available and also supports `--device cpu` for reference runs. The first run caches about 2.6 GB for SD-Turbo or 6.9 GB for SDXL-Turbo. With `--offline`, it uses local weights or an existing Hugging Face cache.

On MPS, resident modes load weights directly onto the device. For full SDXL decoding on the 16 GB MacBook Air, the CLI defaults to loading denoiser and text encoder layers as needed while keeping the decoder on MPS. Paired SDXL benchmarks use the same memory strategy for both decoders. Use `--offload` or `--no-offload` to select a strategy explicitly.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python turbo.py list-models
.venv/bin/python turbo.py generate "A research rover on a rocky shoreline"
```

## Preview a few seeds and finalize one image

```sh
.venv/bin/python turbo.py generate "A research rover on a rocky shoreline" \
  --model sdxl-turbo --mode tiny-vae --count 3 --seed 47 --save-latents --output outputs/rover.png
.venv/bin/python turbo.py decode outputs/rover-2.safetensors --output outputs/selected.png
```

The first command encodes the prompt once, uses a separate seed per image, and saves each denoised latent. The second command recognizes the built-in checkpoint from the latent metadata and uses the original VAE alone. Use the original decoder to reproduce baseline output. With either built-in profile, the default is one step at 512 × 512 and zero guidance. Set `--steps`, `--width`, `--height`, or `--guidance-scale` to experiment.

## Add a checkpoint profile

Use [example-profile.toml](example-profile.toml) as a template. Keep the declared family consistent with the checkpoint's Diffusers text-to-image pipeline, set the source to a Hub model ID or a local Diffusers directory, and specify the default generation settings. Local paths beginning with `./` or `../` resolve relative to the TOML file. The optional preview VAE section sets the checkpoint used by `tiny-vae`.

```sh
.venv/bin/python turbo.py generate "A ceramic teapot" --model example-profile.toml --width 384 --height 512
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

## Reproduce

```sh
.venv/bin/python turbo.py benchmark --model sd-turbo --repeats 5
.venv/bin/python turbo.py benchmark --model sdxl-turbo --mode tiny-vae --output-dir outputs/sdxl
.venv/bin/python turbo.py benchmark --model sdxl-turbo --mode tiny-vae --no-reference --output-dir outputs/sdxl-preview
```

The command saves raw timings, phase measurements, prompts and paired PNGs under `outputs/benchmark` by default. Supply `--cases` with a JSON array of objects containing `name`, `prompt`, and `seed` to benchmark your own inputs. The built-in checkpoint revisions are pinned in `profiles.py`.

```sh
.venv/bin/python -m unittest discover -s tests
```
