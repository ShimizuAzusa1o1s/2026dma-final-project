"""Generate B0 images with the released DiffQRCoder pipeline and keep both stages.

The script calls `_run_stage1` and `_run_stage2` with the same arguments that
`DiffQRCoderPipeline.__call__` passes, because `__call__` discards the stage-1
image. The `diffqrcoder` package stays unchanged (decision D2).

Outputs, per split, in `<output_dir>/<split>/`:
    <id>_stage1.png, <id>_final.png, and manifest.jsonl with timing and memory.
"""

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
from diffusers import ControlNetModel, DDIMScheduler
from diffusers.utils import load_image
from diffusers.utils.torch_utils import randn_tensor
from huggingface_hub import hf_hub_download
from PIL import Image
from torchvision.transforms.functional import to_pil_image

from diffqrcoder import DiffQRCoderPipeline


def load_pipeline(config: dict[str, Any], device: str) -> DiffQRCoderPipeline:
    """Build the pipeline as `run_diffqrcoder.py` does, from cached weights."""
    controlnet = ControlNetModel.from_pretrained(
        config["controlnet"]["repo"],
        subfolder=config["controlnet"]["subfolder"],
        torch_dtype=torch.float16,
    )
    sd_path = hf_hub_download(config["sd"]["repo"], config["sd"]["file"])
    pipe = DiffQRCoderPipeline.from_single_file(
        sd_path,
        controlnet=controlnet,
        torch_dtype=torch.float16,
    )
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    return pipe.to(device)


def initial_latent(
    pipe: DiffQRCoderPipeline,
    qrcode: Image.Image,
    generator: torch.Generator,
) -> torch.Tensor:
    """Draw one z_T with the shape that `prepare_latents` would use.

    The pipeline crops the condition image to a multiple of the VAE scale factor,
    so a 740 px code gives a 736 px image and a 92 x 92 latent.
    """
    factor = pipe.vae_scale_factor
    height = qrcode.height // factor
    width = qrcode.width // factor
    shape = (1, pipe.unet.config.in_channels, height, width)
    # prepare_latents multiplies a given latent by init_noise_sigma itself
    return randn_tensor(
        shape, generator=generator, device=pipe.device, dtype=torch.float16
    )


def generate_one(
    pipe: DiffQRCoderPipeline,
    config: dict[str, Any],
    prompt: str,
    qrcode: Image.Image,
    seed: int,
) -> tuple[Image.Image, Image.Image, dict[str, float]]:
    """Run both stages for one prompt and seed.

    Returns:
        The stage-1 image, the final image, and the timing and memory record.
    """
    generator = torch.Generator(device=pipe.device).manual_seed(seed)
    # D11: one z_T for both stages. Without it, each stage draws its own noise
    # from the generator, as the released `__call__` does.
    latents = None
    if config["shared_latent"]:
        latents = initial_latent(pipe, qrcode, generator)

    shared = {
        "prompt": prompt,
        "qrcode": qrcode,
        "num_inference_steps": config["num_inference_steps"],
        "negative_prompt": config["negative_prompt"],
        "generator": generator,
        "latents": latents,
        "controlnet_conditioning_scale": config["controlnet_conditioning_scale"],
    }

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    # `__call__` runs under no_grad (pipeline_diffqrcoder.py:503), and stage 2
    # enables grad only inside its guidance loops. Without this context, the
    # final decode keeps the graph and postprocess fails.
    with torch.no_grad():
        stage1 = pipe._run_stage1(**shared, output_type="pt", return_dict=False)
        torch.cuda.synchronize()
        middle = time.perf_counter()
        # `__call__` does not pass srmpgd_lr, so it stays at its default here too
        final = pipe._run_stage2(
            **shared,
            qrcode_module_size=config["module_size"],
            qrcode_padding=config["padding"],
            ref_image=stage1.images,
            output_type="pil",
            return_dict=True,
            scanning_robust_guidance_scale=config["scanning_robust_guidance_scale"],
            perceptual_guidance_scale=config["perceptual_guidance_scale"],
            srmpgd_num_iteration=config["srmpgd_num_iteration"],
        )
        torch.cuda.synchronize()
        end = time.perf_counter()

    record = {
        "stage1_s": round(middle - start, 2),
        "stage2_s": round(end - middle, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
    }
    stage1_image = to_pil_image(stage1.images[0].float().clamp(0, 1).cpu())
    return stage1_image, final.images[0], record


def examples(config: dict[str, Any], split: str) -> list[tuple[str, str, int]]:
    """List the (prompt ID, prompt, seed) triples of one split, in a fixed order."""
    prompts = json.loads(Path(config["prompts"]).read_text())[split]
    rows = [
        (prompt_id, prompt, seed)
        for prompt_id, prompt in prompts.items()
        for seed in config["seeds"]
    ]
    if config["limit"] is not None:
        rows = rows[: config["limit"]]
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--split", required=True, help="one of the config's splits")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    if args.split not in config["splits"]:
        parser.error(f"--split {args.split!r} is not in {config['splits']}")
    out_dir = args.output_dir / args.split
    out_dir.mkdir(parents=True, exist_ok=True)

    pipe = load_pipeline(config, args.device)
    qrcode = load_image(config["qrcode"])

    with open(out_dir / "manifest.jsonl", "w") as manifest:
        for prompt_id, prompt, seed in examples(config, args.split):
            # Underscores, because the ID starts every output file name
            example_id = f"{prompt_id}_s{seed}"
            stage1, final, record = generate_one(pipe, config, prompt, qrcode, seed)
            stage1.save(out_dir / f"{example_id}_stage1.png")
            final.save(out_dir / f"{example_id}_final.png")
            row = {"id": example_id, "prompt_id": prompt_id, "seed": seed, **record}
            manifest.write(json.dumps(row) + "\n")
            manifest.flush()
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
