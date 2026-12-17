import importlib.util
import json
import os
import secrets
import sys
from pathlib import Path


MODEL_ID = "segmind/tiny-sd"
REQUIRED_MODULES = (
    "torch",
    "diffusers",
    "transformers",
    "accelerate",
    "huggingface_hub",
    "PIL",
)


def emit(payload):
    print(json.dumps(payload), flush=True)


def missing_modules():
    return [name for name in REQUIRED_MODULES if importlib.util.find_spec(name) is None]


def runtime_setup_message():
    return (
        "The local image runtime is not installed. Run "
        "python -m pip install -r image-requirements.txt, then restart RXAA LLM."
    )


def cached_model_path():
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        return snapshot_download(MODEL_ID, local_files_only=True)
    except LocalEntryNotFoundError:
        return None


def model_is_downloaded():
    return cached_model_path() is not None


def get_status():
    missing = missing_modules()
    if missing:
        return {
            "ok": True,
            "model": MODEL_ID,
            "runtime_available": False,
            "model_downloaded": False,
            "error": runtime_setup_message() + " Missing: " + ", ".join(missing) + ".",
        }
    return {
        "ok": True,
        "model": MODEL_ID,
        "runtime_available": True,
        "model_downloaded": model_is_downloaded(),
    }


def download_model():
    missing = missing_modules()
    if missing:
        raise RuntimeError(runtime_setup_message() + " Missing: " + ", ".join(missing) + ".")

    from huggingface_hub import snapshot_download

    snapshot_download(MODEL_ID)
    return {
        "ok": True,
        "model": MODEL_ID,
        "model_downloaded": True,
    }


def generate_image(payload):
    missing = missing_modules()
    if missing:
        raise RuntimeError(runtime_setup_message() + " Missing: " + ", ".join(missing) + ".")

    prompt = payload.get("prompt")
    negative_prompt = payload.get("negative_prompt", "")
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 2000:
        raise ValueError("Prompt is required and must be 2000 characters or fewer.")
    if not isinstance(negative_prompt, str) or len(negative_prompt) > 2000:
        raise ValueError("Negative prompt must be 2000 characters or fewer.")

    import torch
    from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion import (
        StableDiffusionPipeline,
    )
    from huggingface_hub import snapshot_download
    from PIL import Image

    torch.set_num_threads(min(8, os.cpu_count() or 1))
    model_path = cached_model_path()
    if model_path is None:
        model_path = snapshot_download(MODEL_ID)
    pipeline = StableDiffusionPipeline.from_pretrained(
        model_path,
        torch_dtype=torch.float32,
        local_files_only=True,
    )
    pipeline.to("cpu")

    generator = torch.Generator(device="cpu")
    generator.manual_seed(secrets.randbits(32))
    with torch.inference_mode():
        output = pipeline(
            prompt=prompt.strip(),
            negative_prompt=negative_prompt.strip() or None,
            width=512,
            height=512,
            num_inference_steps=25,
            guidance_scale=7.5,
            generator=generator,
            output_type="pil",
            return_dict=True,
        )
    if isinstance(output, tuple):
        raise RuntimeError("The image model returned an unexpected tuple instead of image output.")
    generated_images = output.images
    if isinstance(generated_images, list):
        if not generated_images:
            raise RuntimeError("The image model returned no image.")
        image = generated_images[0]
    else:
        if generated_images.size == 0:
            raise RuntimeError("The image model returned no image.")
        image = Image.fromarray(generated_images[0])

    output_dir = Path(os.environ["RXAA_IMAGE_OUTPUT_DIR"])
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = secrets.token_hex(16) + ".png"
    image.save(output_dir / filename, format="PNG")
    return {
        "ok": True,
        "model": MODEL_ID,
        "filename": filename,
    }


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in {"status", "download", "generate"}:
        emit({"ok": False, "error": "Use the status, download, or generate action."})
        return 2

    action = sys.argv[1]
    try:
        payload = json.load(sys.stdin) if action == "generate" else {}
        if action == "status":
            result = get_status()
        elif action == "download":
            result = download_model()
        else:
            result = generate_image(payload)
        emit(result)
        return 0
    except Exception as error:
        emit({"ok": False, "error": str(error) or type(error).__name__})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
