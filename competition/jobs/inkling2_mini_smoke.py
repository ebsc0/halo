"""Modal smoke jobs for Inkling-2-Mini on the Halo 1.3.0 image: a few LoRA SFT steps of the shipped one-GPU recipe,
and a read of transformers' looped-model source. Both run the image's own Halo at /workspace, not this checkout.
From the root of the checkout: `modal run competition/jobs/inkling2_mini_smoke.py::main`, or `::loop_source`."""

import importlib.util
import subprocess
from pathlib import Path

import modal

RECIPE = "examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml"
LOOP_MODULE = "transformers.models.inkling2_loop.modeling_inkling2_loop"
SCRATCH = Path("/mnt/halo")

app = modal.App("halo-inkling2-mini-smoke")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": f"{SCRATCH}/hf",
            "HF_DATASETS_CACHE": f"{SCRATCH}/hf/datasets",
            "TMPDIR": f"{SCRATCH}/tmp",
            "HALO_DATA_ROOT": str(SCRATCH),
        }
    )
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(image=image, gpu="H200", cpu=16, memory=131072, volumes={str(SCRATCH): volume}, timeout=2 * 3600)
def train_steps(max_steps: int) -> int:
    """The return code of ``max_steps`` optimizer steps of the recipe on one H200, saving and evaluating nothing."""
    for subdir in ("hf/datasets", "tmp", "checkpoints"):
        (SCRATCH / subdir).mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        [
            "python",
            "scripts/training/sft.py",
            RECIPE,
            f"--max_steps={max_steps}",
            f"--output_dir={SCRATCH}/checkpoints/inkling2-mini-smoke",
            "--report_to=none",
            "--save_strategy=no",
            "--eval_strategy=no",
        ],
        cwd="/workspace",
        check=False,
    )
    volume.commit()
    return result.returncode


@app.function(image=image, timeout=600)
def read_loop_source() -> str:
    """The text of the image's transformers module that defines Inkling-2-Mini's looped forward."""
    return Path(importlib.util.find_spec(LOOP_MODULE).origin).read_text()


@app.local_entrypoint()
def main(max_steps: int = 4) -> None:
    if returncode := train_steps.remote(max_steps):
        raise SystemExit(returncode)


@app.local_entrypoint()
def loop_source(out: str = "/tmp/modeling_inkling2_loop.py") -> None:
    Path(out).write_text(read_loop_source.remote())
