"""Train the channel's paper-cutout style LoRA for Z-Image Turbo on Modal (ostris ai-toolkit + training adapter v2).

    modal run tools/train_style_lora.py --steps 2000

Dataset: assets/style_lora/ds/*.jpg + .txt captions (trigger word "pprcut style").
Output: weights stay on the Modal volume at /models/lora_runs/pprcut_style/ (too big for git); sample images go to assets/style_lora/samples/.
"""
import io, os, time
from pathlib import Path

import modal

app = modal.App("history-style-lora")
vol = modal.Volume.from_name("history-models", create_if_missing=True)
CACHE = "/models"
ROOT = Path(__file__).resolve().parent.parent
DS = ROOT / "assets" / "style_lora" / "ds"

image = (
    modal.Image.from_registry("ostris/aitoolkit:latest", setup_dockerfile_commands=["RUN ln -sf /usr/bin/python3 /usr/local/bin/python || true"])
    .env({"HF_HOME": f"{CACHE}/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1", "DISABLE_TELEMETRY": "YES", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(str(DS), remote_path="/data/ds")
)

SAMPLES = [
    "pprcut style, a Mamluk commander in a white turban and gold helmet on a cream horse on a brown hill, three soldiers with round shields and red flags behind him, layered cut paper and felt illustration",
    "pprcut style, a medieval pope on a golden throne pointing angrily at a skeleton in red robes sitting on a wooden chair, layered cut paper and felt illustration",
    "pprcut style, Napoleon in a bicorne hat looking at a map with a worried expression, layered cut paper and felt illustration",
]


def config(steps: int) -> dict:
    return {"job": "extension", "config": {"name": "pprcut_style", "process": [{
        "type": "diffusion_trainer", "training_folder": f"{CACHE}/lora_runs", "device": "cuda:0",
        "trigger_word": "pprcut style",
        "network": {"type": "lora", "linear": 32, "linear_alpha": 32},
        "save": {"dtype": "bf16", "save_every": 500, "max_step_saves_to_keep": 4, "push_to_hub": False},
        "datasets": [{"folder_path": "/data/ds", "caption_ext": "txt", "caption_dropout_rate": 0.05,
                      "cache_latents_to_disk": True, "resolution": [768, 1024]}],
        "train": {"batch_size": 1, "steps": steps, "gradient_accumulation_steps": 1, "train_unet": True,
                  "train_text_encoder": False, "gradient_checkpointing": True, "noise_scheduler": "flowmatch",
                  "timestep_type": "weighted", "optimizer": "adamw8bit", "lr": 1e-4, "dtype": "bf16",
                  "ema_config": {"use_ema": False}},
        "model": {"name_or_path": "Tongyi-MAI/Z-Image-Turbo", "arch": "zimage:turbo",
                  "assistant_lora_path": "ostris/zimage_turbo_training_adapter/zimage_turbo_training_adapter_v2.safetensors",
                  "quantize": False, "quantize_te": False, "low_vram": False},
        "sample": {"sampler": "flowmatch", "sample_every": 500, "width": 1344, "height": 768, "prompts": SAMPLES,
                   "seed": 42, "walk_seed": False, "guidance_scale": 1, "sample_steps": 9},
    }]}, "meta": {"name": "pprcut_style", "version": "1.0"}}


@app.function(image=image, gpu="L40S", volumes={CACHE: vol}, timeout=3 * 60 * 60)
def train(steps: int) -> dict:
    import subprocess, yaml, glob, shutil
    os.system("nvidia-smi --query-gpu=name,driver_version --format=csv")
    import torch; print("torch", torch.__version__, "cuda ok:", torch.cuda.is_available(), flush=True)
    run = f"{CACHE}/lora_runs/pprcut_style"
    shutil.rmtree(run, ignore_errors=True)
    Path("/tmp/cfg.yaml").write_text(yaml.safe_dump(config(steps), sort_keys=False))
    t0 = time.time()
    r = subprocess.run(["python", "run.py", "/tmp/cfg.yaml"], cwd="/app/ai-toolkit")
    vol.commit()
    print(f"training exit {r.returncode} after {(time.time()-t0)/60:.1f} min", flush=True)
    out = {}
    print("weights kept on the Modal volume:", glob.glob(f"{run}/*.safetensors"), flush=True)
    for f in glob.glob(f"{run}/samples/*"):
        out[f[len(run) + 1:]] = open(f, "rb").read()
    if r.returncode:
        raise RuntimeError(f"ai-toolkit failed ({r.returncode}); got {list(out)}")
    return out


@app.local_entrypoint()
def main(steps: int = 2000):
    files = train.remote(steps)
    dst = ROOT / "assets" / "style_lora"
    (dst / "samples").mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        p = dst / "samples" / Path(name).name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        print("saved", p.relative_to(ROOT), len(data) // 1024, "KB")
