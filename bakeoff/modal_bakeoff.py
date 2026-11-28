"""Image + voice bake-off on Modal (serverless GPUs, billed per second, free $30/month credit).

    modal run bakeoff/modal_bakeoff.py            # from the repo root (GitHub Actions does this)

Models are cached in the Modal Volume "history-models", so only the first run downloads them.
Every model runs in its own container in parallel; one failure never blocks the others.
Results are written locally to kout/{images,voices}/ and kout/status.json.
"""
import json, os, subprocess, time
from pathlib import Path

import modal

app = modal.App("history-bakeoff")
vol = modal.Volume.from_name("history-models", create_if_missing=True)
CACHE = "/models"
ENV = {"HF_HOME": f"{CACHE}/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1", "TORCH_HOME": f"{CACHE}/torch"}
GPU = "L4"          # 24 GB, $0.80/h
TIMEOUT = 45 * 60

base = modal.Image.debian_slim(python_version="3.11").apt_install("git", "ffmpeg", "libsndfile1", "sox").pip_install("hf_transfer", "huggingface_hub").env(ENV)

zimage_img = base.pip_install("torch==2.7.1", "git+https://github.com/huggingface/diffusers", "transformers", "accelerate", "sentencepiece", "pillow")
qwen_img = base.pip_install("torch==2.7.1", "torchaudio==2.7.1", "qwen-tts", "soundfile", "numpy")
higgs_img = base.run_commands(
    "GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://github.com/boson-ai/higgs-audio /opt/higgs",
    "cd /opt/higgs && pip install torch==2.7.1 torchaudio==2.7.1 && pip install -r requirements.txt && pip install -e .")
moss_img = base.run_commands(
    "GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://github.com/OpenMOSS/MOSS-TTS /opt/moss",
    'cd /opt/moss && pip install --extra-index-url https://download.pytorch.org/whl/cu128 -e ".[torch-runtime]"')
index_img = base.run_commands(
    "pip install uv",
    "GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://github.com/index-tts/index-tts /opt/index-tts",
    "cd /opt/index-tts && uv sync")

def _write_tmp(name, data: bytes):
    p = f"/tmp/{name}"
    open(p, "wb").write(data)
    return p

# ---------------------------------------------------------------- images
@app.function(image=zimage_img, gpu=GPU, volumes={CACHE: vol}, timeout=TIMEOUT)
def zimage(shots: list) -> dict:
    import io, torch
    from diffusers import ZImagePipeline
    pipe = ZImagePipeline.from_pretrained("Tongyi-MAI/Z-Image-Turbo", torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()   # 6B DiT + 4B text encoder is ~21 GB; offload keeps us safe on a 24 GB L4
    vol.commit()
    out = {}
    for s in shots:
        t0 = time.time()
        g = torch.Generator("cuda").manual_seed(1234)
        img = pipe(prompt=s["prompt"], height=768, width=1344, num_inference_steps=9, guidance_scale=0.0, generator=g).images[0]
        b = io.BytesIO(); img.save(b, "PNG"); out[f"images/zimage_{s['id']}.png"] = b.getvalue()
        print(s["id"], f"{time.time()-t0:.1f}s", flush=True)
    return out

# ---------------------------------------------------------------- voices
@app.function(image=qwen_img, gpu=GPU, volumes={CACHE: vol}, timeout=TIMEOUT)
def qwen3(text: str, refs: dict) -> dict:
    import numpy as np, soundfile as sf, torch, io
    from qwen_tts import Qwen3TTSModel
    m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base", device_map="cuda:0", dtype=torch.bfloat16)
    vol.commit()
    out = {}
    for tag, key in (("qwen3_liam_baseline", "liam"), ("qwen3_en_man", "en_man")):
        wav = _write_tmp(f"{key}.wav", refs[key]["wav"])
        p = m.create_voice_clone_prompt(ref_audio=wav, ref_text=refs[key]["txt"])
        w, sr = m.generate_voice_clone(text=text, language="English", voice_clone_prompt=p, max_new_tokens=4096)
        w = w[0] if isinstance(w, (list, tuple)) else w
        b = io.BytesIO(); sf.write(b, np.asarray(w, dtype=np.float32).squeeze(), sr, format="WAV")
        out[f"voices/{tag}.wav"] = b.getvalue()
    return out

@app.function(image=higgs_img, gpu=GPU, volumes={CACHE: vol}, timeout=TIMEOUT)
def higgs(text: str) -> dict:
    open("/tmp/script.txt", "w").write(text)
    out = {}
    for tag, ref in (("higgs_en_man", "en_man"), ("higgs_british_profile", "profile:male_en_british")):
        r = subprocess.run(["python", "examples/generation.py", "--transcript", "/tmp/script.txt", "--ref_audio", ref,
                            "--temperature", "0.3", "--chunk_method", "word", "--chunk_max_word_num", "60",
                            "--generation_chunk_buffer_size", "2", "--seed", "7", "--out_path", f"/tmp/{tag}.wav"],
                           cwd="/opt/higgs", capture_output=True, text=True)
        print(tag, r.returncode, r.stdout[-1500:], r.stderr[-3000:], flush=True)
        if os.path.exists(f"/tmp/{tag}.wav"):
            out[f"voices/{tag}.wav"] = open(f"/tmp/{tag}.wav", "rb").read()
    vol.commit()
    return out

@app.function(image=moss_img, gpu=GPU, volumes={CACHE: vol}, timeout=TIMEOUT)
def moss(text: str, refs: dict) -> dict:
    import io, torch, torchaudio
    from transformers import AutoModel, AutoProcessor
    torch.backends.cuda.enable_cudnn_sdp(False)
    name = "OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5"
    proc = AutoProcessor.from_pretrained(name, trust_remote_code=True)
    proc.audio_tokenizer = proc.audio_tokenizer.to("cuda")
    model = AutoModel.from_pretrained(name, trust_remote_code=True, attn_implementation="sdpa", torch_dtype=torch.bfloat16).to("cuda").eval()
    vol.commit()
    ref = _write_tmp("en_man.wav", refs["en_man"]["wav"])
    out = {}
    jobs = [("moss_en_man", [proc.build_user_message(text=text, reference=[ref], language="English")]),
            ("moss_default_voice", [proc.build_user_message(text=text, language="English")])]
    with torch.no_grad():
        for tag, conv in jobs:
            b = proc([conv], mode="generation")
            gen = model.generate(input_ids=b["input_ids"].to("cuda"), attention_mask=b["attention_mask"].to("cuda"), max_new_tokens=6000)
            for msg in proc.decode(gen):
                a = msg.audio_codes_list[0]
                a = a.unsqueeze(0) if a.ndim == 1 else a
                buf = io.BytesIO(); torchaudio.save(buf, a.detach().cpu().float(), proc.model_config.sampling_rate, format="wav")
                out[f"voices/{tag}.wav"] = buf.getvalue()
    return out

@app.function(image=index_img, gpu=GPU, volumes={CACHE: vol}, timeout=TIMEOUT)
def indextts2(text: str, refs: dict) -> dict:
    ck = f"{CACHE}/indextts2"
    if not os.path.exists(f"{ck}/config.yaml"):
        subprocess.run(["huggingface-cli", "download", "IndexTeam/IndexTTS-2", "--local-dir", ck], check=True)
        vol.commit()
    ref = _write_tmp("en_man.wav", refs["en_man"]["wav"])
    open("/tmp/script.txt", "w").write(text)
    open("/opt/index-tts/run_bakeoff.py", "w").write(f"""
from indextts.infer_v2 import IndexTTS2
tts = IndexTTS2(cfg_path="{ck}/config.yaml", model_dir="{ck}", use_fp16=True, use_cuda_kernel=False, use_deepspeed=False)
tts.infer(spk_audio_prompt="{ref}", text=open("/tmp/script.txt").read().strip(), output_path="/tmp/indextts2.wav", verbose=True)
""")
    r = subprocess.run("PYTHONPATH=. uv run python run_bakeoff.py", shell=True, cwd="/opt/index-tts", capture_output=True, text=True)
    print(r.returncode, r.stdout[-2000:], r.stderr[-3000:], flush=True)
    return {"voices/indextts2_en_man.wav": open("/tmp/indextts2.wav", "rb").read()} if os.path.exists("/tmp/indextts2.wav") else {}

# ---------------------------------------------------------------- driver
@app.local_entrypoint()
def main(only: str = "zimage,higgs"):   # chosen: Z-Image Turbo + Higgs Audio V2
    here = Path(__file__).parent
    text = (here / "script.txt").read_text().strip()
    shots = json.loads((here / "prompts.json").read_text())
    refs = {"liam": {"wav": (here / "ref_liam.wav").read_bytes(), "txt": (here / "ref_liam.txt").read_text().strip()},
            "en_man": {"wav": (here / "ref_en_man.wav").read_bytes(), "txt": (here / "ref_en_man.txt").read_text().strip()}}
    jobs = {"zimage": lambda: zimage.spawn(shots), "qwen3": lambda: qwen3.spawn(text, refs),
            "higgs": lambda: higgs.spawn(text), "moss": lambda: moss.spawn(text, refs),
            "indextts2": lambda: indextts2.spawn(text, refs)}
    if only:
        jobs = {k: v for k, v in jobs.items() if k in only.split(",")}
    calls = {k: (f(), time.time()) for k, f in jobs.items()}
    out = Path("kout"); (out / "images").mkdir(parents=True, exist_ok=True); (out / "voices").mkdir(exist_ok=True)
    status = {}
    for name, (call, t0) in calls.items():
        try:
            files = call.get(timeout=TIMEOUT + 600)
            for rel, data in files.items():
                (out / rel).write_bytes(data)
            status[name] = {"ok": bool(files), "files": sorted(files), "secs": round(time.time() - t0)}
        except Exception as e:
            status[name] = {"ok": False, "error": repr(e)[:600], "secs": round(time.time() - t0)}
        print("STATUS", name, status[name], flush=True)
    (out / "status.json").write_text(json.dumps(status, indent=1))
