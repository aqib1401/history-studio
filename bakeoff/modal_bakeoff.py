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
    "cd /opt/higgs && pip install -r requirements.txt && pip install -e . && pip install soundfile && pip install -U 'protobuf>=5,<8'")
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
def higgs(text: str, refs: dict) -> dict:
    """In-process Higgs Audio V2 voice clone, paragraph by paragraph, with live timing logs."""
    import base64, io, re
    import numpy as np, soundfile as sf, torch
    from boson_multimodal.serve.serve_engine import HiggsAudioServeEngine
    from boson_multimodal.data_types import ChatMLSample, Message, AudioContent
    print("cuda:", torch.cuda.is_available(), torch.__version__, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-", flush=True)
    t0 = time.time()
    eng = HiggsAudioServeEngine("bosonai/higgs-audio-v2-generation-3B-base", "bosonai/higgs-audio-v2-tokenizer", device="cuda")
    vol.commit()
    print(f"engine ready in {time.time()-t0:.0f}s", flush=True)
    ref_b64 = base64.b64encode(refs["en_man"]["wav"]).decode()
    system = "Generate audio following instruction.\n\n<|scene_desc_start|>\nAudio is recorded from a quiet room. A calm, warm documentary narrator.\n<|scene_desc_end|>"
    sents = re.split(r"(?<=[.!?])\s+", text)
    chunks, cur = [], ""
    for s_ in sents:                                     # ~45-word chunks on sentence boundaries
        if len((cur + " " + s_).split()) > 45 and cur:
            chunks.append(cur.strip()); cur = s_
        else:
            cur += " " + s_
    chunks.append(cur.strip())
    pieces, sr = [], 24000
    for i, ch in enumerate(chunks):
        if time.time() - t0 > 25 * 60:
            print("time budget hit, stopping early", flush=True); break
        t1 = time.time()
        msgs = [Message(role="system", content=system),
                Message(role="user", content=refs["en_man"]["txt"]),
                Message(role="assistant", content=AudioContent(raw_audio=ref_b64, audio_url="placeholder")),
                Message(role="user", content=ch)]
        o = eng.generate(chat_ml_sample=ChatMLSample(messages=msgs), max_new_tokens=2048, temperature=0.3,
                         top_p=0.95, top_k=50, stop_strings=["<|end_of_text|>", "<|eot_id|>"])
        sr = o.sampling_rate
        pieces += [np.asarray(o.audio, dtype=np.float32), np.zeros(int(sr * 0.3), dtype=np.float32)]
        print(f"chunk {i+1}/{len(chunks)}: {len(o.audio)/sr:.1f}s audio in {time.time()-t1:.1f}s", flush=True)
    if not pieces:
        return {}
    b = io.BytesIO(); sf.write(b, np.concatenate(pieces), sr, format="WAV")
    return {"voices/higgs_en_man.wav": b.getvalue()}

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
    print("indextts2 container up", flush=True)
    ck = f"{CACHE}/indextts2"
    if not os.path.exists(f"{ck}/config.yaml"):
        subprocess.run(["hf", "download", "IndexTeam/IndexTTS-2", "--local-dir", ck], check=True)
        vol.commit()
    ref = _write_tmp("en_man.wav", refs["en_man"]["wav"])
    open("/tmp/script.txt", "w").write(text)
    open("/opt/index-tts/run_bakeoff.py", "w").write(f"""
from indextts.infer_v2 import IndexTTS2
tts = IndexTTS2(cfg_path="{ck}/config.yaml", model_dir="{ck}", use_fp16=True, use_cuda_kernel=False, use_deepspeed=False)
tts.infer(spk_audio_prompt="{ref}", text=open("/tmp/script.txt").read().strip(), output_path="/tmp/indextts2.wav", verbose=True)
""")
    print("indextts2: starting", flush=True)
    r = subprocess.run("HF_HUB_ENABLE_HF_TRANSFER=0 PYTHONPATH=. uv run python run_bakeoff.py", shell=True, cwd="/opt/index-tts")
    print("indextts2 exit", r.returncode, flush=True)
    return {"voices/indextts2_en_man.wav": open("/tmp/indextts2.wav", "rb").read()} if os.path.exists("/tmp/indextts2.wav") else {}


DESIGNS = {
    "design_british_elder": "A deep, warm, older British man in his sixties narrating a history documentary. Calm, authoritative and measured, with a rich low baritone, slow deliberate pace, and natural dramatic pauses before key facts.",
    "design_american_storyteller": "A rich, smooth American male baritone in his forties telling a true story on a late-night history podcast. Intimate, unhurried and captivating, slightly hushed, as if sharing a secret with the listener.",
    "design_fireside_sage": "A gravelly, wise older man with a gentle Middle Eastern accent, telling an ancient legend by firelight. Slow, warm and mysterious, with long thoughtful pauses and quiet intensity.",
    "design_female_historian": "A warm, articulate British woman in her thirties, a historian who loves her subject. Clear diction, curious and engaging tone, gentle pace, a hint of wonder in her voice.",
    "design_young_suspense": "A grounded young American man in his late twenties narrating a YouTube story video. Conversational but suspenseful, energetic without shouting, building tension sentence by sentence, natural pauses.",
}

@app.function(image=qwen_img, gpu=GPU, volumes={CACHE: vol}, timeout=TIMEOUT)
def voicedesign(text: str) -> dict:
    """Qwen3-TTS VoiceDesign (Apache 2.0): invent a narrator from a written description."""
    import io, numpy as np, soundfile as sf, torch
    from qwen_tts import Qwen3TTSModel
    print("cuda:", torch.cuda.is_available(), flush=True)
    m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", device_map="cuda:0", dtype=torch.bfloat16)
    vol.commit()
    out = {}
    for tag, desc in DESIGNS.items():
        t0 = time.time()
        w, sr = m.generate_voice_design(text=text, language="English", instruct=desc, max_new_tokens=4096)
        w = w[0] if isinstance(w, (list, tuple)) else w
        b = io.BytesIO(); sf.write(b, np.asarray(w, dtype=np.float32).squeeze(), sr, format="WAV")
        out[f"voices/{tag}.wav"] = b.getvalue()
        print(tag, f"{time.time()-t0:.0f}s", flush=True)
    return out

# ---------------------------------------------------------------- driver
@app.local_entrypoint()
def main(only: str = "zimage,higgs"):   # chosen: Z-Image Turbo + Higgs Audio V2
    here = Path(__file__).parent
    text = (here / "script.txt").read_text().strip()
    shots = json.loads((here / "prompts.json").read_text())
    refs = {"liam": {"wav": (here / "ref_liam.wav").read_bytes(), "txt": (here / "ref_liam.txt").read_text().strip()},
            "en_man": {"wav": (here / "ref_en_man.wav").read_bytes(), "txt": (here / "ref_en_man.txt").read_text().strip()}}
    jobs = {"zimage": lambda: zimage.spawn(shots), "qwen3": lambda: qwen3.spawn(text, refs),
            "higgs": lambda: higgs.spawn(text, refs), "moss": lambda: moss.spawn(text, refs),
            "indextts2": lambda: indextts2.spawn((here / "excerpt.txt").read_text().strip(), refs),
            "voicedesign": lambda: voicedesign.spawn((here / "excerpt.txt").read_text().strip())}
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
