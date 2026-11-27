"""Kaggle GPU job: image + voice bake-off for history-studio.
Every model runs in its own process / environment, so one failure never stops the others.
Outputs land in /kaggle/working: images/*.png, voices/*.wav, logs/*.log, status.json
"""
import json, os, subprocess, sys, time, textwrap, urllib.request

W = "/kaggle/working"
RAW = "https://raw.githubusercontent.com/aqib1401/history-studio/main/bakeoff"
for d in ("images", "voices", "logs", "in"):
    os.makedirs(f"{W}/{d}", exist_ok=True)
for f in ("script.txt", "prompts.json", "ref_liam.wav", "ref_liam.txt"):
    urllib.request.urlretrieve(f"{RAW}/{f}", f"{W}/in/{f}")
SCRIPT = open(f"{W}/in/script.txt").read().strip()
STATUS = {}

def sh(cmd, log, timeout=3600, cwd=None, env=None):
    t0 = time.time()
    with open(f"{W}/logs/{log}.log", "a") as lf:
        lf.write(f"\n$ {cmd}\n"); lf.flush()
        try:
            r = subprocess.run(cmd, shell=True, stdout=lf, stderr=subprocess.STDOUT, timeout=timeout, cwd=cwd,
                               env={**os.environ, **(env or {})})
            code = r.returncode
        except subprocess.TimeoutExpired:
            code = "timeout"
    print(f"[{log}] {cmd[:90]} -> {code} ({time.time()-t0:.0f}s)", flush=True)
    return code

def stage(name, fn):
    t0 = time.time()
    try:
        ok = fn()
        STATUS[name] = {"ok": bool(ok), "secs": round(time.time() - t0)}
    except Exception as e:
        STATUS[name] = {"ok": False, "error": repr(e)[:400], "secs": round(time.time() - t0)}
    json.dump(STATUS, open(f"{W}/status.json", "w"), indent=1)
    print("STATUS", name, STATUS[name], flush=True)

def write(path, body):
    open(path, "w").write(textwrap.dedent(body))
    return path

sh("nvidia-smi; python -V; python -c 'import torch;print(torch.__version__, torch.version.cuda)'", "env")

# Shared reference voice for cloning models: Higgs Audio's Apache-licensed 'en_man' prompt
def get_higgs_repo():
    if not os.path.isdir("/kaggle/temp/higgs-audio"):
        os.makedirs("/kaggle/temp", exist_ok=True)
        sh("git clone -q --depth 1 https://github.com/boson-ai/higgs-audio /kaggle/temp/higgs-audio", "higgs")
    return "/kaggle/temp/higgs-audio"
H = get_higgs_repo()
REF_WAV, REF_TXT = f"{H}/examples/voice_prompts/en_man.wav", open(f"{H}/examples/voice_prompts/en_man.txt").read().strip()
LIAM_WAV, LIAM_TXT = f"{W}/in/ref_liam.wav", open(f"{W}/in/ref_liam.txt").read().strip()
os.system(f"cp {REF_WAV} {W}/voices/_reference_en_man.wav")

def venv(name, extra=""):
    p = f"/kaggle/temp/venv_{name}"
    if not os.path.exists(p):
        sh(f"python -m venv --system-site-packages {p}", name)
        sh(f"{p}/bin/pip install -q -U pip {extra}", name)
    return f"{p}/bin/python", f"{p}/bin/pip"

# ---------------------------------------------------------------- 1. Z-Image Turbo images
def zimage():
    py, pip = venv("zimage")
    sh(f"{pip} install -q git+https://github.com/huggingface/diffusers transformers accelerate sentencepiece", "zimage", 1500)
    code = write("/kaggle/temp/zimage.py", f"""
        import json, time, torch
        from diffusers import ZImagePipeline
        shots = json.load(open("{W}/in/prompts.json"))
        dtype = torch.bfloat16
        pipe = ZImagePipeline.from_pretrained("Tongyi-MAI/Z-Image-Turbo", torch_dtype=dtype, low_cpu_mem_usage=True)
        pipe.enable_model_cpu_offload()
        for s in shots:
            t0 = time.time()
            g = torch.Generator("cuda").manual_seed(1234)
            img = pipe(prompt=s["prompt"], height=768, width=1344, num_inference_steps=9, guidance_scale=0.0, generator=g).images[0]
            img.save("{W}/images/zimage_" + s["id"] + ".png")
            print(s["id"], "done in", round(time.time() - t0, 1), "s", flush=True)
    """)
    return sh(f"{py} {code}", "zimage", 3000) == 0

# ---------------------------------------------------------------- 2. Qwen3-TTS (current channel engine, on GPU)
def qwen3():
    py, pip = venv("qwen3")
    sh(f"{pip} install -q qwen-tts soundfile", "qwen3", 1200)
    code = write("/kaggle/temp/qwen3.py", f"""
        import torch, soundfile as sf, numpy as np
        from qwen_tts import Qwen3TTSModel
        text = open("{W}/in/script.txt").read().strip()
        m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base", device_map="cuda:0", dtype=torch.float16)
        for tag, wav, txt in [("qwen3_liam_baseline", "{LIAM_WAV}", {LIAM_TXT!r}), ("qwen3_en_man", "{REF_WAV}", {REF_TXT!r})]:
            p = m.create_voice_clone_prompt(ref_audio=wav, ref_text=txt)
            w, sr = m.generate_voice_clone(text=text, language="English", voice_clone_prompt=p, max_new_tokens=4096)
            w = w[0] if isinstance(w, (list, tuple)) else w
            sf.write("{W}/voices/" + tag + ".wav", np.asarray(w, dtype=np.float32).squeeze(), sr)
            print(tag, "ok", flush=True)
    """)
    return sh(f"{py} {code}", "qwen3", 2400) == 0

# ---------------------------------------------------------------- 3. Higgs Audio V2 (Apache 2.0)
def higgs():
    py, pip = venv("higgs")
    sh(f"{pip} install -q -r requirements.txt && {pip} install -q -e .", "higgs", 1500, cwd=H)
    open(f"{W}/in/script_higgs.txt", "w").write(SCRIPT)
    ok = True
    for tag, ref in (("higgs_en_man", "en_man"), ("higgs_british_profile", "profile:male_en_british")):
        c = sh(f"{py} examples/generation.py --transcript {W}/in/script_higgs.txt --ref_audio '{ref}' --temperature 0.3 "
               f"--chunk_method word --chunk_max_word_num 60 --generation_chunk_buffer_size 2 --seed 7 "
               f"--out_path {W}/voices/{tag}.wav", "higgs", 2400, cwd=H)
        ok = ok and c == 0
    return ok

# ---------------------------------------------------------------- 4. MOSS-TTS Local v1.5, 4B (Apache 2.0)
def moss():
    py, pip = venv("moss")
    if not os.path.isdir("/kaggle/temp/MOSS-TTS"):
        sh("git clone -q --depth 1 https://github.com/OpenMOSS/MOSS-TTS /kaggle/temp/MOSS-TTS", "moss")
    sh(f"{pip} install -q -e .", "moss", 1500, cwd="/kaggle/temp/MOSS-TTS")
    code = write("/kaggle/temp/moss.py", f"""
        import torch, torchaudio
        from transformers import AutoModel, AutoProcessor
        torch.backends.cuda.enable_cudnn_sdp(False)
        name = "OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5"
        text = open("{W}/in/script.txt").read().strip()
        proc = AutoProcessor.from_pretrained(name, trust_remote_code=True)
        proc.audio_tokenizer = proc.audio_tokenizer.to("cuda")
        model = AutoModel.from_pretrained(name, trust_remote_code=True, attn_implementation="sdpa", torch_dtype=torch.bfloat16).to("cuda").eval()
        jobs = [("moss_en_man", [proc.build_user_message(text=text, reference=["{REF_WAV}"], language="English")]),
                ("moss_default_voice", [proc.build_user_message(text=text, language="English")])]
        with torch.no_grad():
            for tag, conv in jobs:
                b = proc([conv], mode="generation")
                out = model.generate(input_ids=b["input_ids"].to("cuda"), attention_mask=b["attention_mask"].to("cuda"), max_new_tokens=6000)
                for msg in proc.decode(out):
                    a = msg.audio_codes_list[0]
                    a = a.unsqueeze(0) if a.ndim == 1 else a
                    torchaudio.save("{W}/voices/" + tag + ".wav", a.detach().cpu().float(), proc.model_config.sampling_rate)
                print(tag, "ok", flush=True)
    """)
    return sh(f"{py} {code}", "moss", 3000) == 0

# ---------------------------------------------------------------- 5. IndexTTS2 (bilibili licence: free unless >100M MAU)
def indextts():
    d = "/kaggle/temp/index-tts"
    if not os.path.isdir(d):
        sh(f"git clone -q --depth 1 https://github.com/index-tts/index-tts {d}", "indextts")
    sh("pip install -q -U uv", "indextts")
    sh("uv sync", "indextts", 2400, cwd=d)
    sh("uv tool install huggingface-hub && ~/.local/bin/hf download IndexTeam/IndexTTS-2 --local-dir=checkpoints_2", "indextts", 1800, cwd=d)
    code = write(f"{d}/run_bakeoff.py", f"""
        from indextts.infer_v2 import IndexTTS2
        text = open("{W}/in/script.txt").read().strip()
        tts = IndexTTS2(cfg_path="checkpoints_2/config.yaml", model_dir="checkpoints_2", use_fp16=True, use_cuda_kernel=False, use_deepspeed=False)
        tts.infer(spk_audio_prompt="{REF_WAV}", text=text, output_path="{W}/voices/indextts2_en_man.wav", verbose=True)
        print("indextts2 ok", flush=True)
    """)
    return sh("PYTHONPATH=. uv run python run_bakeoff.py", "indextts", 3000, cwd=d) == 0

for name, fn in (("zimage", zimage), ("qwen3", qwen3), ("higgs", higgs), ("moss", moss), ("indextts2", indextts)):
    stage(name, fn)
print("ALL DONE", json.dumps(STATUS), flush=True)
