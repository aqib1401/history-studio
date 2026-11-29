"""Produce an episode's GPU assets on Modal: Z-Image Turbo illustrations + a designed narrator voice.

    modal run tools/modal_studio.py --ep episodes/ep03 --voice design_fireside_sage

- Images: every 'image' shot missing from episodes/epNN/images/ is generated (style.json prefix + shot prompt).
- Voice: the narrator is cloned from assets/voices/<voice>.wav (+ .txt) with Qwen3-TTS 1.7B Base, one sentence
  at a time, so timings are exact. Writes voiceover.wav + voiceover_groups.json (what build_film.py expects).
Both models are Apache 2.0. Weights are cached in the Modal Volume 'history-models'.
"""
import io, json, re, time
from pathlib import Path

import modal

app = modal.App("history-studio")
vol = modal.Volume.from_name("history-models", create_if_missing=True)
CACHE = "/models"
ENV = {"HF_HOME": f"{CACHE}/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1"}
base = modal.Image.debian_slim(python_version="3.11").apt_install("git", "ffmpeg", "libsndfile1", "sox").pip_install("hf_transfer", "huggingface_hub").env(ENV)
img_image = base.pip_install("torch==2.7.1", "git+https://github.com/huggingface/diffusers", "transformers", "accelerate", "sentencepiece", "pillow", "peft")
tts_image = base.pip_install("torch==2.7.1", "torchaudio==2.7.1", "qwen-tts", "soundfile", "numpy")
PAUSE_SENTENCE, PAUSE_PARAGRAPH = 0.32, 0.7


@app.function(image=img_image, gpu="L4", volumes={CACHE: vol}, timeout=60 * 60)
def make_images(shots: list, width: int, height: int, lora: str = "", lora_scale: float = 1.0) -> dict:
    import torch
    from diffusers import ZImagePipeline
    pipe = ZImagePipeline.from_pretrained("Tongyi-MAI/Z-Image-Turbo", torch_dtype=torch.bfloat16)
    vol.commit()
    if lora:
        path = f"{CACHE}/{lora}"
        try:
            pipe.load_lora_weights(path, adapter_name="style")
        except Exception as e:  # ai-toolkit names keys "diffusion_model.*"; diffusers wants "transformer.*"
            print("direct LoRA load failed, renaming keys:", repr(e)[:300], flush=True)
            from safetensors.torch import load_file
            sd = {("transformer." + k[len("diffusion_model."):] if k.startswith("diffusion_model.") else k): v for k, v in load_file(path).items()}
            pipe.load_lora_weights(sd, adapter_name="style")
        pipe.set_adapters(["style"], adapter_weights=[lora_scale])
        print("LoRA active:", pipe.get_active_adapters(), flush=True)
    pipe.enable_model_cpu_offload()
    out = {}
    for s in shots:
        t0 = time.time()
        g = torch.Generator("cuda").manual_seed(int(s.get("seed", 1234)))
        im = pipe(prompt=s["prompt"], height=height, width=width, num_inference_steps=9, guidance_scale=0.0, generator=g).images[0]
        b = io.BytesIO(); im.convert("RGB").save(b, "JPEG", quality=93); out[s["id"]] = b.getvalue()
        print(f"image {s['id']} {time.time()-t0:.0f}s", flush=True)
    return out


@app.function(image=tts_image, gpu="L4", volumes={CACHE: vol}, timeout=40 * 60)
def narrate(items: list, ref_wav: bytes, ref_txt: str, designs: dict = None) -> list:
    """items: [{"speaker": "narrator"|<character>, "text": sentence}]. Narrator = cloned voice; characters = VoiceDesign."""
    import numpy as np, soundfile as sf, torch
    from qwen_tts import Qwen3TTSModel
    open("/tmp/ref.wav", "wb").write(ref_wav)
    m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base", device_map="cuda:0", dtype=torch.bfloat16)
    vd = None
    if any(it["speaker"] != "narrator" for it in items):
        vd = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", device_map="cuda:0", dtype=torch.bfloat16)
    vol.commit()
    prompt = m.create_voice_clone_prompt(ref_audio="/tmp/ref.wav", ref_text=ref_txt)
    out = []
    for i, it in enumerate(items):
        t0, s = time.time(), it["text"]
        if it["speaker"] == "narrator":
            w, sr = m.generate_voice_clone(text=s, language="English", voice_clone_prompt=prompt, max_new_tokens=2048)
        else:
            w, sr = vd.generate_voice_design(text=s, language="English", instruct=designs[it["speaker"]], max_new_tokens=2048)
        w = np.asarray(w[0] if isinstance(w, (list, tuple)) else w, dtype=np.float32).squeeze()
        b = io.BytesIO(); sf.write(b, w, sr, format="WAV"); out.append(b.getvalue())
        print(f"{i+1}/{len(items)} [{it['speaker']}] {len(w)/sr:.1f}s in {time.time()-t0:.1f}s", flush=True)
    return out


def split_sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


def script_items(epj):
    """episode.json either has "script" (one narrator text, paragraphs split by blank lines) or "lines" [{speaker,text}]."""
    lines = epj.get("lines") or [{"speaker": "narrator", "text": p} for p in re.split(r"\n\s*\n", epj["script"])]
    items = []
    for li in lines:
        sents = split_sentences(li["text"]) if li["speaker"] == "narrator" else [li["text"].strip()]
        for j, t in enumerate(sents):
            items.append({"speaker": li["speaker"], "text": t, "para_end": j == len(sents) - 1})
    return items


@app.local_entrypoint()
def main(ep: str, voice: str = "design_american_storyteller", only: str = "images,voice"):
    import numpy as np, soundfile as sf
    root = Path(__file__).resolve().parent.parent
    epd = (root / ep).resolve()
    sb = json.loads((epd / "storyboard.json").read_text())
    style = json.loads((root / "style.json").read_text())
    (epd / "images").mkdir(exist_ok=True)
    calls = {}
    if "images" in only:
        todo = []
        for s in sb["shots"]:
            if s["type"] != "image" or (epd / "images" / f"{s['id']}.jpg").exists():
                continue
            p = s["prompt"]
            for k, v in sb.get("cast", {}).items():
                p = p.replace("{" + k + "}", v)
            todo.append({"id": s["id"], "prompt": f"{style['prefix']} {p}, {style['suffix']}", "seed": s.get("seed", 1234)})
        if todo:
            print(f"images to make: {[t['id'] for t in todo]}")
            calls["images"] = make_images.spawn(todo, style.get("width", 1344), style.get("height", 768), style.get("lora", ""), style.get("lora_scale", 1.0))
    meta_p = epd / "voice_meta.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    epj = json.loads((epd / "episode.json").read_text())
    items = script_items(epj)
    sig = f"{voice}|" + "|".join(it["speaker"] + ":" + it["text"] for it in items)
    if "voice" in only and (meta.get("sig") != sig or not (epd / "voiceover.wav").exists()):
        ref = root / "assets" / "voices"
        calls["voice"] = narrate.spawn(items, (ref / f"{voice}.wav").read_bytes(), (ref / f"{voice}.txt").read_text().strip(), epj.get("voices", {}))
    if "images" in calls:
        for sid, data in calls["images"].get().items():
            (epd / "images" / f"{sid}.jpg").write_bytes(data)
        print("images saved")
    if "voice" in calls:
        wavs = calls["voice"].get()
        pieces, groups, t, sr = [], [], 0.0, 24000
        for i, (it, data) in enumerate(zip(items, wavs)):
            y, sr = sf.read(io.BytesIO(data), dtype="float32")
            y = y if y.ndim == 1 else y.mean(axis=1)
            groups.append({"start": round(t, 3), "end": round(t + len(y) / sr, 3), "text": it["text"], "speaker": it["speaker"]})
            gap = PAUSE_PARAGRAPH if it["para_end"] or it["text"].endswith("?") else PAUSE_SENTENCE
            pieces += [y, np.zeros(int(sr * gap), dtype=np.float32)]
            t += len(y) / sr + gap
        sf.write(epd / "voiceover.wav", np.concatenate(pieces), sr)
        (epd / "voiceover_groups.json").write_text(json.dumps(groups, indent=1))
        meta_p.write_text(json.dumps({"voice": voice, "sig": sig, "engine": "Qwen3-TTS 1.7B Base clone + VoiceDesign", "seconds": round(t, 1)}))
        print(f"voice saved: {t:.1f}s")
