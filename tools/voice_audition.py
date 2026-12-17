"""Short narrator auditions (VoxCPM2 voice design vs Caramel-2 with a narrator instruction) on Modal.

    modal run tools/voice_audition.py
Writes auditions/*.wav and auditions/report.json.
"""
import difflib, io, json, re
from pathlib import Path

import modal

app = modal.App("history-studio-audition")
vol = modal.Volume.from_name("history-models", create_if_missing=True)
base = modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu24.04", add_python="3.11").apt_install("git", "ffmpeg", "libsndfile1")
env = {"HF_HOME": "/models/hf", "CUDA_HOME": "/usr/local/cuda"}
vox_image = base.pip_install("voxcpm", "soundfile", "faster-whisper").env(env)
car_image = (base.pip_install("mlx[cuda12]==0.32.5", "tokenizers==0.22.2", "numpy==2.2.6", "scipy==1.15.3",
                              "soundfile==0.13.1", "pyloudnorm==0.2.0", "huggingface-hub==0.36.2", "faster-whisper")
             .run_commands("git clone https://github.com/naklecha/caramel-2 /opt/caramel").env(env))

TEXT = ("In nineteen thirty-two, Australia went to war. Against birds! Out west, farmers were growing wheat, "
        "and then thousands of emus showed up and helped themselves. So the army brought machine guns. Easy job, right?")
DESIGNS = {
    "A_vox_storyteller": "A young man, energetic YouTube history narrator, enthusiastic and playful storytelling, clear studio voice, slightly fast pace",
    "B_vox_punchy": "A man in his thirties, confident documentary-style YouTube voiceover, punchy and dramatic with rising energy, fast pace",
    "C_vox_woman": "A young woman, lively YouTube history narrator, curious and excited, clear studio voice, slightly fast pace",
}
CARAMEL_STYLE = "energetic YouTube history narrator telling a story to an audience, enthusiastic, clear, slightly fast pace"


def score(path, asr):
    segs, _ = asr.transcribe(path, language="en", condition_on_previous_text=False)
    heard = " ".join(s.text.strip() for s in segs)
    w = lambda t: re.findall(r"[a-z']+", t.lower())
    hit = sum(m.size for m in difflib.SequenceMatcher(a=w(TEXT), b=w(heard), autojunk=False).get_matching_blocks())
    return round(1 - hit / len(w(TEXT)), 3), heard


def keep_best(name, takes, out):
    import soundfile as sf
    best = min(takes, key=lambda t: t[0])
    err, heard, path = best
    info = sf.info(path)
    out[name] = {"wav": Path(path).read_bytes(), "err": err, "heard": heard, "seconds": round(info.duration, 2),
                 "wpm": round(len(TEXT.split()) / info.duration * 60)}
    print(name, {k: v for k, v in out[name].items() if k != "wav"}, flush=True)


@app.function(image=vox_image, gpu="L4", volumes={"/models": vol}, timeout=30 * 60)
def vox() -> dict:
    import soundfile as sf, torch
    from faster_whisper import WhisperModel
    from voxcpm import VoxCPM
    model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False)
    vol.commit()
    asr = WhisperModel("small.en", device="cpu", compute_type="int8", download_root="/models/whisper")
    out = {}
    for name, design in DESIGNS.items():
        takes = []
        for seed in (42, 7, 2024):
            torch.manual_seed(seed)
            wav = model.generate(text=f"({design}){TEXT}", cfg_value=2.0, inference_timesteps=10)
            path = f"/tmp/{name}_{seed}.wav"
            sf.write(path, wav, model.tts_model.sample_rate)
            takes.append((*score(path, asr), path))
        keep_best(name, takes, out)
    return out


@app.function(image=car_image, gpu="L4", volumes={"/models": vol}, timeout=30 * 60)
def caramel_take() -> dict:
    import sys
    from faster_whisper import WhisperModel
    from huggingface_hub import snapshot_download
    weights = Path(snapshot_download("naklecha/caramel-2", allow_patterns=["*.json", "*.safetensors"]))
    sys.path.insert(0, "/opt/caramel")
    import caramel
    caramel.STYLES["narrator"] = CARAMEL_STYLE
    engine = caramel.CaramelEngine(weights)
    asr = WhisperModel("small.en", device="cpu", compute_type="int8", download_root="/models/whisper")
    takes = []
    for seed in (697, 42, 7):
        path = engine.generate(TEXT, voice="caramel-2-male", style="narrator", seed=seed, best_of=2,
                               output=Path(f"/tmp/car_{seed}.wav"))[0]
        takes.append((*score(str(path), asr), str(path)))
    out = {}
    keep_best("D_caramel_narrator", takes, out)
    return out


@app.local_entrypoint()
def main():
    d = Path(__file__).resolve().parent.parent / "auditions"
    d.mkdir(exist_ok=True)
    handles = [vox.spawn(), caramel_take.spawn()]
    report = {}
    for h in handles:
        for name, r in h.get().items():
            (d / f"{name}.wav").write_bytes(r.pop("wav"))
            report[name] = r
    (d / "report.json").write_text(json.dumps(report, indent=1))
