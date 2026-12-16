"""Narrate an episode with Caramel-2 (Apache 2.0, https://cloudy.so/caramel) on a Modal GPU.

    modal run tools/caramel_voice.py --ep episodes/ep05 --voice caramel-2-male

Reads <ep>/caramel_lines.json, records several takes per line, transcribes each, keeps the closest to the script,
and writes voiceover.wav + voiceover_groups.json (split at each line's cue phrases) for build_film.py.
"""
import difflib, io, json, re
from pathlib import Path

import modal

app = modal.App("history-studio-caramel")
vol = modal.Volume.from_name("history-models", create_if_missing=True)
image = (modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu24.04", add_python="3.11")
         .apt_install("git", "ffmpeg", "libsndfile1")
         .pip_install("mlx[cuda12]==0.32.5", "tokenizers==0.22.2", "numpy==2.2.6", "scipy==1.15.3",
                      "soundfile==0.13.1", "pyloudnorm==0.2.0", "huggingface-hub==0.36.2", "faster-whisper")
         .run_commands("git clone https://github.com/naklecha/caramel-2 /opt/caramel")
         .env({"HF_HOME": "/models/hf", "CUDA_HOME": "/usr/local/cuda"}))
SEEDS = (697, 42, 1234, 7, 2024)


def words(t):
    return re.findall(r"[a-z0-9']+", re.sub(r"<p:\d+>", " ", t).lower())


def error_rate(want, got):
    a, b = words(want), words(got)
    hit = sum(m.size for m in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_matching_blocks())
    return round(1 - hit / max(len(a), len(b), 1), 3)


@app.function(image=image, gpu="L4", volumes={"/models": vol}, timeout=40 * 60)
def record(lines: list, voices: list) -> list:
    import sys, soundfile as sf
    from huggingface_hub import snapshot_download
    from faster_whisper import WhisperModel
    weights = Path(snapshot_download("naklecha/caramel-2", allow_patterns=["*.json", "*.safetensors"]))
    vol.commit()
    sys.path.insert(0, "/opt/caramel")
    from caramel import CaramelEngine
    engine = CaramelEngine(weights)
    asr = WhisperModel("small.en", device="cpu", compute_type="int8", download_root="/models/whisper")
    out = []
    for voice, i, line in [(v, i, l) for v in voices for i, l in enumerate(lines if v == voices[0] else lines[:4])]:
        takes = []
        for seed in SEEDS:
            path, seconds, took = engine.generate(line["say"], voice=voice, style=line["tone"], seed=seed,
                                                  best_of=2, output=Path("/tmp/take.wav"))
            segs, _ = asr.transcribe(str(path), language="en", word_timestamps=True, condition_on_previous_text=False)
            ws = [{"w": w.word.strip(), "s": w.start, "e": w.end} for s in segs for w in s.words]
            heard = " ".join(w["w"] for w in ws)
            takes.append({"seed": seed, "err": error_rate(line["say"], heard), "seconds": seconds, "heard": heard,
                          "words": ws, "wav": Path(path).read_bytes()})
            print(f"{voice} line {i+1} seed {seed}: {seconds:.1f}s err {takes[-1]['err']} took {took:.1f}s | {heard}", flush=True)
        best = min(takes, key=lambda t: (t["err"], t["seconds"]))
        out.append({"voice": voice, "line": i, **best})
    return out


def cue_times(line, take):
    """Start time (s, within the take) of each cue phrase, from the word timestamps."""
    want, got = words(line["say"]), []
    for w in take["words"]:
        got += [(t, w["s"]) for t in words(w["w"])]
    pairs = {}
    for m in difflib.SequenceMatcher(a=want, b=[g[0] for g in got], autojunk=False).get_matching_blocks():
        for k in range(m.size):
            pairs[m.a + k] = got[m.b + k][1]
    times = []
    for cue in line["cues"]:
        c = words(cue)
        i = next(i for i in range(len(want)) if want[i:i + len(c)] == c)
        if i in pairs:
            times.append(pairs[i])
        else:  # word heard differently (a number, say): interpolate between matched neighbours
            lo = max((k for k in pairs if k < i), default=None)
            hi = min((k for k in pairs if k > i), default=None)
            a = (lo, pairs[lo]) if lo is not None else (0, 0.0)
            b = (hi, pairs[hi]) if hi is not None else (len(want), take["seconds"])
            times.append(a[1] + (b[1] - a[1]) * (i - a[0]) / max(b[0] - a[0], 1))
    return times


@app.local_entrypoint()
def main(ep: str, voice: str = "caramel-2-male"):
    import numpy as np, soundfile as sf
    epd = (Path(__file__).resolve().parent.parent / ep).resolve()
    lines = json.loads((epd / "caramel_lines.json").read_text())
    other = "caramel-2-female" if voice == "caramel-2-male" else "caramel-2-male"
    takes = record.remote(lines, [voice, other])
    pieces, groups, audition, report, t, sr = [], [], [], [], 0.0, 48000
    for tk in takes:
        y, sr = sf.read(io.BytesIO(tk["wav"]), dtype="float32")
        line = lines[tk["line"]]
        report.append({k: tk[k] for k in ("voice", "line", "seed", "err", "seconds", "heard")})
        if tk["voice"] != voice:
            audition += [y, np.zeros(int(sr * 0.4), np.float32)]
            continue
        # trim dead air at both ends, keeping a short breath
        loud = np.flatnonzero(np.abs(y) > 0.01)
        a, b = max(loud[0] - int(sr * 0.05), 0), min(loud[-1] + int(sr * 0.12), len(y))
        y, dur = y[a:b], (b - a) / sr
        starts = [max(x - a / sr, 0) for x in cue_times(line, tk)]
        starts[0] = 0.0
        clean = re.sub(r"\s+", " ", re.sub(r"<p:\d+>", "", line["say"]))
        low = clean.lower()
        idx = [low.index(c.lower()) for c in line["cues"]] + [len(clean)]
        idx[0] = 0
        for k in range(len(line["cues"])):
            end = starts[k + 1] if k + 1 < len(starts) else dur
            groups.append({"start": round(t + starts[k], 3), "end": round(t + end, 3),
                           "text": clean[idx[k]:idx[k + 1]].strip(), "speaker": "narrator"})
        gap = 0.3
        pieces += [y, np.zeros(int(sr * gap), np.float32)]
        t += dur + gap
    sf.write(epd / "voiceover.wav", np.concatenate(pieces), sr)
    sf.write(epd / "audition_other_voice.wav", np.concatenate(audition), sr)
    (epd / "voiceover_groups.json").write_text(json.dumps(groups, indent=1))
    (epd / "voice_report.json").write_text(json.dumps(report, indent=1))
    (epd / "voice_meta.json").write_text(json.dumps({"voice": voice, "engine": "Caramel-2 (credit: Cloudy, cloudy.so)", "seconds": round(t, 1)}))
    print(f"voice saved: {t:.1f}s")
