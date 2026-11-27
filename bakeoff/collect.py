"""Turn the Kaggle outputs into easy comparisons: loudness-matched MP3s per voice, and image pairs (Cloudflare vs Z-Image)."""
import glob, json, os, shutil, subprocess, sys
from pathlib import Path
from PIL import Image, ImageDraw

src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True); (out / "voices").mkdir(exist_ok=True); (out / "images").mkdir(exist_ok=True)
for name in ("status.json",):
    for p in src.rglob(name): shutil.copy(p, out / name)
logs = out / "logs"; logs.mkdir(exist_ok=True)
for p in src.rglob("*.log"):
    txt = p.read_text(errors="ignore"); (logs / p.name).write_text(txt[-20000:])   # keep the tail only
for p in src.rglob("*.log") if False else []: pass
# voices: loudness-match to -16 LUFS so nobody wins by being louder
for wav in sorted(src.rglob("voices/*.wav")):
    mp3 = out / "voices" / (wav.stem + ".mp3")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(wav), "-af", "loudnorm=I=-16:TP=-1.5:LRA=11", "-ar", "44100", "-b:a", "160k", str(mp3)])
    dur = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(mp3)], capture_output=True, text=True).stdout.strip()
    print("voice", mp3.name, dur)
# images: Cloudflare (left) vs Z-Image Turbo (right)
for z in sorted(src.rglob("images/zimage_*.png")):
    sid = z.stem.split("_", 1)[1]
    cf = Path(f"episodes/ep01/images/{sid}.jpg")
    a = Image.open(cf).convert("RGB").resize((960, 549)) if cf.exists() else Image.new("RGB", (960, 549), "#333")
    b = Image.open(z).convert("RGB").resize((960, 549))
    pair = Image.new("RGB", (1940, 600), "#1b1420"); pair.paste(a, (0, 40)); pair.paste(b, (980, 40))
    d = ImageDraw.Draw(pair); d.text((10, 12), f"{sid}  CLOUDFLARE FLUX.2 klein", fill="white"); d.text((990, 12), f"{sid}  Z-IMAGE TURBO (Kaggle)", fill="white")
    pair.save(out / "images" / f"compare_{sid}.jpg", quality=88)
    Image.open(z).convert("RGB").save(out / "images" / f"zimage_{sid}.jpg", quality=92)
print(open(out / "status.json").read() if (out / "status.json").exists() else "no status.json")
