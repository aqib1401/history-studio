"""Generate every illustration in a storyboard with Cloudflare Workers AI (FLUX.2 klein, free daily allowance).

    CLOUDFLARE_ACCOUNT_ID=... CLOUDFLARE_API_TOKEN=... python3 tools/gen_images.py episodes/ep01

- Skips shots whose image already exists, so a run that hits the daily limit can simply be re-run tomorrow.
- Shot s01 sets the look; every later shot gets it as a style reference (input_image_0).
- Shots with "ref": "<id>" also get that shot as a character reference (input_image_1).
- Writes images/<id>.jpg and images/_sheet.jpg (contact sheet for review).
"""
import base64, hashlib, io, json, os, sys, time
from pathlib import Path

import requests
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
EP = Path(sys.argv[1]).resolve()
STYLE = json.loads((ROOT / "style.json").read_text())
SB = json.loads((EP / "storyboard.json").read_text())
OUT = EP / "images"; OUT.mkdir(exist_ok=True)
ACC, TOK = os.environ.get("CLOUDFLARE_ACCOUNT_ID", ""), os.environ.get("CLOUDFLARE_API_TOKEN", "")
URL = f"https://api.cloudflare.com/client/v4/accounts/{ACC}/ai/run/{STYLE['model']}"
STYLE_REF = "s01"
USE_STYLE_REF = STYLE.get("use_style_ref", True)

def ref_bytes(shot_id):
    """Reference images must be under 512x512."""
    im = Image.open(OUT / f"{shot_id}.jpg").convert("RGB")
    im.thumbnail((496, 496))
    b = io.BytesIO(); im.save(b, "JPEG", quality=90)
    return b.getvalue()

def build_prompt(shot):
    p = shot["prompt"]
    for k, v in SB.get("cast", {}).items():
        p = p.replace("{" + k + "}", v)
    notes = []
    if USE_STYLE_REF and shot["id"] != STYLE_REF and (OUT / f"{STYLE_REF}.jpg").exists():
        notes.append(STYLE["style_ref_note"])
    if shot.get("ref"):
        notes.append(STYLE["char_ref_note"])
    return " ".join(notes + [STYLE["prefix"], p + ".", STYLE["suffix"]])

def generate(shot):
    seed = int(hashlib.md5(shot["id"].encode()).hexdigest()[:6], 16)
    data = {"prompt": build_prompt(shot), "width": str(STYLE["width"]), "height": str(STYLE["height"]), "seed": str(seed)}
    files = {}
    if USE_STYLE_REF and shot["id"] != STYLE_REF and (OUT / f"{STYLE_REF}.jpg").exists():
        files["input_image_0"] = ("style.jpg", ref_bytes(STYLE_REF), "image/jpeg")
    if shot.get("ref"):
        files["input_image_1" if "input_image_0" in files else "input_image_0"] = ("char.jpg", ref_bytes(shot["ref"]), "image/jpeg")
    for attempt in range(4):
        # multipart even without files: the model only accepts multipart/form-data
        parts = {k: (None, v) for k, v in data.items()}
        parts.update(files)
        r = requests.post(URL, headers={"Authorization": f"Bearer {TOK}"}, files=parts, timeout=180)
        if r.status_code == 200:
            j = r.json()
            img = (j.get("result") or {}).get("image") or j.get("image")
            if img:
                Image.open(io.BytesIO(base64.b64decode(img))).convert("RGB").save(OUT / f"{shot['id']}.jpg", quality=93)
                return True
        msg = r.text[:300]
        print(f"  {shot['id']}: HTTP {r.status_code} {msg}")
        if r.status_code == 429 or "neurons" in msg.lower() or "limit" in msg.lower():
            print("  daily free allowance reached: stopping; re-run tomorrow to finish")
            return None
        time.sleep(5 * (attempt + 1))
    return False

def contact_sheet():
    ims = sorted(p for p in OUT.glob("s*.jpg") if "_" not in p.stem)
    if not ims: return
    tw, th, cols = 448, 256, 4
    rows = (len(ims) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tw, rows * (th + 28)), "#1b1420")
    d = ImageDraw.Draw(sheet)
    for i, p in enumerate(ims):
        im = Image.open(p).convert("RGB").resize((tw, th))
        x, y = (i % cols) * tw, (i // cols) * (th + 28)
        sheet.paste(im, (x, y)); d.text((x + 8, y + th + 6), p.stem, fill="#ffffff")
    sheet.save(OUT / "_sheet.jpg", quality=85)

def main():
    if not (ACC and TOK):
        sys.exit("CLOUDFLARE_ACCOUNT_ID / CLOUDFLARE_API_TOKEN are not set")
    shots = [s for s in SB["shots"] if s["type"] == "image"]
    # style reference first, then character masters, then everything else
    order = sorted(shots, key=lambda s: (s["id"] != STYLE_REF, not s.get("ref_role"), s["id"]))
    made = failed = 0
    for s in order:
        if (OUT / f"{s['id']}.jpg").exists():
            continue
        print("generating", s["id"]); t0 = time.time()
        ok = generate(s)
        if ok is None: break
        if ok: made += 1; print(f"  ok in {time.time()-t0:.1f}s")
        else: failed += 1
    contact_sheet()
    missing = [s["id"] for s in shots if not (OUT / f"{s['id']}.jpg").exists()]
    print(f"made {made}, failed {failed}, still missing: {missing or 'none'}")
    (OUT / "_status.json").write_text(json.dumps({"missing": missing}))

if __name__ == "__main__":
    main()
