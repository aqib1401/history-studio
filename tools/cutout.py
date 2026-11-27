"""Cut the main subject out of every 'parallax' shot so it can move in front of its background (2.5D depth).

    python3 tools/cutout.py episodes/ep01      -> images/<id>_fg.png (transparent)
Free and local (rembg, runs on CPU). Shots without a usable cutout just fall back to a plain camera move.
"""
import json, sys
from pathlib import Path
from PIL import Image

EP = Path(sys.argv[1]).resolve()
SB = json.loads((EP / "storyboard.json").read_text())
IMG = EP / "images"

def main():
    todo = [s for s in SB["shots"] if s["type"] == "image" and s.get("motion", "").startswith("parallax")
            and (IMG / f"{s['id']}.jpg").exists() and not (IMG / f"{s['id']}_fg.png").exists()]
    if not todo:
        print("cutout: nothing to do"); return
    from rembg import new_session, remove
    sess = new_session("isnet-general-use")
    for s in todo:
        im = Image.open(IMG / f"{s['id']}.jpg").convert("RGB")
        fg = remove(im, session=sess, post_process_mask=True)
        a = fg.getchannel("A")
        cover = sum(a.point(lambda v: 255 if v > 128 else 0).histogram()[255:]) / (a.width * a.height)
        if 0.03 < cover < 0.6:   # a real subject, not empty and not the whole frame
            fg.save(IMG / f"{s['id']}_fg.png")
            print(f"cutout {s['id']}: subject covers {cover:.0%}")
        else:
            print(f"cutout {s['id']}: skipped (subject covers {cover:.0%})")

if __name__ == "__main__":
    main()
