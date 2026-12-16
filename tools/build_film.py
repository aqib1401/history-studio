"""Storyboard + images + voice -> HyperFrames project (episodes/epNN/film). No AI here: pure templates.

    python3 tools/build_film.py episodes/ep01
    cd episodes/ep01/film && npx hyperframes render -q delivery -o ../out/ep01.mp4

Shot types: image (still + camera move / parallax), map (strait | iberia), title (name reveal over an image).
"""
import hashlib, json, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EP = Path(sys.argv[1]).resolve()
SB = json.loads((EP / "storyboard.json").read_text())
GROUPS = json.loads((EP / "voiceover_groups.json").read_text())
WIDE = json.loads((ROOT / "assets/maps/iberia_wide.json").read_text())
FILM = EP / "film"
W, H, OL = 1920, 1080, "#2B2230"
XF = SB.get("xfade", 0.45)                  # dissolve length between shots; 0 = hard cuts
OFF = SB.get("voice_offset", 0.5)
VO_END = GROUPS[-1]["end"] + OFF
TOTAL = round(VO_END + SB.get("tail", 4.0), 2)

FONTS = """
@font-face{font-family:'Lilita';src:url('assets/fonts/lilita.woff2') format('woff2')}
@font-face{font-family:'Amiri';src:url('assets/fonts/amiri.woff2') format('woff2');font-weight:700}
@font-face{font-family:'Chakra Petch';src:url('assets/fonts/chakra700.woff2') format('woff2');font-weight:700}
"""
BASE_CSS = f"""
#root{{position:absolute;inset:0;overflow:hidden;background:#1B1420}}
.abs{{position:absolute}}
.ttl{{font-family:Lilita;color:#fff;paint-order:stroke fill;-webkit-text-stroke:14px {OL};letter-spacing:.02em;filter:drop-shadow(0 10px 0 rgba(43,34,48,.55))}}
.chip{{display:inline-block;font-family:'Chakra Petch';font-weight:700;font-size:38px;letter-spacing:.24em;color:#FFF6E2;background:rgba(43,34,48,.84);padding:10px 26px;border-radius:10px}}
.cover{{position:absolute;left:0;top:0;width:{W}px;height:{H}px;object-fit:cover}}
"""

def at(x):
    """Absolute film time of a phrase (interpolated inside its spoken sentence) or a number of seconds."""
    if isinstance(x, (int, float)):
        return float(x)
    plus = 0.0
    if "+" in x:
        x, p = x.rsplit("+", 1); plus = float(p)
    for g in GROUPS:
        i = g["text"].lower().find(x.lower())
        if i >= 0:
            return round(OFF + g["start"] + (g["end"] - g["start"]) * i / len(g["text"]) + plus, 3)
    raise KeyError(f"phrase not in narration: {x!r}")

def seeded(sid, lo, hi):
    h = int(hashlib.md5(sid.encode()).hexdigest()[:6], 16) / 0xFFFFFF
    return lo + (hi - lo) * h

def scene(sid, body, js, css=""):
    return f"""<template>
<style>{FONTS}{BASE_CSS}{css}</style>
<div id="root" data-composition-id="{sid}" data-width="{W}" data-height="{H}">
<div id="{sid}-all" class="abs" style="inset:0">
{body}
</div>
</div>
<script>
(function(){{
  const tl = gsap.timeline({{paused:true}});
{js}
  window.__timelines["{sid}"] = tl;
}})();
</script>
</template>
"""

# ---------------------------------------------------------------- overlays
def overlay(sid, ov, start, dur):
    if not ov: return "", ""
    k, a = ov["kind"], round(at(ov["at"]) - start, 2)
    a = max(0.3, min(a, dur - 1.2))
    out = round(dur - 0.55, 2)
    if k == "year":
        html = (f"<div id='{sid}-ov' class='abs' style='left:110px;top:100px;z-index:20'>"
                f"<div class='ttl' style='font-size:170px;line-height:1'>{ov['text']}</div>"
                f"<div class='chip' style='margin-top:12px'>{ov.get('sub','')}</div></div>")
    elif k == "name":
        html = (f"<div id='{sid}-ov' class='abs' style='left:110px;bottom:110px;z-index:20'>"
                f"<div class='ttl' style='font-size:92px;line-height:1'>{ov['text']}</div>"
                f"<div class='chip' style='margin-top:12px;font-size:32px;letter-spacing:.12em'>{ov.get('sub','')}</div></div>")
    elif k == "chip":
        html = f"<div id='{sid}-ov' class='abs' style='left:110px;top:100px;z-index:20'><div class='chip' style='font-size:44px'>{ov['text']}</div></div>"
    else:  # end card
        html = (f"<div id='{sid}-ov' class='abs' style='left:0;right:0;top:330px;text-align:center;z-index:20'>"
                f"<div class='ttl' style='font-size:230px;line-height:1'>{ov['text']}</div>"
                f"<div class='chip' style='margin-top:18px'>{ov.get('sub','')}</div></div>")
        out = None
    js = (f'  tl.fromTo("#{sid}-ov", {{opacity:0, x:{-40 if k=="name" else 0}, filter:"blur(12px)", scale:{1.12 if k in ("year","end") else 1}}}, '
          f'{{opacity:1, x:0, filter:"blur(0px)", scale:1, duration:.4, ease:"expo.out", transformOrigin:"0% 50%"}}, {a});\n')
    if out:
        js += f'  tl.to("#{sid}-ov", {{opacity:0, filter:"blur(10px)", duration:.22, ease:"power3.in"}}, {out});\n'
    return html, js

# ---------------------------------------------------------------- shot types
MOTIONS = {  # (from, to) applied to the camera wrapper
    "gentle":       ({"scale": 1.0}, {"scale": 1.05}),
    "push_in":      ({"scale": 1.06}, {"scale": 1.17}),
    "push_in_fast": ({"scale": 1.08}, {"scale": 1.3}),
    "pull_out":     ({"scale": 1.22}, {"scale": 1.05}),
    "pan_left":     ({"scale": 1.16, "x": 90}, {"scale": 1.16, "x": -90}),
    "pan_right":    ({"scale": 1.16, "x": -90}, {"scale": 1.16, "x": 90}),
    "tilt_up":      ({"scale": 1.22, "y": -110}, {"scale": 1.14, "y": 80}),
}

def js_obj(d): return "{" + ", ".join(f"{k}:{v}" for k, v in d.items()) + "}"

def image_shot(shot, start, dur, first):
    sid = shot["id"]
    fg = (EP / "images" / f"{sid}_fg.png").exists()
    ox, oy = seeded(sid, 40, 60), seeded(sid + "y", 40, 60)
    body = (f"<div id='{sid}-cam' class='abs' style='inset:0'>"
            f"<img id='{sid}-bg' class='cover' src='assets/img/{sid}.jpg'/>"
            + (f"<img id='{sid}-fg' class='cover' src='assets/img/{sid}_fg.png'/>" if fg else "") + "</div>")
    m = shot.get("motion", "push_in")
    ease = "power2.out" if m == "push_in_fast" else "sine.inOut"
    if m.startswith("parallax") and fg:
        js = (f'  tl.fromTo("#{sid}-bg", {{scale:1.08, x:0}}, {{scale:1.13, x:-30, duration:{dur}, ease:"sine.inOut", transformOrigin:"50% 60%"}}, 0);\n'
              f'  tl.fromTo("#{sid}-fg", {{scale:1.08, x:0}}, {{scale:1.2, x:-95, duration:{dur}, ease:"sine.inOut", transformOrigin:"50% 85%"}}, 0);\n')
    else:
        a, b = MOTIONS.get(m if m in MOTIONS else "push_in")
        b = dict(b, duration=dur, ease=f'"{ease}"', transformOrigin=f'"{ox:.0f}% {oy:.0f}%"')
        js = f'  tl.fromTo("#{sid}-cam", {js_obj(a)}, {js_obj(b)}, 0);\n'
    oh, oj = overlay(sid, shot.get("overlay"), start, dur)
    return body + oh, js + oj

def map_shot(shot, start, dur, first):
    sid, pts = shot["id"], WIDE["pts"]
    L = lambda ph: round(max(0.2, at(ph) - start), 2)
    seaw = "".join(f"<path d='M{x} {y} q14 -10 28 0 q14 10 28 0 m-50 18 q14 -10 28 0 q14 10 28 0' fill='none' stroke='#A9C3EC' stroke-width='5' stroke-linecap='round'/>"
                   for x, y in [(160, 300), (300, 700), (120, 950), (1500, 640), (1720, 860), (1300, 900), (1180, 760), (560, 1000)])
    svg_map = f"""
<svg id="{sid}-map" class="abs" width="{W}" height="{H}" viewBox="0 0 {W} {H}" preserveAspectRatio="xMidYMid slice">
  <defs>
    <clipPath id="{sid}-north"><rect x="-200" y="{WIDE['northY']}" width="2400" height="2000"/></clipPath>
    <clipPath id="{sid}-spread"><circle id="{sid}-sc" cx="{pts['gib'][0]}" cy="{pts['gib'][1]}" r="0"/></clipPath>
  </defs>
  <rect x="-500" y="-500" width="3000" height="2200" fill="#3E5675"/>
  <path d="{WIDE['land']}" fill="none" stroke="#9FBCEB" stroke-width="26" stroke-linejoin="round" vector-effect="non-scaling-stroke"/>
  <path d="{WIDE['land']}" fill="#E4D6A2"/>
  <g clip-path="url(#{sid}-north)"><g clip-path="url(#{sid}-spread)"><path d="{WIDE['iberia']}" fill="#7EA25A"/></g></g>
  <path d="{WIDE['land']}" fill="none" stroke="{OL}" stroke-width="5" stroke-linejoin="round" vector-effect="non-scaling-stroke"/>
</svg>"""
    js = ""
    if shot["view"] == "strait":
        C = (830, 755.6, 140, 78.75); s = W / C[2]
        tc = lambda p: (round((p[0] - C[0]) * s, 1), round((p[1] - C[1]) * s, 1))
        tar, cir = tc(pts["tarifa"]), tc(pts["cires"])
        labels = ""
        for i, spec in enumerate(shot.get("labels", [])):
            text, ph = spec.split("@")
            top = 110 if text == "EUROPE" else 850
            labels += f"<div id='{sid}-l{i}' class='abs ttl' style='left:0;right:0;top:{top}px;text-align:center;font-size:110px;opacity:0'>{text}</div>"
            js += f'  tl.fromTo("#{sid}-l{i}", {{opacity:0, filter:"blur(10px)", y:{-20 if top<500 else 20}}}, {{opacity:1, filter:"blur(0px)", y:0, duration:.35, ease:"expo.out"}}, {L(ph)});\n'
        ruler = ""
        if shot.get("ruler"):
            r0 = L(shot["ruler"])
            ruler = (f"<svg class='abs' width='{W}' height='{H}' overflow='visible'>"
                     f"<path id='{sid}-ru' d='M{tar[0]} {tar[1]} L{cir[0]} {cir[1]}' stroke='#fff' stroke-width='7' stroke-dasharray='14 12' stroke-linecap='round' fill='none' style='opacity:0'/>"
                     f"<circle id='{sid}-r1' cx='{tar[0]}' cy='{tar[1]}' r='11' fill='#fff' stroke='{OL}' stroke-width='5'/>"
                     f"<circle id='{sid}-r2' cx='{cir[0]}' cy='{cir[1]}' r='11' fill='#fff' stroke='{OL}' stroke-width='5'/></svg>"
                     f"<div id='{sid}-km' class='abs' style='left:{(tar[0]+cir[0])/2-330:.0f}px;top:{(tar[1]+cir[1])/2-40:.0f}px;padding:10px 26px;border-radius:999px;background:#FFF6E2;border:6px solid {OL};font-family:Lilita;font-size:52px;color:{OL};opacity:0'>14 KM</div>")
            js += (f'  tl.fromTo("#{sid}-ru", {{strokeDashoffset:160, opacity:0}}, {{strokeDashoffset:0, opacity:1, duration:.5, ease:"power3.out"}}, {r0});\n'
                   f'  tl.fromTo(["#{sid}-r1","#{sid}-r2"], {{scale:0, transformOrigin:"50% 50%"}}, {{scale:1, duration:.3, stagger:.12, ease:"back.out(2.5)"}}, {r0});\n'
                   f'  tl.fromTo("#{sid}-km", {{opacity:0, scale:.6, x:30}}, {{opacity:1, scale:1, x:0, duration:.35, ease:"back.out(1.8)"}}, {r0+.2:.2f});\n')
        vb0 = " ".join(map(str, C)); vb1 = f"{C[0]+5} {C[1]+2.8} {C[2]-10} {C[3]-5.6}"
        js = (f'  tl.fromTo("#{sid}-map", {{attr:{{viewBox:"{vb0}"}}}}, {{attr:{{viewBox:"{vb1}"}}, duration:{dur}, ease:"sine.inOut"}}, 0);\n'
              f'  tl.fromTo("#{sid}-world", {{scale:1.25, filter:"blur(8px)"}}, {{scale:1, filter:"blur(0px)", duration:.7, ease:"expo.out"}}, 0);\n') + js
        body = f"<div id='{sid}-world' class='abs' style='inset:0'>{svg_map}</div>{labels}{ruler}"
    else:  # iberia
        g = pts["gib"]
        body = (f"<div id='{sid}-world' class='abs' style='inset:0'>{svg_map}"
                f"<svg class='abs' width='{W}' height='{H}'>{seaw}</svg></div>"
                f"<svg class='abs' width='{W}' height='{H}' overflow='visible'><g id='{sid}-pin' transform='translate({g[0]} {g[1]})' style='opacity:0'>"
                f"<circle id='{sid}-ring' r='30' fill='none' stroke='#FFF6E2' stroke-width='6'/>"
                f"<path d='M0 0 C-30 -40 -30 -76 0 -80 C30 -76 30 -40 0 0 Z' fill='#93322B' stroke='{OL}' stroke-width='6'/><circle cy='-52' r='11' fill='#FFF6E2'/></g></svg>")
        js = (f'  tl.fromTo("#{sid}-world", {{scale:1.3, filter:"blur(8px)"}}, {{scale:1.04, filter:"blur(0px)", duration:1.2, ease:"expo.out", transformOrigin:"47% 60%"}}, 0);\n'
              f'  tl.to("#{sid}-world", {{scale:1, duration:{dur-1.2:.2f}, ease:"sine.inOut"}}, 1.2);\n'
              f'  tl.fromTo("#{sid}-pin", {{opacity:0, y:-80}}, {{opacity:1, y:0, duration:.45, ease:"bounce.out"}}, .5);\n'
              f'  tl.fromTo("#{sid}-ring", {{scale:.4, opacity:1, transformOrigin:"50% 50%"}}, {{scale:2.6, opacity:0, duration:.9, repeat:3, ease:"power2.out"}}, .9);\n')
        if shot.get("spread"):
            js += f'  tl.fromTo("#{sid}-sc", {{attr:{{r:0}}}}, {{attr:{{r:1100}}, duration:2.6, ease:"power2.inOut"}}, {L(shot["spread"])});\n'
        if shot.get("label"):
            text, ph = shot["label"].split("@")
            body += f"<div id='{sid}-lab' class='abs ttl' style='left:{pts['toledo'][0]-330:.0f}px;top:{pts['toledo'][1]+10:.0f}px;font-size:92px;opacity:0'>{text}</div>"
            js += f'  tl.fromTo("#{sid}-lab", {{opacity:0, filter:"blur(10px)", scale:1.2}}, {{opacity:1, filter:"blur(0px)", scale:1, duration:.4, ease:"expo.out"}}, {L(ph)});\n'
        if shot.get("years"):
            y0 = L(shot["years"])
            body += (f"<div id='{sid}-yrs' class='abs' style='left:1290px;top:760px;padding:16px 34px;border-radius:26px;background:#FFF6E2;border:7px solid {OL};opacity:0;text-align:center'>"
                     f"<div style='font-family:Lilita;font-size:48px;color:#93322B'>711 → <span id='{sid}-yr'>711</span></div>"
                     f"<div style=\"font-family:'Chakra Petch';font-weight:700;font-size:30px;letter-spacing:.22em;color:{OL}\">NEARLY 800 YEARS</div></div>")
            js += (f'  tl.fromTo("#{sid}-yrs", {{opacity:0, y:30}}, {{opacity:1, y:0, duration:.35, ease:"back.out(1.6)"}}, {y0-.1:.2f});\n'
                   f'  const yr = {{v:711}};\n'
                   f'  tl.fromTo(yr, {{v:711}}, {{v:1492, duration:1.8, ease:"power2.inOut", onUpdate:()=>{{document.getElementById("{sid}-yr").textContent = Math.round(yr.v);}}}}, {y0:.2f});\n')
    return body, js

def title_shot(shot, start, dur, first):
    sid, bg = shot["id"], shot["bg"]
    L = lambda ph: round(at(ph) - start, 2)
    tn, tf = L(shot["name_at"]), L(shot["final_at"])
    rots = [-18, 12, -8, 22, -14, 0, 16, -20, 10, -6, 18, -12]
    letters1 = "".join(f"<span class='{sid}-a' style='display:inline-block;opacity:0'>{c if c != ' ' else '&nbsp;'}</span>" for c in shot["name"])
    letters2 = "".join(f"<span class='{sid}-b' style='display:inline-block;opacity:0'>{c}</span>" for c in shot["final"])
    body = (f"<div id='{sid}-cam' class='abs' style='inset:0'><img class='cover' src='assets/img/{bg}.jpg'/></div>"
            f"<div id='{sid}-dim' class='abs' style='inset:0;background:linear-gradient(rgba(27,20,32,.55),rgba(27,20,32,0) 60%);opacity:0'></div>"
            f"<div class='abs' style='left:0;right:0;top:70px;text-align:center;z-index:20'>"
            f"<div id='{sid}-ar' dir='rtl' style='font-family:Amiri;font-weight:700;font-size:130px;line-height:1.25;margin-bottom:18px;color:#FFE08A;paint-order:stroke fill;-webkit-text-stroke:12px {OL};opacity:0'>{shot['arabic']}</div>"
            f"<div class='ttl' style='font-size:150px;line-height:1'>{letters1}</div>"
            f"<div id='{sid}-mt' class='chip' style='margin-top:22px;opacity:0'>“THE MOUNTAIN OF TARIQ”</div></div>"
            f"<div class='abs ttl' style='left:0;right:0;top:260px;text-align:center;font-size:250px;line-height:1;z-index:21'>{letters2}</div>")
    js = f"""
  tl.fromTo("#{sid}-cam", {{scale:1.25}}, {{scale:1.04, duration:{dur}, ease:"sine.inOut", transformOrigin:"45% 40%"}}, 0);
  tl.fromTo("#{sid}-dim", {{opacity:0}}, {{opacity:1, duration:.6}}, {tn-.6:.2f});
  tl.fromTo("#{sid}-ar", {{opacity:0, filter:"blur(10px)", y:20}}, {{opacity:1, filter:"blur(0px)", y:0, duration:.4, ease:"expo.out"}}, {tn-.25:.2f});
  tl.fromTo(".{sid}-a", {{opacity:0, y:40, filter:"blur(6px)"}}, {{opacity:1, y:0, filter:"blur(0px)", duration:.3, stagger:.04, ease:"back.out(2)"}}, {tn:.2f});
  tl.fromTo("#{sid}-mt", {{opacity:0}}, {{opacity:1, duration:.3}}, {tn+.5:.2f});
  tl.to(".{sid}-a", {{opacity:0, y:-60, rotation:(i)=>{rots}[i], filter:"blur(8px)", duration:.3, stagger:{{each:.025, from:"center"}}, ease:"power3.in"}}, {tf-.45:.2f});
  tl.to(["#{sid}-ar","#{sid}-mt"], {{opacity:0, filter:"blur(8px)", duration:.25, ease:"power3.in"}}, {tf-.45:.2f});
  tl.fromTo(".{sid}-b", {{opacity:0, y:-140, scale:1.4}}, {{opacity:1, y:0, scale:1, duration:.42, stagger:.05, ease:"back.out(2.2)"}}, {tf-.05:.2f});
  tl.to(".{sid}-b", {{opacity:0, filter:"blur(10px)", duration:.25, ease:"power3.in"}}, {dur-.35:.2f});
"""
    return body, js


def smooth_path(P):
    """Catmull-Rom through points -> cubic bezier path d + sampled points (for the moving marker)."""
    d = f"M{P[0][0]} {P[0][1]}"
    samples = [tuple(P[0])]
    ext = [P[0]] + P + [P[-1]]
    for i in range(1, len(ext) - 2):
        p0, p1, p2, p3 = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]
        c1 = (p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6)
        c2 = (p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6)
        d += f" C{c1[0]:.1f} {c1[1]:.1f} {c2[0]:.1f} {c2[1]:.1f} {p2[0]} {p2[1]}"
        for k in range(1, 21):
            t = k / 20; u = 1 - t
            samples.append((u**3*p1[0] + 3*u*u*t*c1[0] + 3*u*t*t*c2[0] + t**3*p2[0],
                            u**3*p1[1] + 3*u*u*t*c1[1] + 3*u*t*t*c2[1] + t**3*p2[1]))
    length = sum(((samples[i][0]-samples[i-1][0])**2 + (samples[i][1]-samples[i-1][1])**2) ** .5 for i in range(1, len(samples)))
    return d, samples, length

def route_shot(shot, start, dur, first):
    """Historical route map: coastlines only (no modern borders), region glow, cities, animated route + caravan."""
    sid = shot["id"]
    M = json.loads((ROOT / f"assets/maps/{shot['map']}.json").read_text())
    pts, coast = M["pts"], M.get("coast", M["land"])
    L = lambda ph: round(max(0.15, at(ph) - start), 2)
    body, js = "", ""
    reg = shot.get("region")
    regsvg = ""
    if reg:
        c = pts[reg["center"]]
        regsvg = (f"<g clip-path='url(#{sid}-landclip)'><ellipse id='{sid}-reg' cx='{c[0]}' cy='{c[1]}' rx='{reg['rx']}' ry='{reg['ry']}' "
                  f"fill='#7EA25A' opacity='0' stroke='#4E6B34' stroke-width='6' stroke-dasharray='18 12'/></g>")
    routesvg, mk = "", ""
    if shot.get("route"):
        rt = shot["route"]
        d, samp, ln = smooth_path([pts[k] for k in rt["points"]])
        routesvg = (f"<path d='{d}' fill='none' stroke='#2B2230' stroke-width='16' stroke-linecap='round' opacity='.25' id='{sid}-rsh' style='stroke-dasharray:{ln:.0f};stroke-dashoffset:{ln:.0f}'/>"
                    f"<path id='{sid}-rt' d='{d}' fill='none' stroke='#B5432F' stroke-width='9' stroke-linecap='round' style='stroke-dasharray:{ln:.0f};stroke-dashoffset:{ln:.0f}'/>")
        mk = (f"<g id='{sid}-car' style='opacity:0'><circle r='34' fill='#FFD24A' opacity='.35'/><circle r='20' fill='#F2B51E' stroke='{OL}' stroke-width='6'/>"
              f"<circle r='7' fill='#FFF3B8'/></g>")
        r0, r1 = L(rt["from"]), L(rt["to"])
        kf = ", ".join(f"{{x:{x:.1f}, y:{y:.1f}}}" for x, y in samp[::2] + [samp[-1]])
        js += (f'  tl.fromTo(["#{sid}-rt","#{sid}-rsh"], {{strokeDashoffset:{ln:.0f}}}, {{strokeDashoffset:0, duration:{r1-r0:.2f}, ease:"none"}}, {r0});\n'
               f'  tl.set("#{sid}-car", {{x:{samp[0][0]:.1f}, y:{samp[0][1]:.1f}, opacity:1}}, {r0});\n'
               f'  tl.to("#{sid}-car", {{keyframes:[{kf}], duration:{r1-r0:.2f}, ease:"none"}}, {r0});\n')
    cities = ""
    for i, m in enumerate(shot.get("markers", [])):
        x, y = pts[m["pt"]]
        side = m.get("side", "right")
        lx = x + 26 if side == "right" else x - 26
        anchor = "start" if side == "right" else "end"
        cities += (f"<g id='{sid}-m{i}' style='opacity:0'><circle cx='{x}' cy='{y}' r='14' fill='#FFF6E2' stroke='{OL}' stroke-width='6'/>"
                   f"<text x='{lx}' y='{y+16}' text-anchor='{anchor}' font-family='Lilita' font-size='{m.get('size',54)}' fill='#fff' stroke='{OL}' stroke-width='12' paint-order='stroke fill'>{m['label']}</text></g>")
        js += f'  tl.fromTo("#{sid}-m{i}", {{opacity:0, y:-12}}, {{opacity:1, y:0, duration:.35, ease:"back.out(2)"}}, {L(m["at"])});\n'
    big = ""
    for i, b in enumerate(shot.get("area_labels", [])):
        x, y = pts[b["pt"]]
        big += (f"<text id='{sid}-a{i}' x='{x}' y='{y}' text-anchor='middle' font-family='Lilita' font-size='{b.get('size',90)}' letter-spacing='12' "
                f"fill='{b.get('color','#B8945A')}' opacity='0'>{b['label']}</text>")
        js += f'  tl.fromTo("#{sid}-a{i}", {{opacity:0, scale:1.15, transformOrigin:"50% 50%"}}, {{opacity:{b.get("opacity",.8)}, scale:1, duration:.6, ease:"expo.out"}}, {L(b["at"])});\n'
    if reg:
        js += f'  tl.fromTo("#{sid}-reg", {{opacity:0, scale:.6, transformOrigin:"50% 50%"}}, {{opacity:.75, scale:1, duration:.7, ease:"expo.out"}}, {L(reg["at"])});\n'
    cam = shot.get("camera", {})
    fx, fy = pts[cam.get("focus", "sahara")]
    def frame(z):  # translate+scale so the focus point sits near frame centre (clamped to the map edges)
        x = min(0, max(W - W * z, W * .5 - z * fx)); y = min(0, max(H - H * z, H * .52 - z * fy))
        return f"x:{x:.0f}, y:{y:.0f}, scale:{z}"
    z0, z1 = cam.get("from", 1.15), cam.get("to", 1.0)
    js = (f'  tl.fromTo("#{sid}-world", {{{frame(z0*1.08)}, filter:"blur(8px)", transformOrigin:"0% 0%"}}, {{{frame(z0)}, filter:"blur(0px)", duration:.7, ease:"expo.out"}}, 0);\n'
          f'  tl.to("#{sid}-world", {{{frame(z1)}, duration:{max(.5, dur-.7):.2f}, ease:"power2.inOut"}}, .7);\n') + js
    body = f"""
<div id="{sid}-world" class="abs" style="inset:0">
<svg class="abs" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
  <defs><clipPath id="{sid}-landclip"><path d="{M['land']}"/></clipPath>
    <filter id="{sid}-sh" x="-5%" y="-5%" width="110%" height="110%"><feDropShadow dx="7" dy="9" stdDeviation="7" flood-color="#1D1A17" flood-opacity=".45"/></filter>
    <pattern id="{sid}-dune" width="90" height="50" patternUnits="userSpaceOnUse"><path d="M0 40 q22 -14 45 0 t45 0" fill="none" stroke="#D3B98A" stroke-width="4"/></pattern></defs>
  <rect x="-200" y="-200" width="2400" height="1500" fill="#3E5675"/>
  <path d="{coast}" fill="none" stroke="#56708F" stroke-width="22" stroke-linejoin="round"/>
  <path d="{M['land']}" fill="#E9D5AC" filter="url(#{sid}-sh)"/>
  <g clip-path="url(#{sid}-landclip)"><rect x="300" y="150" width="1300" height="560" fill="url(#{sid}-dune)" opacity=".55"/></g>
  {regsvg}
  <path d="{coast}" fill="none" stroke="{OL}" stroke-width="5" stroke-linejoin="round"/>
  {big}{routesvg}{cities}{mk}
</svg></div>"""
    return body, js

def chart_shot(shot, start, dur, first):
    """'Value of gold in Cairo' style crash chart over a blurred illustration."""
    sid = shot["id"]
    L = lambda ph: round(max(0.15, at(ph) - start), 2)
    x0, x1, yh, yl = 520, 1400, 470, 760
    xc = x0 + (x1 - x0) * .22
    pa = f"M{x0} {yh} L{xc:.0f} {yh-6}"
    pb = f"M{xc:.0f} {yh-6} C{xc+40:.0f} {yh+40} {xc+40:.0f} {yl-60} {xc+90:.0f} {yl}"
    pc = f"M{xc+90:.0f} {yl} C{xc+300:.0f} {yl+6} {x1-200} {yl-24} {x1} {yl-34}"
    coins = "".join(f"<circle class='{sid}-coin' cx='{seeded(sid+str(i),120,1800):.0f}' cy='-60' r='{seeded(sid+'r'+str(i),14,26):.0f}' fill='#F2B51E' stroke='{OL}' stroke-width='5'/>" for i in range(22))
    t_fl, t_col, t_12 = L(shot["flood_at"]), L(shot["crash_at"]), L(shot["years_at"])
    body = f"""
<div id="{sid}-cam" class="abs" style="inset:0"><img class="cover" src="assets/img/{shot['bg']}.jpg" style="filter:blur(10px) brightness(.55) saturate(.8)"/></div>
<svg class="abs" width="{W}" height="{H}" overflow="visible">{coins}</svg>
<div id="{sid}-card" class="abs" style="left:380px;top:170px;width:1160px;height:760px;border-radius:30px;background:#F6EBD2;border:8px solid {OL};box-shadow:0 24px 0 rgba(43,34,48,.45)"></div>
<div id="{sid}-ttl" class="abs" style="left:380px;width:1160px;top:210px;text-align:center;font-family:Lilita;font-size:64px;color:{OL}">VALUE OF GOLD IN CAIRO</div>
<svg class="abs" width="{W}" height="{H}" overflow="visible">
  <path d="M{x0} {yl+70} L{x1} {yl+70}" stroke="{OL}" stroke-width="6" stroke-linecap="round"/>
  <text x="{x0}" y="{yl+125}" font-family="Chakra Petch" font-weight="700" font-size="40" fill="{OL}">1324</text>
  <text x="{x1}" y="{yl+125}" text-anchor="end" font-family="Chakra Petch" font-weight="700" font-size="40" fill="{OL}">1336</text>
  <path id="{sid}-pa" d="{pa}" fill="none" stroke="#C9971E" stroke-width="16" stroke-linecap="round" style="stroke-dasharray:400;stroke-dashoffset:400"/>
  <path id="{sid}-pb" d="{pb}" fill="none" stroke="#C8322B" stroke-width="16" stroke-linecap="round" style="stroke-dasharray:500;stroke-dashoffset:500"/>
  <path id="{sid}-pc" d="{pc}" fill="none" stroke="#C8322B" stroke-width="16" stroke-linecap="round" style="stroke-dasharray:900;stroke-dashoffset:900"/>
  <g id="{sid}-crash" style="opacity:0"><rect x="{xc+120:.0f}" y="{yh+30}" width="300" height="92" rx="14" fill="#C8322B" stroke="{OL}" stroke-width="7" transform="rotate(-6 {xc+270:.0f} {yh+76})"/>
  <text x="{xc+270:.0f}" y="{yh+96}" text-anchor="middle" font-family="Lilita" font-size="64" fill="#FFF6E2" transform="rotate(-6 {xc+270:.0f} {yh+76})">CRASH</text></g>
</svg>
<div id="{sid}-12" class="abs" style="left:380px;width:1160px;top:330px;text-align:center;opacity:0">
  <div class="chip" style="font-size:36px">12 YEARS LATER: STILL NOT RECOVERED</div>
  <div style="font-family:'Chakra Petch';font-weight:700;font-size:30px;color:{OL};margin-top:12px;letter-spacing:.1em">according to the scholar al-Umari</div></div>"""
    js = f"""
  tl.fromTo("#{sid}-cam", {{scale:1.1}}, {{scale:1.02, duration:{dur}, ease:"sine.inOut"}}, 0);
  tl.fromTo(["#{sid}-card","#{sid}-ttl"], {{opacity:0, y:60, scale:.94}}, {{opacity:1, y:0, scale:1, duration:.5, ease:"expo.out"}}, .25);
  tl.to("#{sid}-pa", {{strokeDashoffset:0, duration:.7, ease:"power1.inOut"}}, .7);
  tl.fromTo(".{sid}-coin", {{y:0, rotation:0}}, {{y:1250, rotation:360, duration:1.6, stagger:{{each:.06}}, ease:"power2.in"}}, {t_fl-.2:.2f});
  tl.to("#{sid}-pb", {{strokeDashoffset:0, duration:.45, ease:"power3.in"}}, {t_col-.2:.2f});
  tl.fromTo("#{sid}-crash", {{opacity:0, scale:1.8, transformOrigin:"50% 50%"}}, {{opacity:1, scale:1, duration:.3, ease:"back.out(2.4)"}}, {t_col+.25:.2f});
  tl.to("#{sid}-pc", {{strokeDashoffset:0, duration:1.6, ease:"power1.inOut"}}, {t_12-.4:.2f});
  tl.fromTo("#{sid}-12", {{opacity:0, y:14}}, {{opacity:1, y:0, duration:.35, ease:"back.out(1.8)"}}, {t_12+.3:.2f});
"""
    return body, js

KINDS = {"image": image_shot, "map": map_shot, "title": title_shot, "route": route_shot, "chart": chart_shot}

def build():
    if FILM.exists(): shutil.rmtree(FILM)
    (FILM / "compositions").mkdir(parents=True)
    shutil.copytree(ROOT / "assets", FILM / "assets")
    (FILM / "assets/img").mkdir()
    for p in (EP / "images").glob("s*"):
        shutil.copy(p, FILM / "assets/img" / p.name)
    shutil.copy(EP / "voiceover.wav", FILM / "assets/vo.wav")
    for f in ("hyperframes.json",):
        if (ROOT / f).exists(): shutil.copy(ROOT / f, FILM / f)

    shots = SB["shots"]
    starts = [0.0] + [at(s["at"]) for s in shots[1:]]
    hosts, sfx = "", []
    for i, shot in enumerate(shots):
        t0 = starts[i] - (XF if i else 0)
        t1 = starts[i + 1] if i + 1 < len(shots) else TOTAL
        dur = round(t1 - t0, 3)
        body, js = KINDS[shot["type"]](shot, t0, dur, i == 0)
        if i and XF:  # dissolve in over the previous shot
            js = f'  tl.fromTo("#{shot["id"]}-all", {{opacity:0}}, {{opacity:1, duration:{XF}, ease:"sine.inOut"}}, 0);\n' + js
        (FILM / "compositions" / f"{shot['id']}.html").write_text(scene(shot["id"], body, js))
        hosts += (f'      <div id="{shot["id"]}" data-composition-id="{shot["id"]}" data-composition-src="compositions/{shot["id"]}.html" '
                  f'data-start="{t0:.3f}" data-duration="{dur:.3f}" data-track-index="{i % 2}" data-track-kind="graphics" '
                  f'data-width="{W}" data-height="{H}" style="z-index:{i+1}"></div>\n')
        if shot["type"] in ("map", "title", "route", "chart"):
            sfx.append(("swell.wav", t0 - 0.55, 0.5))
        if shot["type"] in ("map", "route"):
            sfx.append(("paper.wav", t0 + 0.1, 0.4))
            if shot.get("ruler"): sfx.append(("pin.wav", at(shot["ruler"]) + .05, 0.4))
        if shot["type"] == "title":
            sfx.append(("boom.wav", at(shot["final_at"]) + .3, 0.85))
        if shot["type"] == "chart":
            sfx.append(("boom.wav", at(shot["crash_at"]) + .2, 0.8))
        ov = shot.get("overlay")
        if ov and ov["kind"] in ("year", "end"):
            sfx.append(("boom.wav", at(ov["at"]) - .05, 0.7))
        for fx in shot.get("sfx", []):  # per-shot sound design: {"file": "army_charge.mp3", "at": "phrase" (optional), "offset": 0, "vol": 0.5, "dur": 4}
            st = (at(fx["at"]) if fx.get("at") else t0 + XF) + fx.get("offset", 0)
            sfx.append((fx["file"], st, fx.get("vol", 0.5), fx.get("dur", min(dur, 8))))
    amb = SB.get("ambience")
    if amb: sfx.insert(0, (amb["file"], 0, amb.get("vol", 0.3), amb.get("dur", 10.0)))
    DUR = {"sea.wav": 10.0, "boom.wav": 2.4, "swell.wav": 1.1, "pin.wav": 0.18, "paper.wav": 0.6}
    sfx = [x if len(x) == 4 else (*x, DUR[x[0]]) for x in sfx]
    aud = "".join(f'      <audio id="fx{k}" class="clip" src="assets/sfx/{f}" data-start="{max(0,s):.3f}" data-duration="{min(d, TOTAL-max(0,s)):.2f}" data-track-index="{5+k}" data-volume="{v}"></audio>\n'
                  for k, (f, s, v, d) in enumerate(sfx))
    mu = SB.get("music", {"track": "fate.mp3", "volume": 0.13})
    brand_div = (f'      <div id="brand" class="clip" data-start="0" data-duration="{TOTAL}" data-track-index="2" style="position:absolute;right:46px;top:38px;z-index:95;pointer-events:none;font-family:Lilita;font-size:34px;letter-spacing:.08em;color:#FFF6E2;-webkit-text-stroke:7px #2B2230;paint-order:stroke fill;opacity:.85">{SB["brand"]}</div>\n'
                 if SB.get("brand") else "")
    index = f"""<!doctype html>
<html lang="en" data-resolution="landscape">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width={W}, height={H}" />
    <script src="assets/gsap.min.js"></script>
    <style>{FONTS}
      * {{ margin:0; padding:0; box-sizing:border-box; }}
      html, body {{ margin:0; width:{W}px; height:{H}px; overflow:hidden; background:#1B1420; }}
      #root {{ position:relative; width:100%; height:100%; }}
    </style>
  </head>
  <body>
    <div id="root" data-composition-id="main" data-start="0" data-duration="{TOTAL}" data-width="{W}" data-height="{H}">
{hosts}      <div id="vignette" class="clip" data-start="0" data-duration="{TOTAL}" data-track-index="2" style="position:absolute;inset:0;z-index:90;pointer-events:none;background:radial-gradient(ellipse at 50% 50%,rgba(0,0,0,0) 55%,rgba(30,15,10,.38) 100%)"></div>
      <div id="grain" class="clip" data-start="0" data-duration="{TOTAL}" data-track-index="2" style="position:absolute;inset:0;z-index:91;pointer-events:none;background:url(assets/grain.png);opacity:.07;mix-blend-mode:overlay"></div>
{brand_div}      <audio id="vo" class="clip" src="assets/vo.wav" data-start="{OFF}" data-track-index="3" data-volume="1"></audio>
      <audio id="music" class="clip" src="assets/music/{mu['track']}" data-start="0" data-duration="{TOTAL}" data-track-index="4" data-volume="{mu['volume']}" data-fade-in="1" data-fade-out="2.5"></audio>
{aud}    </div>
    <script>
      window.__timelines = window.__timelines || {{}};
      window.__timelines["main"] = gsap.timeline({{ paused: true }});
    </script>
  </body>
</html>
"""
    (FILM / "index.html").write_text(index)
    print(f"film: {len(shots)} shots, {TOTAL:.1f}s -> {FILM}")

if __name__ == "__main__":
    build()
