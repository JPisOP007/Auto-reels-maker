#!/usr/bin/env python3
"""
reels.py v2 — AI short-form video generator (TikTok/Reels style)

Usage:
    python reels.py --topic "Chennai"
    python reels.py --topic "Chennai" --pexels-key YOUR_KEY  # enables video clips
    python reels.py --topic "Tokyo" --voice female_us --out tokyo.mp4

Free API keys (optional but recommended):
    Pexels videos : https://www.pexels.com/api/   (free, instant)
    Pixabay videos: https://pixabay.com/api/docs/ (free, instant)

Requires: GROQ_API_KEY env var  →  https://console.groq.com
"""

import argparse, asyncio, concurrent.futures, json, math
import os, re, shutil, subprocess, sys, tempfile, time, wave
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance
from groq import Groq
import edge_tts

# ── Canvas ────────────────────────────────────────────────────────────────────
W, H   = 720, 1280          # 9:16, proper 720p vertical
FPS    = 30
SR     = 44100
GROQ_MODEL = "llama-3.3-70b-versatile"

# ── Fonts ─────────────────────────────────────────────────────────────────────
def _find_font(names):
    if sys.platform == "win32":
        dirs = [os.path.join(os.environ.get("WINDIR","C:\\Windows"), "Fonts")]
    elif sys.platform == "darwin":
        dirs = ["/Library/Fonts", "/System/Library/Fonts",
                os.path.expanduser("~/Library/Fonts")]
    else:
        dirs = ["/usr/share/fonts/truetype/dejavu",
                "/usr/share/fonts/truetype/liberation",
                "/usr/share/fonts/truetype", "/usr/share/fonts"]
    for d in dirs:
        for n in names:
            p = os.path.join(d, n)
            if os.path.exists(p):
                return p
    return None

FONT   = _find_font(["DejaVuSans.ttf",      "arial.ttf",   "Arial.ttf"])
FONT_B = _find_font(["DejaVuSans-Bold.ttf", "arialbd.ttf", "Arial Bold.ttf"])
FONT_M = _find_font(["DejaVuSansMono.ttf",  "cour.ttf",    "lucon.ttf"])

_fc = {}
def font(size, bold=False, mono=False):
    p = FONT_M if mono else (FONT_B if bold else FONT)
    k = (p, size)
    if k not in _fc:
        for candidate in ([p] if p else []) + ["arial.ttf","DejaVuSans.ttf"]:
            try:
                if candidate and os.path.exists(candidate):
                    _fc[k] = ImageFont.truetype(candidate, size); break
                _fc[k] = ImageFont.truetype(candidate, size); break
            except: pass
        else:
            _fc[k] = ImageFont.load_default()
    return _fc[k]

def hex2rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i+2], 16) for i in (0, 2, 4))

# ── HTTP helpers ──────────────────────────────────────────────────────────────
HDR = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) "
                  "Chrome/124.0.0.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9",
}

def get(url, **kw):
    return requests.get(url, headers=HDR, timeout=kw.pop("timeout",12), **kw)

def head(url, **kw):
    return requests.head(url, headers=HDR, timeout=kw.pop("timeout",8),
                         allow_redirects=True, **kw)

# ── Image search ──────────────────────────────────────────────────────────────
def _is_image_url(url):
    u = url.lower().split("?")[0]
    return any(u.endswith(e) for e in (".jpg",".jpeg",".png",".webp"))

def search_ddg(query, n=8):
    try:
        s = requests.Session(); s.headers.update(HDR)
        r = s.get("https://duckduckgo.com/", params={"q":query}, timeout=10)
        vqd = re.search(r'vqd=([0-9-]+)', r.text) or \
              re.search(r'"vqd"\s*:\s*"([^"]+)"', r.text)
        if not vqd: return []
        r2 = s.get("https://duckduckgo.com/i.js",
                   params={"q":query,"vqd":vqd.group(1),"f":",,,,,","p":"1"},
                   headers={**HDR,"Referer":"https://duckduckgo.com/"},
                   timeout=10)
        return [i["image"] for i in r2.json().get("results",[])[:n]]
    except Exception:
        return []

def search_wikipedia(topic, query, n=6):
    """
    Wikipedia image search — topic-locked.
    Always prepends the main topic so we never get wrong-location images.
    Rejects any article whose title doesn't contain at least one topic word.
    """
    topic_words = set(w.lower() for w in topic.split() if len(w) > 2)
    locked_query = f"{topic} {query}"
    urls, seen = [], set()

    # 1. Wikipedia article search
    try:
        r = get("https://en.wikipedia.org/w/api.php",
                params={"action":"query","format":"json","list":"search",
                        "srsearch":locked_query,"srlimit":"8","srnamespace":"0"})
        hits = r.json().get("query",{}).get("search",[])
        # Only accept articles whose title shares a word with the topic
        good_titles = []
        for h in hits:
            title_words = set(w.lower() for w in h["title"].split())
            if topic_words & title_words or h["title"].lower() in locked_query.lower():
                good_titles.append(h["title"])
        # Also always include the raw topic as a fallback article
        good_titles.append(topic.title())
    except Exception:
        good_titles = [topic.title()]

    for title in good_titles[:5]:
        if len(urls) >= n: break
        try:
            slug = requests.utils.quote(title.replace(" ","_"))
            r = get(f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}")
            if r.status_code != 200: continue
            d = r.json()
            for u in [d.get("originalimage",{}).get("source",""),
                      d.get("thumbnail",{}).get("source","")]:
                if u and u not in seen and _is_image_url(u):
                    # upscale thumbnail
                    u = re.sub(r'/[0-9]+px-', '/1280px-', u)
                    seen.add(u); urls.append(u)
        except Exception:
            continue

    return urls[:n]

def search_wikimedia(topic, query, n=6):
    """Wikimedia Commons — topic-locked query."""
    locked = f"{topic} {query}"
    def _wm(q, lim):
        try:
            r = get("https://commons.wikimedia.org/w/api.php",
                    params={"action":"query","format":"json",
                            "generator":"search","gsrnamespace":"6",
                            "gsrsearch":q,"gsrlimit":str(lim),
                            "prop":"imageinfo","iiprop":"url","iiurlwidth":"1280"})
            pages = r.json().get("query",{}).get("pages",{})
            out = []
            for pg in pages.values():
                ii   = pg.get("imageinfo",[{}])[0]
                url  = ii.get("thumburl") or ii.get("url","")
                name = pg.get("title","").lower()
                skip = ("icon","logo","map","diagram","flag","coat","seal",".svg","graph","chart")
                if any(x in name for x in skip): continue
                if url and _is_image_url(url): out.append(url)
            return out
        except Exception:
            return []
    urls = _wm(locked, n)
    if len(urls) < 2:
        urls += _wm(topic, n)
    seen, out = set(), []
    for u in urls:
        if u not in seen: seen.add(u); out.append(u)
    return out[:n]

def search_unsplash(query, n=4):
    words = [w for w in query.split() if len(w) > 2][:4]
    kw = ",".join(words)
    urls, seen = [], set()
    for _ in range(n * 3):
        try:
            r = head(f"https://source.unsplash.com/1080x1920/?{kw}")
            f = r.url
            if "photo" in f and f not in seen:
                seen.add(f); urls.append(f)
        except Exception: pass
        if len(urls) >= n: break
    return urls

def search_pexels_images(query, api_key, n=5):
    """Pexels image search — free API key from pexels.com"""
    try:
        r = requests.get("https://api.pexels.com/v1/search",
                         params={"query":query,"per_page":n,"orientation":"portrait"},
                         headers={"Authorization":api_key}, timeout=10)
        photos = r.json().get("photos",[])
        return [p["src"]["large2x"] for p in photos]
    except Exception:
        return []

def search_pixabay_images(query, api_key, n=5):
    """Pixabay image search — free API key from pixabay.com"""
    try:
        r = get("https://pixabay.com/api/",
                params={"key":api_key,"q":query,"image_type":"photo",
                        "orientation":"vertical","per_page":n,"safesearch":"true"})
        hits = r.json().get("hits",[])
        return [h["largeImageURL"] for h in hits]
    except Exception:
        return []

def get_images(topic, query, n=6, pexels_key=None, pixabay_key=None):
    """Try all image sources in quality order."""
    # Premium sources first if keys provided
    if pexels_key:
        urls = search_pexels_images(f"{topic} {query}", pexels_key, n)
        if urls: return urls
    if pixabay_key:
        urls = search_pixabay_images(f"{topic} {query}", pixabay_key, n)
        if urls: return urls
    urls = search_ddg(f"{topic} {query}", n)
    if urls: return urls
    urls = search_wikipedia(topic, query, n)
    if urls: return urls
    urls = search_wikimedia(topic, query, n)
    if urls: return urls
    return search_unsplash(f"{topic} {query}", n)

# ── Video clip search (Pexels / Pixabay) ─────────────────────────────────────
def search_pexels_video(query, api_key, n=3):
    try:
        r = requests.get("https://api.pexels.com/videos/search",
                         params={"query":query,"per_page":n,
                                 "orientation":"portrait","size":"medium"},
                         headers={"Authorization":api_key}, timeout=12)
        clips = []
        for v in r.json().get("videos",[]):
            # pick the smallest HD file to keep download fast
            files = sorted(v.get("video_files",[]),
                           key=lambda x: x.get("width",0))
            for f in files:
                if f.get("width",0) >= 720 and "mp4" in f.get("file_type",""):
                    clips.append(f["link"]); break
        return clips
    except Exception:
        return []

def search_pixabay_video(query, api_key, n=3):
    try:
        r = get("https://pixabay.com/api/videos/",
                params={"key":api_key,"q":query,"video_type":"film",
                        "per_page":n,"safesearch":"true"})
        clips = []
        for hit in r.json().get("hits",[]):
            vids = hit.get("videos",{})
            for size in ("medium","small","large"):
                url = vids.get(size,{}).get("url","")
                if url: clips.append(url); break
        return clips
    except Exception:
        return []

def download_file(url, path, timeout=30):
    try:
        r = requests.get(url, headers=HDR, timeout=timeout,
                         stream=True, allow_redirects=True)
        if r.status_code == 200:
            ct = r.headers.get("Content-Type","")
            if "html" in ct: return False
            with open(path,"wb") as f:
                for chunk in r.iter_content(65536): f.write(chunk)
            return True
    except Exception: pass
    return False

def fetch_media(topic, query, cache_dir, idx,
                pexels_key=None, pixabay_key=None):
    """
    Fetch one media item for a scene.
    Returns (path, kind) where kind is "video" or "image".
    Tries video first if API keys are available.
    """
    # Try video clip
    if pexels_key or pixabay_key:
        clip_query = f"{topic} {query}"
        clip_urls = []
        if pexels_key:
            clip_urls = search_pexels_video(clip_query, pexels_key, n=3)
        if not clip_urls and pixabay_key:
            clip_urls = search_pixabay_video(clip_query, pixabay_key, n=3)
        for i, url in enumerate(clip_urls):
            dest = os.path.join(cache_dir, f"clip_{idx}_{i}.mp4")
            if download_file(url, dest, timeout=40):
                # verify it's a real video
                r = subprocess.run(
                    ["ffprobe","-v","error","-show_entries",
                     "format=duration","-of","default=noprint_wrappers=1:nokey=1",dest],
                    capture_output=True, text=True)
                try:
                    if float(r.stdout.strip()) > 0.5:
                        return dest, "video"
                except: pass

    # Fall back to image
    img_urls = get_images(topic, query, n=8,
                          pexels_key=pexels_key, pixabay_key=pixabay_key)
    for i, url in enumerate(img_urls):
        u_lower = url.lower().split("?")[0]
        ext = ".png" if u_lower.endswith(".png") else \
              ".webp" if u_lower.endswith(".webp") else ".jpg"
        dest = os.path.join(cache_dir, f"img_{idx}_{i}{ext}")
        if download_file(url, dest):
            try:
                img = Image.open(dest); img.verify()
                img = Image.open(dest).convert("RGB")
                clean = os.path.join(cache_dir, f"img_{idx}_{i}_c.jpg")
                img.save(clean,"JPEG",quality=92)
                return clean, "image"
            except Exception:
                try: os.remove(dest)
                except: pass
    return None, None

# ── Image / video frame processing ───────────────────────────────────────────
def fit_crop(img, w=W, h=H):
    iw, ih = img.size
    scale  = max(w/iw, h/ih)
    nw, nh = int(iw*scale), int(ih*scale)
    img    = img.resize((nw,nh), Image.LANCZOS)
    return img.crop(((nw-w)//2, (nh-h)//2, (nw-w)//2+w, (nh-h)//2+h))

def ken_burns(img, t, dur, direction="zoom_in"):
    p = min(t / max(dur, 0.001), 1.0)
    if   direction == "zoom_in":   scale = 1.0 + 0.06*p
    elif direction == "zoom_out":  scale = 1.06 - 0.06*p
    elif direction == "pan_right": scale = 1.06
    elif direction == "pan_left":  scale = 1.06
    else:                          scale = 1.0
    nw, nh = int(W*scale), int(H*scale)
    r = img.resize((nw,nh), Image.LANCZOS)
    if direction == "pan_right":   x0 = int((nw-W)*p)
    elif direction == "pan_left":  x0 = int((nw-W)*(1-p))
    else:                          x0 = (nw-W)//2
    y0 = (nh-H)//2
    return r.crop((x0, y0, x0+W, y0+H))

def grade(img, style):
    a = np.array(img).astype(np.float32)
    if style == "warm":
        a[:,:,0] = np.clip(a[:,:,0]*1.10, 0, 255)
        a[:,:,2] = np.clip(a[:,:,2]*0.90, 0, 255)
    elif style == "cool":
        a[:,:,2] = np.clip(a[:,:,2]*1.10, 0, 255)
        a[:,:,0] = np.clip(a[:,:,0]*0.92, 0, 255)
    elif style == "dramatic":
        img = ImageEnhance.Contrast(img).enhance(1.35)
        img = ImageEnhance.Color(img).enhance(0.75)
        return img
    elif style == "vibrant":
        img = ImageEnhance.Color(img).enhance(1.5)
        img = ImageEnhance.Brightness(img).enhance(1.05)
        return img
    elif style == "dark":
        a *= 0.65
    else:
        return img
    return Image.fromarray(a.clip(0,255).astype(np.uint8))

def vignette(img, strength=0.45):
    arr  = np.array(img).astype(np.float32)
    cx, cy = W/2, H/2
    Y, X = np.ogrid[:H, :W]
    dist = np.sqrt(((X-cx)/cx)**2 + ((Y-cy)/cy)**2)
    mask = np.clip(1.0 - (dist - 0.4) * strength * 1.8, 0.25, 1.0)
    arr *= mask[:,:,np.newaxis]
    return Image.fromarray(arr.clip(0,255).astype(np.uint8))

def blend_transition(a, b, t, kind):
    t = max(0.0, min(1.0, t))
    if kind == "crossfade":
        return Image.blend(a, b, t)
    elif kind == "slide_up":
        f = a.copy(); f.paste(b, (0, H - int(H*t))); return f
    elif kind == "slide_left":
        f = a.copy(); f.paste(b, (W - int(W*t), 0)); return f
    elif kind == "zoom_blur":
        scale = 1.0 + 0.35*t
        nw, nh = int(W*scale), int(H*scale)
        z = a.resize((nw,nh),Image.LANCZOS).crop(((nw-W)//2,(nh-H)//2,(nw+W)//2,(nh+H)//2))
        return Image.blend(z.filter(ImageFilter.GaussianBlur(t*10)), b, t)
    elif kind == "flash":
        white = Image.new("RGB",(W,H),(255,255,255))
        if t < 0.5: return Image.blend(a, white, t*2)
        else:       return Image.blend(white, b, (t-0.5)*2)
    return Image.blend(a, b, t)

def load_video_frames(video_path, target_fps=FPS, max_dur=12.0):
    """
    Pre-load a video clip into a list of PIL images, resized/cropped to W×H.
    Returns list of PIL images sampled at target_fps.
    Much faster than seeking per-frame during render.
    """
    import cv2
    cap     = cv2.VideoCapture(video_path)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # sample every Nth source frame to hit target_fps
    step    = max(1, int(src_fps / target_fps))
    frames  = []
    fi      = 0
    max_f   = int(min(total, max_dur * src_fps))
    while fi < max_f:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, frame = cap.read()
        if not ok: break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = fit_crop(Image.fromarray(rgb))
        frames.append(img)
        fi += step
    cap.release()
    return frames if frames else [Image.new("RGB",(W,H),(10,10,25))]

# Cache: video_path -> list of PIL frames
_video_cache = {}

def get_video_frame(video_path, t):
    """Get a video frame at time t (seconds) from pre-loaded cache."""
    if video_path not in _video_cache:
        _video_cache[video_path] = load_video_frames(video_path)
    frames = _video_cache[video_path]
    idx = int(t * FPS) % len(frames)
    return frames[idx]

# ── Text rendering ────────────────────────────────────────────────────────────
def draw_text_outlined(draw, text, x, y, f, fill, outline=(0,0,0), thickness=3):
    """Draw text with a solid outline for readability on any background."""
    for dx in range(-thickness, thickness+1):
        for dy in range(-thickness, thickness+1):
            if dx*dx + dy*dy <= thickness*thickness + 1:
                draw.text((x+dx, y+dy), text, font=f, fill=outline)
    draw.text((x, y), text, font=f, fill=fill)

def draw_caption(draw, img_rgba, text, progress, accent="#FFD700"):
    """
    TikTok-style caption: large, centred in the frame,
    with a semi-transparent rounded pill behind each line.
    progress 0→1: pop-in animation.
    """
    if not text.strip(): return

    acc   = hex2rgb(accent)
    ease  = 1 - (1 - min(progress,1.0))**3
    alpha = int(255 * ease)
    scale = 0.85 + 0.15 * ease          # slight size pop

    # Split into lines of max ~14 chars for big text
    words = text.upper().split()
    lines, cur = [], ""
    for w in words:
        test = (cur + " " + w).strip()
        if len(test) > 14 and cur:
            lines.append(cur.strip()); cur = w
        else:
            cur = test
    if cur: lines.append(cur.strip())

    fsize = int(88 * scale)
    f     = font(fsize, bold=True)

    # Vertical centre: place in middle-lower third (55-75% down)
    total_h = len(lines) * (fsize + 16)
    y_start = int(H * 0.52) - total_h // 2
    y_off   = int(30 * (1 - ease))   # slide up animation

    for li, line in enumerate(lines):
        lw   = int(draw.textlength(line, font=f))
        x    = (W - lw) // 2
        y    = y_start + li * (fsize + 16) + y_off

        # pill background
        pad = 18
        pill = [x - pad, y - 8, x + lw + pad, y + fsize + 8]
        overlay = Image.new("RGBA", (W, H), (0,0,0,0))
        od = ImageDraw.Draw(overlay)
        od.rounded_rectangle(pill, radius=14,
                              fill=(0, 0, 0, int(165 * ease)))
        img_rgba.alpha_composite(overlay)
        draw = ImageDraw.Draw(img_rgba)  # redraw after composite

        # first line: accent colour; rest: white
        col = (*acc, alpha) if li == 0 else (255, 255, 255, alpha)
        draw_text_outlined(draw, line, x, y, f,
                           fill=col, outline=(0,0,0,int(220*ease)), thickness=2)

def draw_badge(draw, img_rgba, topic, accent, global_t):
    """Hashtag badge at top — fades in then stays."""
    a  = min(1.0, global_t / 0.5)
    if a <= 0: return
    f    = font(32, bold=True)
    text = f"#{topic.replace(' ','').lower()[:18]}"
    tw   = int(draw.textlength(text, font=f))
    pad  = 20
    bx   = (W - tw - pad*2) // 2
    acc  = hex2rgb(accent)
    ov   = Image.new("RGBA", (W, H), (0,0,0,0))
    od   = ImageDraw.Draw(ov)
    od.rounded_rectangle([bx, 60, bx+tw+pad*2, 108], radius=24,
                          fill=(*acc, int(200*a)))
    od.text((bx+pad, 68), text, font=f,
            fill=(255,255,255,int(230*a)))
    img_rgba.alpha_composite(ov)

def draw_progress_bar(img_rgba, progress, accent):
    acc = hex2rgb(accent)
    ov  = Image.new("RGBA", (W, H), (0,0,0,0))
    d   = ImageDraw.Draw(ov)
    d.rectangle([0, H-8, W, H],        fill=(30,30,30,140))
    d.rectangle([0, H-8, int(W*progress), H], fill=(*acc, 230))
    img_rgba.alpha_composite(ov)

def draw_title_overlay(img_rgba, title, global_t):
    """Big centred title for first 3 seconds."""
    if global_t >= 3.0 or not title: return
    prog = min(1.0, global_t / 0.4)
    ease = 1 - (1-prog)**3
    fade_out = min(1.0, (3.0 - global_t) / 0.5) if global_t > 2.5 else 1.0
    alpha = ease * fade_out

    ov = Image.new("RGBA", (W, H), (0,0,0,0))
    d  = ImageDraw.Draw(ov)

    # semi-dark scrim so title is always readable
    d.rectangle([0, H//2-160, W, H//2+160], fill=(0,0,0,int(120*alpha)))

    words = title.split(); lines = []; cur = ""
    f = font(72, bold=True)
    for w in words:
        test = (cur+" "+w).strip()
        if d.textlength(test, font=f) > W - 60 and cur:
            lines.append(cur.strip()); cur = w
        else: cur = test
    if cur: lines.append(cur.strip())

    y_off = int(20*(1-ease))
    ty    = H//2 - len(lines)*46 + y_off
    for line in lines:
        lw = int(d.textlength(line, font=f))
        draw_text_outlined(d, line, (W-lw)//2, ty, f,
                           fill=(255,255,255,int(255*alpha)),
                           outline=(0,0,0,int(200*alpha)), thickness=3)
        ty += 90
    ov.alpha_composite(ov)
    img_rgba.alpha_composite(ov)

# ── Audio ─────────────────────────────────────────────────────────────────────
def make_music(dur, mood, sr=SR):
    n   = int(dur * sr)
    buf = np.zeros(n, dtype=np.float32)

    def tone(start, length, freq, amp, wtype="sine"):
        s0 = int(start*sr); s1 = min(n, s0+int(length*sr))
        if s0 >= s1: return
        t = np.arange(s1-s0, dtype=np.float32) / sr
        if   wtype=="sine":   w = np.sin(2*np.pi*freq*t)
        elif wtype=="square": w = np.sign(np.sin(2*np.pi*freq*t))
        elif wtype=="tri":    w = 2*np.abs(2*(t*freq-np.floor(t*freq+0.5)))-1
        elif wtype=="noise":  w = np.random.uniform(-1,1,len(t)).astype(np.float32)
        else:                 w = np.sin(2*np.pi*freq*t)
        fade = min(int(0.02*sr), len(w))
        env  = np.ones(len(w))
        env[:fade] = np.linspace(0,1,fade)
        env[-fade:] = np.linspace(1,0,fade)
        buf[s0:s1] += w * env * amp

    if mood in ("inspiring","uplifting","happy","upbeat"):
        prog = [(261.6,0),(349.2,1),(392.0,2),(523.3,3)]
        for cyc in range(int(dur//4)+2):
            for f,i in prog:
                tone(cyc*4+i, 0.9, f,    0.055, "tri")
                tone(cyc*4+i, 0.9, f*2,  0.022, "sine")
        for i in range(int(dur*2)):
            tone(i*0.5, 0.06, 8000, 0.018, "square")
        for i in range(int(dur)):
            tone(i, 0.08, 65.4, 0.09, "sine")
    elif mood in ("mysterious","dark","dramatic"):
        for f,a in [(55,0.07),(82.4,0.045),(110,0.025)]:
            tone(0, dur, f, a, "sine")
        minor = [220,247,262,294,330,349,392]
        t0 = 0.0
        while t0 < dur:
            tone(t0, 0.3, np.random.choice(minor), 0.065, "tri")
            t0 += np.random.uniform(0.4, 1.3)
    elif mood in ("calm","relaxing","peaceful"):
        for cyc in range(int(dur//8)+2):
            for f in [261.6, 329.6, 392.0]:
                tone(cyc*8,   3.8, f,       0.038, "sine")
                tone(cyc*8+4, 3.8, f*1.125, 0.038, "sine")
        for i in range(int(dur//2)+1):
            tone(i*2, 0.5, 65.4, 0.048, "sine")
    else:  # neutral
        for i in range(int(dur*2)): tone(i*0.5, 0.09, 80,   0.09, "sine")
        for i in range(int(dur*2)): tone(i*0.5+0.25, 0.06, 4000, 0.022, "square")
        for cyc in range(int(dur//4)+2):
            tone(cyc*4, 3.8, 130.8, 0.038, "tri")
            tone(cyc*4+2, 1.8, 110.0, 0.038, "tri")

    fade = min(int(2.0*sr), n//4)
    buf[:fade]  *= np.linspace(0, 1, fade)
    buf[-fade:] *= np.linspace(1, 0, fade)
    return buf

def mix_audio(music, voice_path, out_path, music_vol=0.16, sr=SR):
    mpath = out_path.replace(".wav","_bg.wav")
    m     = music / max(np.max(np.abs(music)), 1e-9) * 0.9
    with wave.open(mpath,'w') as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sr)
        wf.writeframes((m*32767).astype(np.int16).tobytes())
    cmd = ["ffmpeg","-y","-i",voice_path,"-i",mpath,
           "-filter_complex",
           f"[1:a]volume={music_vol}[bg];"
           f"[0:a][bg]amix=inputs=2:duration=first:dropout_transition=3[o]",
           "-map","[o]","-ar",str(sr), out_path]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0: shutil.copy(voice_path, out_path)

def audio_dur(path):
    r = subprocess.run(
        ["ffprobe","-v","error","-show_entries","format=duration",
         "-of","default=noprint_wrappers=1:nokey=1", path],
        capture_output=True, text=True)
    try: return float(r.stdout.strip())
    except: return 60.0

# ── Groq script generation ────────────────────────────────────────────────────
SCRIPT_PROMPT = """You are a viral short-form video scriptwriter.
Given a topic, write a 8-10 scene short-form video script.

CRITICAL RULES:
- Each scene has its OWN "narration" — the exact words spoken while that scene plays.
  Narration should be 1-3 punchy sentences. No filler, no "um", no transitions like "next".
- All narrations combined should total ~50-60 seconds of speaking time.
- image_query MUST start with the exact topic name for accurate image search.
  BAD:  "crowded street market"
  GOOD: "Chennai crowded street market"
- First scene narration must open with a shocking/surprising fact or hook.
- transitions: crossfade | slide_up | slide_left | zoom_blur | flash
- grade: warm | cool | dramatic | vibrant | dark | none
- kb_direction: zoom_in | zoom_out | pan_right | pan_left
- music_mood: inspiring | mysterious | dramatic | calm | upbeat

Output ONLY valid JSON, no markdown:
{
  "title": "hook line max 6 words",
  "scenes": [
    {
      "image_query": "TOPIC specific visual query",
      "narration": "Exact words spoken during this scene. Keep it punchy.",
      "transition": "crossfade",
      "grade": "warm",
      "kb_direction": "zoom_in"
    }
  ],
  "accent_color": "#hexcolor",
  "music_mood": "inspiring"
}"""

def generate_script(topic, api_key):
    client = Groq(api_key=api_key)
    print("  Generating script...")
    resp = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role":"system","content":SCRIPT_PROMPT},
                  {"role":"user","content":f"Topic: {topic}"}],
        temperature=0.85, max_tokens=2500)
    raw = resp.choices[0].message.content.strip()
    raw = re.sub(r"^```[a-z]*\n?","",raw,flags=re.MULTILINE)
    raw = re.sub(r"```$","",raw,flags=re.MULTILINE).strip()
    script = json.loads(raw)
    print(f"  {len(script['scenes'])} scenes, mood: {script.get('music_mood')}")
    return script

# ── Per-scene TTS with word timestamps ────────────────────────────────────────
async def _tts_with_words(text, voice, audio_path, words_path):
    """Generate TTS audio AND collect word-level timestamps."""
    comm   = edge_tts.Communicate(text, voice)
    words  = []   # list of {"word": str, "start": float, "end": float}
    chunks = []
    async for chunk in comm.stream():
        if chunk["type"] == "audio":
            chunks.append(chunk["data"])
        elif chunk["type"] == "WordBoundary":
            # edge-tts gives offset in 100-nanosecond units
            start = chunk["offset"]  / 1e7
            dur   = chunk["duration"]/ 1e7
            words.append({"word": chunk["text"], "start": start, "end": start+dur})
    with open(audio_path, "wb") as f:
        for c in chunks: f.write(c)
    with open(words_path, "w") as f:
        json.dump(words, f)

def tts_scene(text, voice, audio_path, words_path):
    asyncio.run(_tts_with_words(text, voice, audio_path, words_path))

def build_word_caption_timeline(scenes):
    """
    Build a caption timeline from actual word timestamps.
    Each entry: {"start": float, "end": float, "text": str}
    Groups words into lines of 3-4 words max for readability.
    scene["_word_offset"] is the global start time of that scene.
    """
    timeline = []
    WORDS_PER_LINE = 4

    for scene in scenes:
        offset = scene.get("_word_offset", 0.0)
        words  = scene.get("_words", [])
        if not words:
            continue
        # group into chunks of WORDS_PER_LINE
        for i in range(0, len(words), WORDS_PER_LINE):
            chunk = words[i:i+WORDS_PER_LINE]
            text  = " ".join(w["word"] for w in chunk)
            start = offset + chunk[0]["start"]
            end   = offset + chunk[-1]["end"] + 0.15   # small grace
            timeline.append({"start": start, "end": end, "text": text})

    return timeline

# ── Main render ───────────────────────────────────────────────────────────────
def render(topic, api_key, voice, out_path,
           pexels_key=None, pixabay_key=None):

    work       = Path(tempfile.mkdtemp(prefix="reels_"))
    media_dir  = work/"media";  media_dir.mkdir()

    # 1. Script
    script    = generate_script(topic, api_key)
    scenes    = script["scenes"]
    accent    = script.get("accent_color","#FFD700")
    mood      = script.get("music_mood","neutral")
    title     = script.get("title","")

    # 2. Per-scene TTS with word timestamps — generates one audio clip per scene
    print("  Generating voiceover (per-scene)...")
    audio_dir = work/"audio"; audio_dir.mkdir()

    async def _gen_all():
        tasks = []
        for i, scene in enumerate(scenes):
            narr = scene.get("narration","").strip()
            if not narr:
                narr = scene.get("caption", topic)
            ap = str(audio_dir/f"scene_{i:02d}.mp3")
            wp = str(audio_dir/f"scene_{i:02d}_words.json")
            tasks.append(_tts_with_words(narr, voice, ap, wp))
        await asyncio.gather(*tasks)

    asyncio.run(_gen_all())

    # Load word timestamps and actual durations per scene
    scene_offsets = []
    global_offset = 0.0
    for i, scene in enumerate(scenes):
        ap = str(audio_dir/f"scene_{i:02d}.mp3")
        wp = str(audio_dir/f"scene_{i:02d}_words.json")
        dur = audio_dur(ap) if os.path.exists(ap) else 3.0
        dur = max(dur, 1.5)   # minimum scene length
        words = []
        if os.path.exists(wp):
            with open(wp) as f:
                words = json.load(f)
        scene["duration"]      = dur
        scene["_word_offset"]  = global_offset
        scene["_words"]        = words
        scene["_audio_path"]   = ap
        scene_offsets.append(global_offset)
        global_offset += dur

    total_dur = global_offset
    print(f"  Voice: {total_dur:.1f}s total across {len(scenes)} scenes")

    # Concatenate scene audio files into one voice track
    voice_raw  = str(work/"voice.mp3")
    list_file  = str(work/"concat.txt")
    with open(list_file,"w") as f:
        for i in range(len(scenes)):
            ap = str(audio_dir/f"scene_{i:02d}.mp3")
            if os.path.exists(ap):
                f.write(f"file '{ap}'\n")
    subprocess.run(["ffmpeg","-y","-f","concat","-safe","0",
                    "-i",list_file,"-c","copy",voice_raw],
                   capture_output=True)

    # 3. Fetch media — PARALLEL
    print(f"  Fetching media ({len(scenes)} scenes, parallel)...")
    has_video_keys = bool(pexels_key or pixabay_key)

    def fetch_one(args):
        i, s = args
        q = s.get("image_query", topic)
        path, kind = fetch_media(topic, q, str(media_dir), i,
                                 pexels_key, pixabay_key)
        return i, q, path, kind

    results = [None] * len(scenes)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(fetch_one,(i,s)): i for i,s in enumerate(scenes)}
        for fut in concurrent.futures.as_completed(futs):
            try:
                i, q, path, kind = fut.result()
                results[i] = (q, path, kind)
            except Exception as e:
                print(f"  [fetch error: {e}]")
    # fill any None slots with fallback
    for i in range(len(results)):
        if results[i] is None:
            results[i] = (scenes[i].get("image_query",""), None, None)

    # Pre-process: load & grade each scene's base image/video
    scene_media = []   # list of (graded_pil_image OR video_path, kind, kb_dir)
    for i, (q, path, kind) in enumerate(results):
        g = scenes[i].get("grade","none")
        kb = scenes[i].get("kb_direction","zoom_in")
        if kind == "image" and path:
            print(f"  [{i+1}/{len(scenes)}] ✓ img  {q[:45]}")
            img = grade(fit_crop(Image.open(path).convert("RGB")), g)
            scene_media.append((img, "image", kb))
        elif kind == "video" and path:
            print(f"  [{i+1}/{len(scenes)}] ✓ vid  {q[:45]}")
            scene_media.append((path, "video", kb))
        else:
            print(f"  [{i+1}/{len(scenes)}] ✗ fallback")
            fb = Image.new("RGB",(W,H),(10,10,25))
            d  = ImageDraw.Draw(fb)
            # gradient
            arr = np.array(fb).astype(np.float32)
            for y in range(H):
                arr[y,:] = [10+y*0.02, 10+y*0.01, 25+y*0.03]
            fb = Image.fromarray(arr.clip(0,255).astype(np.uint8))
            scene_media.append((fb, "image", kb))

    cap_timeline = build_word_caption_timeline(scenes)

    # Pre-load all video clips into memory (avoids repeated file opens during render)
    print("  Pre-loading video frames...")
    for sm in scene_media:
        base_m, kind_m, _ = sm
        if kind_m == "video":
            load_video_frames(base_m)   # warms _video_cache
    print(f"  Cache: {len(_video_cache)} video(s) loaded")

    # 4 + 5 + 6. Render frames → pipe directly to FFmpeg (no PNG files on disk)
    # Also synthesise music in parallel while FFmpeg is waiting for frames.
    print("  Synthesising music...")
    music = make_music(total_dur + 2, mood)
    mixed = str(work/"mixed.wav")
    mix_audio(music, voice_raw, mixed)

    print("  Rendering + encoding (piped)...")
    TRANS     = int(FPS * 0.45)
    total_frames = int(total_dur * FPS)

    # Start FFmpeg reading raw RGB frames from stdin
    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgb24",
        "-r", str(FPS), "-i", "pipe:0",
        "-i", mixed,
        "-c:v", "libx264", "-preset", "fast",
        "-crf", "23", "-maxrate", "2500k", "-bufsize", "5000k",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest", "-movflags", "+faststart",
        out_path
    ]
    ffmpeg = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE,
                              stderr=subprocess.DEVNULL)

    frame_idx  = 0
    report_at  = total_frames // 4  # report progress at 25%, 50%, 75%

    # Pre-compute cumulative scene start times (avoids O(n²) sum inside loop)
    scene_starts = []
    t = 0.0
    for s in scenes:
        scene_starts.append(t)
        t += s["duration"]

    for si, scene in enumerate(scenes):
        dur   = scene["duration"]
        nf    = int(dur * FPS)
        trans = scene.get("transition", "crossfade")
        base, kind, kb = scene_media[si]
        next_base, next_kind, next_kb = (
            scene_media[si+1] if si < len(scenes)-1 else (base, kind, kb)
        )
        scene_t0 = scene_starts[si]

        for fi in range(nf):
            local_t  = fi / FPS
            global_t = scene_t0 + local_t
            progress = global_t / total_dur

            # current frame
            if kind == "video":
                cur = vignette(get_video_frame(base, local_t))
            else:
                cur = vignette(ken_burns(base, local_t, dur, kb))

            # transition blend
            if fi >= nf - TRANS and si < len(scenes) - 1:
                t_prog = (fi - (nf - TRANS)) / TRANS
                nxt    = (vignette(get_video_frame(next_base, 0.0))
                          if next_kind == "video"
                          else vignette(ken_burns(next_base, 0.0,
                                                  scenes[si+1]["duration"],
                                                  next_kb)))
                cur = blend_transition(cur, nxt, t_prog, trans)

            # overlays
            img_rgba = cur.convert("RGBA")
            draw     = ImageDraw.Draw(img_rgba)
            draw_badge(draw, img_rgba, topic, accent, global_t)
            draw_title_overlay(img_rgba, title, global_t)

            for cap in cap_timeline:
                if cap["start"] <= global_t <= cap["end"]:
                    cd  = cap["end"] - cap["start"]
                    ct  = global_t - cap["start"]
                    p   = (ct/0.3 if ct < 0.3
                           else (cd-ct)/0.3 if ct > cd-0.3
                           else 1.0)
                    draw_caption(draw, img_rgba, cap["text"],
                                 max(0.0, min(1.0, p)), accent)
                    draw = ImageDraw.Draw(img_rgba)

            draw_progress_bar(img_rgba, progress, accent)

            # write raw RGB bytes directly to FFmpeg stdin
            ffmpeg.stdin.write(img_rgba.convert("RGB").tobytes())
            frame_idx += 1

            if frame_idx % report_at == 0:
                pct = int(frame_idx / total_frames * 100)
                print(f"    {frame_idx}/{total_frames} frames  ({pct}%)")

    ffmpeg.stdin.close()
    ffmpeg.wait()
    if ffmpeg.returncode != 0:
        print("FFmpeg error — check output path or disk space"); sys.exit(1)
    print(f"  {frame_idx} frames encoded")

    shutil.rmtree(work, ignore_errors=True)
    print(f"\n✅  {out_path}  ({os.path.getsize(out_path)/1e6:.1f} MB, {total_dur:.0f}s)")

# ── CLI ────────────────────────────────────────────────────────────────────────
VOICES = {
    "male_us":   "en-US-GuyNeural",
    "female_us": "en-US-JennyNeural",
    "male_uk":   "en-GB-RyanNeural",
    "female_uk": "en-GB-SoniaNeural",
    "male_au":   "en-AU-WilliamNeural",
}

def main():
    p = argparse.ArgumentParser(
        description="AI short-form video generator v2",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python reels.py --topic "Chennai"
  python reels.py --topic "Tokyo" --voice female_us
  python reels.py --topic "Amazon Rainforest" --pexels-key YOUR_KEY

Free API keys for video clips:
  Pexels  → https://www.pexels.com/api/      (instant, free)
  Pixabay → https://pixabay.com/api/docs/    (instant, free)
        """
    )
    p.add_argument("--topic",        required=True)
    p.add_argument("--voice",        default="male_us", choices=list(VOICES))
    p.add_argument("--out",          default=None)
    p.add_argument("--api-key",      default=None, help="Groq API key")
    p.add_argument("--pexels-key",   default=None, help="Pexels API key (enables video clips)")
    p.add_argument("--pixabay-key",  default=None, help="Pixabay API key (enables video clips)")
    args = p.parse_args()

    api_key = args.api_key or os.environ.get("GROQ_API_KEY","")
    if not api_key:
        print("Error: GROQ_API_KEY not set. https://console.groq.com"); sys.exit(1)

    pexels  = args.pexels_key  or os.environ.get("PEXELS_API_KEY","")  or None
    pixabay = args.pixabay_key or os.environ.get("PIXABAY_API_KEY","") or None

    safe = re.sub(r"[^\w\-]","_", args.topic.lower())[:40]
    out  = args.out or f"{safe}.mp4"
    voice = VOICES[args.voice]

    print(f"\n🎬  Reels v2  |  topic: '{args.topic}'  |  voice: {voice}")
    if pexels:  print(f"    Pexels key: set  → video clips enabled")
    if pixabay: print(f"    Pixabay key: set → video clips enabled")
    print()

    t0 = time.time()
    render(args.topic, api_key, voice, out,
           pexels_key=pexels, pixabay_key=pixabay)
    print(f"    Time: {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()