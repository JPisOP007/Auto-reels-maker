#!/usr/bin/env python3
"""
reels.py v3 — AI short-form video generator (TikTok/Reels style)
Now uses Pollinations.ai for FREE AI-generated images (no API key needed!)

Usage:
    python reels.py --topic "Chennai"
    python reels.py --topic "Tokyo" --voice female_us --out tokyo.mp4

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

def download_file(url, path, timeout=60):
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

# ── Pollinations.ai image generation ─────────────────────────────────────────
def generate_image_pollinations(prompt, width=W, height=H, seed=None, retries=5):
    """
    Generate an image using Pollinations.ai — completely free, no API key needed.
    Correct URL format: https://image.pollinations.ai/prompt/{text}?width=&height=&model=flux
    """
    from io import BytesIO

    # Pollinations wants spaces as underscores or %20 in the PATH segment
    clean_prompt = prompt.strip().replace("\n", " ")
    # Use underscores in the path (as shown in official docs/examples)
    path_prompt  = clean_prompt.replace(" ", "_")

    base_url = f"https://image.pollinations.ai/prompt/{path_prompt}"
    params = {
        "width":   width,
        "height":  height,
        "model":   "turbo",  # turbo is less strict on brand/trademark content
        "nologo":  "true",
        "enhance": "false",
    }
    if seed is not None:
        params["seed"] = seed

    for attempt in range(retries):
        try:
            print(f"    🎨 [{attempt+1}/{retries}] {clean_prompt[:55]}...")
            r = requests.get(base_url, params=params, timeout=120)
            ct = r.headers.get("Content-Type", "")
            if r.status_code == 200 and "image" in ct:
                img = Image.open(BytesIO(r.content)).convert("RGB")
                print(f"    ✅ Done {img.size}")
                return img
            elif r.status_code == 429:
                wait = 20 + attempt * 10
                print(f"    ⚠ Rate limited — waiting {wait}s...")
                time.sleep(wait)
            elif r.status_code == 500:
                print(f"    ⚠ Server error — waiting 10s...")
                time.sleep(10)
            else:
                print(f"    ⚠ Status {r.status_code} ct={ct} — waiting 8s...")
                time.sleep(8)
        except Exception as e:
            wait = 8 + attempt * 5
            print(f"    ⚠ Error: {e} — waiting {wait}s...")
            time.sleep(wait)

    return None

# Brand/trademark words that trigger Pollinations content filter
_BRAND_WORDS = {
    "asus","apple","samsung","microsoft","dell","hp","lenovo","sony","lg",
    "google","amazon","meta","nvidia","intel","amd","qualcomm","huawei",
    "xiaomi","oppo","vivo","realme","oneplus","motorola","nokia","ericsson",
}

def _strip_brands(text):
    """Remove brand names from prompt to avoid Pollinations 500 content filter."""
    words = text.split()
    cleaned = [w for w in words if w.lower().strip(",.!?") not in _BRAND_WORDS]
    return " ".join(cleaned) if cleaned else text

def build_generation_prompt(topic, image_query, grade_style="none"):
    """
    Build a rich Pollinations prompt from the scene image_query.
    Strips brand names to avoid content filter 500 errors.
    """
    style_map = {
        "warm":     "golden hour lighting, warm tones, cinematic",
        "cool":     "blue hour, cool tones, cinematic photography",
        "dramatic": "dramatic lighting, high contrast, cinematic",
        "vibrant":  "vibrant colors, saturated, editorial photography",
        "dark":     "dark moody atmosphere, low key lighting",
        "none":     "photorealistic, high quality, 8k",
    }
    style   = style_map.get(grade_style, "photorealistic, high quality")
    cleaned = _strip_brands(image_query)
    return f"{cleaned}, {style}, vertical portrait 9:16, professional photography"

def fetch_media_generated(topic, query, cache_dir, idx, grade_style="none"):
    """
    Generate one image using Pollinations.ai for a scene.
    Returns (path, "image") or (None, None) on failure.
    """
    prompt = build_generation_prompt(topic, query, grade_style)
    dest   = os.path.join(cache_dir, f"gen_{idx}.jpg")

    img = generate_image_pollinations(prompt, width=W, height=H, seed=idx*7+42)
    if img is not None:
        img.save(dest, "JPEG", quality=92)
        return dest, "image"

    # fallback: solid gradient so rendering never breaks
    print(f"    ✗ Generation failed for scene {idx}, using fallback")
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

# ── Text rendering ────────────────────────────────────────────────────────────
def draw_text_outlined(draw, text, x, y, f, fill, outline=(0,0,0), thickness=3):
    for dx in range(-thickness, thickness+1):
        for dy in range(-thickness, thickness+1):
            if dx*dx + dy*dy <= thickness*thickness + 1:
                draw.text((x+dx, y+dy), text, font=f, fill=outline)
    draw.text((x, y), text, font=f, fill=fill)

def draw_caption(draw, img_rgba, text, progress, accent="#FFD700"):
    if not text.strip(): return

    acc   = hex2rgb(accent)
    ease  = 1 - (1 - min(progress,1.0))**3
    alpha = int(255 * ease)
    scale = 0.85 + 0.15 * ease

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

    total_h = len(lines) * (fsize + 16)
    y_start = int(H * 0.52) - total_h // 2
    y_off   = int(30 * (1 - ease))

    for li, line in enumerate(lines):
        lw   = int(draw.textlength(line, font=f))
        x    = (W - lw) // 2
        y    = y_start + li * (fsize + 16) + y_off

        pad = 18
        pill = [x - pad, y - 8, x + lw + pad, y + fsize + 8]
        overlay = Image.new("RGBA", (W, H), (0,0,0,0))
        od = ImageDraw.Draw(overlay)
        od.rounded_rectangle(pill, radius=14,
                              fill=(0, 0, 0, int(165 * ease)))
        img_rgba.alpha_composite(overlay)
        draw = ImageDraw.Draw(img_rgba)

        col = (*acc, alpha) if li == 0 else (255, 255, 255, alpha)
        draw_text_outlined(draw, line, x, y, f,
                           fill=col, outline=(0,0,0,int(220*ease)), thickness=2)

def draw_badge(draw, img_rgba, topic, accent, global_t):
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
    if global_t >= 3.0 or not title: return
    prog = min(1.0, global_t / 0.4)
    ease = 1 - (1-prog)**3
    fade_out = min(1.0, (3.0 - global_t) / 0.5) if global_t > 2.5 else 1.0
    alpha = ease * fade_out

    ov = Image.new("RGBA", (W, H), (0,0,0,0))
    d  = ImageDraw.Draw(ov)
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
    else:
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

async def _tts(text, voice, path):
    await edge_tts.Communicate(text, voice).save(path)

def tts(text, voice, path):
    asyncio.run(_tts(text, voice, path))

def audio_dur(path):
    r = subprocess.run(
        ["ffprobe","-v","error","-show_entries","format=duration",
         "-of","default=noprint_wrappers=1:nokey=1", path],
        capture_output=True, text=True)
    try: return float(r.stdout.strip())
    except: return 60.0

# ── Groq script generation ────────────────────────────────────────────────────
SCRIPT_PROMPT = """You are a viral short-form video scriptwriter.
Given a topic, output a JSON object. Rules:
- "voiceover": punchy 60-second narration. Start with shocking fact. Short sentences. No filler.
- "scenes": 8-12 scenes totalling ~60s. image_query must be SPECIFIC and VISUAL.
  CRITICAL: image_query must always start with the exact topic name so image generation finds the right subject.
  BAD:  "busy traffic roads at night"
  GOOD: "Chennai traffic busy roads night"
- transitions: crossfade | slide_up | slide_left | zoom_blur | flash
- grade: warm | cool | dramatic | vibrant | dark | none
- kb_direction: zoom_in | zoom_out | pan_right | pan_left
- music_mood: inspiring | mysterious | dramatic | calm | upbeat

Output ONLY valid JSON, no markdown:
{
  "title": "hook (max 6 words)",
  "voiceover": "...",
  "scenes": [
    {
      "image_query": "TOPIC specific visual query",
      "caption": "MAX 5 WORDS PUNCHY",
      "duration": 5.0,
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
        temperature=0.85, max_tokens=2000)
    raw = resp.choices[0].message.content.strip()
    raw = re.sub(r"^```[a-z]*\n?","",raw,flags=re.MULTILINE)
    raw = re.sub(r"```$","",raw,flags=re.MULTILINE).strip()
    script = json.loads(raw)
    print(f"  {len(script['scenes'])} scenes, mood: {script.get('music_mood')}")
    return script

def build_cap_timeline(scenes):
    tl, t = [], 0.0
    for s in scenes:
        dur = float(s.get("duration", 5.0))
        cap = s.get("caption","").strip()
        if cap:
            tl.append({"start": t+0.35, "end": t+dur-0.4, "text": cap})
        t += dur
    return tl

# ── Main render ───────────────────────────────────────────────────────────────
def render(topic, api_key, voice, out_path):

    work       = Path(tempfile.mkdtemp(prefix="reels_"))
    frames_dir = work/"frames"; frames_dir.mkdir()
    media_dir  = work/"media";  media_dir.mkdir()

    # 1. Script
    script    = generate_script(topic, api_key)
    scenes    = script["scenes"]
    voiceover = script["voiceover"]
    accent    = script.get("accent_color","#FFD700")
    mood      = script.get("music_mood","neutral")
    title     = script.get("title","")

    # 2. TTS
    voice_raw = str(work/"voice.mp3")
    print("  Generating voiceover...")
    tts(voiceover, voice, voice_raw)
    voice_dur = audio_dur(voice_raw)
    print(f"  Voice: {voice_dur:.1f}s")

    # Scale scene durations to voice
    raw_total = sum(float(s.get("duration",5.0)) for s in scenes)
    scale     = voice_dur / raw_total if raw_total > 0 else 1.0
    for s in scenes:
        s["duration"] = float(s.get("duration",5.0)) * scale
    total_dur = sum(s["duration"] for s in scenes)

    # 3. Generate images via Pollinations.ai — PARALLEL
    print(f"\n  🎨 Generating {len(scenes)} images with Pollinations.ai (parallel)...")
    print(f"  (This may take 1-3 min depending on Pollinations load)\n")

    def generate_one(args):
        i, s = args
        q = s.get("image_query", topic)
        g = s.get("grade", "none")
        path, kind = fetch_media_generated(topic, q, str(media_dir), i, g)
        return i, q, path, kind

    results = [None] * len(scenes)
    # Sequential — Pollinations rate-limits aggressive parallel requests
    for i, s in enumerate(scenes):
        print(f"\n  Scene {i+1}/{len(scenes)}")
        _, q, path, kind = generate_one((i, s))
        results[i] = (q, path, kind)
        if i < len(scenes) - 1:
            time.sleep(16)  # anonymous tier = 1 req/15s

    # Pre-process: load & grade each scene's image
    scene_media = []
    for i, (q, path, kind) in enumerate(results):
        g  = scenes[i].get("grade","none")
        kb = scenes[i].get("kb_direction","zoom_in")
        if kind == "image" and path:
            img = grade(fit_crop(Image.open(path).convert("RGB")), g)
            scene_media.append((img, "image", kb))
        else:
            # Gradient fallback
            arr = np.zeros((H, W, 3), dtype=np.float32)
            for y in range(H):
                arr[y,:] = [10+y*0.02, 10+y*0.01, 25+y*0.03]
            fb = Image.fromarray(arr.clip(0,255).astype(np.uint8))
            scene_media.append((fb, "image", kb))

    cap_timeline = build_cap_timeline(scenes)

    # 4. Render frames
    print("\n  Rendering frames...")
    TRANS  = int(FPS * 0.45)
    frame_idx = 0

    for si, scene in enumerate(scenes):
        dur   = scene["duration"]
        nf    = int(dur * FPS)
        trans = scene.get("transition","crossfade")
        base, kind, kb = scene_media[si]
        next_base, next_kind, next_kb = scene_media[si+1] if si < len(scenes)-1 \
                                        else (base, kind, kb)
        next_g = scenes[si+1].get("grade","none") if si < len(scenes)-1 else "none"

        for fi in range(nf):
            local_t  = fi / FPS
            global_t = sum(s["duration"] for s in scenes[:si]) + local_t
            progress = global_t / total_dur

            cur = vignette(ken_burns(base, local_t, dur, kb))

            if fi >= nf - TRANS and si < len(scenes) - 1:
                t_prog = (fi - (nf - TRANS)) / TRANS
                nxt    = vignette(ken_burns(next_base, 0.0,
                                            scenes[si+1]["duration"], next_kb))
                cur    = blend_transition(cur, nxt, t_prog, trans)

            img_rgba = cur.convert("RGBA")
            draw     = ImageDraw.Draw(img_rgba)

            draw_badge(draw, img_rgba, topic, accent, global_t)
            draw_title_overlay(img_rgba, title, global_t)

            for cap in cap_timeline:
                if cap["start"] <= global_t <= cap["end"]:
                    cd  = cap["end"] - cap["start"]
                    ct  = global_t - cap["start"]
                    if   ct < 0.3:       prog = ct / 0.3
                    elif ct > cd - 0.3:  prog = (cd - ct) / 0.3
                    else:                prog = 1.0
                    draw_caption(draw, img_rgba, cap["text"],
                                 max(0.0, min(1.0, prog)), accent)
                    draw = ImageDraw.Draw(img_rgba)

            draw_progress_bar(img_rgba, progress, accent)

            img_rgba.convert("RGB").save(frames_dir/f"frame_{frame_idx:05d}.png")
            frame_idx += 1

        if (si+1) % 4 == 0:
            print(f"    {frame_idx} / ~{int(total_dur*FPS)} frames")

    print(f"  {frame_idx} frames total")

    # 5. Music
    print("  Synthesising music...")
    music  = make_music(total_dur + 2, mood)
    mixed  = str(work/"mixed.wav")
    mix_audio(music, voice_raw, mixed)

    # 6. FFmpeg
    print("  FFmpeg compositing...")
    cmd = ["ffmpeg","-y",
           "-framerate", str(FPS),
           "-i", str(frames_dir/"frame_%05d.png"),
           "-i", mixed,
           "-c:v","libx264","-preset","fast","-crf","18",
           "-pix_fmt","yuv420p",
           "-c:a","aac","-b:a","192k",
           "-shortest","-movflags","+faststart",
           out_path]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print("FFmpeg error:", r.stderr[-400:]); sys.exit(1)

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
        description="AI short-form video generator v3 (Pollinations.ai)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python reels.py --topic "Chennai"
  python reels.py --topic "Tokyo" --voice female_us
  python reels.py --topic "Amazon Rainforest" --out rainforest.mp4

No API keys needed beyond GROQ_API_KEY!
Images are AI-generated for free via Pollinations.ai
        """
    )
    p.add_argument("--topic",   required=True)
    p.add_argument("--voice",   default="male_us", choices=list(VOICES))
    p.add_argument("--out",     default=None)
    p.add_argument("--api-key", default=None, help="Groq API key")
    args = p.parse_args()

    api_key = args.api_key or os.environ.get("GROQ_API_KEY","")
    if not api_key:
        print("Error: GROQ_API_KEY not set. https://console.groq.com"); sys.exit(1)

    safe = re.sub(r"[^\w\-]","_", args.topic.lower())[:40]
    out  = args.out or f"{safe}.mp4"
    voice = VOICES[args.voice]

    print(f"\n🎬  Reels v3  |  topic: '{args.topic}'  |  voice: {voice}")
    print(f"    Images: Pollinations.ai (free, AI-generated)\n")

    t0 = time.time()
    render(args.topic, api_key, voice, out)
    print(f"    Time: {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()