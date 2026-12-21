#!/usr/bin/env python3
"""
Layered crowd compositor: every person is generated alone (one prompt, one character card, solid green background), then
placed into the scene here. Faces cannot mix because no two people ever share a generation.

    python scripts/crowd_compose.py layout.json out.mp4

layout.json:
{
  "size": [720, 480], "fps": 24, "frames": 49,
  "background": "bg.mp4"            # a generated empty-street clip, an image, or "#202030" for a flat colour
  "layers": [
    {"video": "hero1.mp4", "x": 0.30, "y": 0.95, "height": 0.62,   # x = centre, y = feet (0..1), height = fraction of frame
     "key": "green", "flip": false, "offset": 0, "tint": [1,1,1], "shadow": true, "dx": 0.0}   # dx: walk, frame-widths per second
  ]
}
Optional "scene" block turns on the cinematic pass (unified look, motion, camera, atmosphere):
  "scene": {
    "light":  {"from": "right", "color": [1.0, 0.62, 0.32], "rim": 0.6},     # sun side + warm rim light on every person
    "grade":  0.45,                                                        # 0..1 pull every person's colours toward the background
    "haze":   {"color": [0.95, 0.62, 0.45], "amount": 0.22},               # dusk haze, thicker on far rows
    "lamp":   {"x": 0.22, "y": 0.2, "radius": 0.3, "color": [1.0, 0.78, 0.42], "strength": 0.35, "flicker": 0.3},
    "embers": 70, "smoke": 0.22, "wind": 1.0,                              # drifting foreground particles, sway of hair/clothes
    "camera": {"push": 0.14, "parallax": 1.0, "drift": 0.004, "dof": 1.6}  # slow low-angle dolly in, depth-split zoom, blur
  }
Per layer extras: "lean": 0.05 (slowly leans toward the camera), "sway": 1.0 (wind multiplier for this person).
Layers are drawn far to near (smaller y first). Foreground = anything that is not the key colour (estimated from the clip
border), soft edge + green despill. Works best on flat-colour anime frames.
"""
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageFilter


def read_frames(path, w=None, h=None, n=None):
    """All frames as uint8 (T,H,W,3). Size is probed when not given."""
    if w is None:
        pr = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                             "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True).stdout.strip()
        w, h = map(int, pr.split(","))
    cmd = ["ffmpeg", "-v", "error", "-i", str(path)] + (["-frames:v", str(n)] if n else []) + \
          ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def key_alpha(frames, key="green"):
    """alpha (T,H,W) float in [0,1] and despilled rgb (T,H,W,3)."""
    ch = {"green": 1, "blue": 2}[key]
    other = [i for i in range(3) if i != ch]
    f = frames.astype(np.float32) / 255.0
    score = f[..., ch] - f[..., other].max(-1)                     # how much more key-coloured than anything else
    border = np.concatenate([score[:, :6].ravel(), score[:, -6:].ravel(), score[:, :, :6].ravel(), score[:, :, -6:].ravel()])
    k = float(np.median(border))
    k = max(k, 0.25)                                               # a clip with no clean green border still keys sanely
    alpha = np.clip(1.0 - (score - 0.30 * k) / (0.35 * k), 0.0, 1.0)
    rgb = f.copy()
    rgb[..., ch] = np.minimum(rgb[..., ch], f[..., other].max(-1))  # despill
    if key == "green":
        # yellow-green halo: warm light baked into a clip makes the edge between a lit person and the green screen
        # yellow, which the green test keeps. Drop yellow-green pixels that sit right next to removed background.
        r_, g_, b_ = f[..., 0], f[..., 1], f[..., 2]
        yellowish = (g_ > 0.45) & (b_ < 0.55 * g_) & (r_ > 0.6 * g_) & (g_ >= 0.85 * r_)
        bgmask = (alpha < 0.2).astype(np.uint8) * 255
        near = np.stack([np.asarray(Image.fromarray(m).filter(ImageFilter.MaxFilter(9))) for m in bgmask]) > 0
        alpha = np.where(yellowish & near, 0.0, alpha)
    # soft fade at the frame border: a person who is cut off by the clip edge fades out instead of ending in a hard line
    t_, h_, w_ = alpha.shape
    e = min(12, h_ // 20)
    ramp_y = np.clip(np.minimum(np.arange(h_), np.arange(h_)[::-1]) / max(e, 1), 0, 1)
    ramp_x = np.clip(np.minimum(np.arange(w_), np.arange(w_)[::-1]) / max(e, 1), 0, 1)
    alpha = alpha * ramp_y[None, :, None] * ramp_x[None, None, :]
    return alpha.astype(np.float32), rgb


def make_sprite(path, key, height_px, flip, frames_n):
    fr = read_frames(path, n=frames_n)
    alpha, rgb = key_alpha(fr, key)
    mask = alpha.max(0) > 0.5
    ys, xs = np.where(mask)
    if len(ys) == 0:
        raise SystemExit(f"{path}: nothing left after keying (is the background really {key}?)")
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    sprites = []
    scale = height_px / (y1 - y0)
    size = (max(1, round((x1 - x0) * scale)), max(1, round((y1 - y0) * scale)))
    for t in range(len(fr)):
        rgba = np.dstack([rgb[t, y0:y1, x0:x1], alpha[t, y0:y1, x0:x1, None]])
        im = Image.fromarray((rgba * 255).astype(np.uint8), "RGBA").resize(size, Image.LANCZOS)
        if flip:
            im = im.transpose(Image.FLIP_LEFT_RIGHT)
        sprites.append(np.asarray(im).astype(np.float32) / 255.0)
    return sprites


def background(spec, w, h, n):
    if isinstance(spec, str) and spec.startswith("#"):
        c = np.array([int(spec[i:i + 2], 16) for i in (1, 3, 5)], np.uint8)
        return np.broadcast_to(c, (n, h, w, 3)).copy()
    if str(spec).lower().endswith((".png", ".jpg", ".jpeg")):
        im = np.asarray(Image.open(spec).convert("RGB").resize((w, h), Image.LANCZOS))
        return np.broadcast_to(im, (n, h, w, 3)).copy()
    fr = [np.asarray(Image.fromarray(f).resize((w, h), Image.LANCZOS)) for f in read_frames(spec, n=n)]
    while len(fr) < n:
        fr.append(fr[-1])
    return np.stack(fr[:n])


def composite(layout):
    if "scene" in layout:
        return composite_scene(layout)
    w, h = layout.get("size", [720, 480])
    n, fps = layout.get("frames", 49), layout.get("fps", 24)
    canvas = background(layout["background"], w, h, n).astype(np.float32) / 255.0
    layers = sorted(layout["layers"], key=lambda L: L["y"])        # far (small y) first
    for L in layers:
        spr = make_sprite(L["video"], L.get("key", "green"), L.get("height", 0.5) * h, L.get("flip", False), n)
        off, tint = L.get("offset", 0), np.array(L.get("tint", [1, 1, 1]), np.float32)
        for t in range(n):
            s = spr[(t + off) % len(spr)]
            sh, sw = s.shape[:2]
            cx = (L["x"] + L.get("dx", 0.0) * t / fps) * w
            x0, y0 = int(round(cx - sw / 2)), int(round(L["y"] * h - sh))
            if L.get("shadow", True):                              # soft ellipse under the feet
                yy, xx = np.ogrid[:h, :w]
                e = ((xx - cx) / (sw * 0.45)) ** 2 + ((yy - L["y"] * h) / (sh * 0.05 + 2)) ** 2
                canvas[t] *= (1 - 0.28 * np.clip(1 - e, 0, 1))[..., None]
            cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x0 + sw, w), min(y0 + sh, h)
            if cx1 <= cx0 or cy1 <= cy0:
                continue
            piece = s[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
            a = piece[..., 3:4]
            canvas[t, cy0:cy1, cx0:cx1] = piece[..., :3] * tint * a + canvas[t, cy0:cy1, cx0:cx1] * (1 - a)
    return (np.clip(canvas, 0, 1) * 255).astype(np.uint8), fps



# ---------------------------------------------------------------- cinematic pass ("scene" block)
from PIL import ImageFilter  # noqa: E402


def _ease(u):
    return u * u * (3 - 2 * u)


def _noise1d(n, fps, seed, speed=3.0):
    """smooth pseudo-random signal in about [-1, 1] (sum of sines) for lamp flicker."""
    r = np.random.RandomState(seed)
    t = np.arange(n) / fps
    return sum(np.sin(2 * np.pi * (speed * (i + 1) * 0.7 + r.rand()) * t + r.rand() * 6.28) / (i + 1) for i in range(4)) / 2.0


def _wind_sway(rgba, amp, t_sec, phase):
    """shear the sprite sideways, more at the top: hair, coat and cloth blow in the wind. rgba: (H,W,4) float."""
    hh, ww = rgba.shape[:2]
    rows = np.arange(hh)
    top = (1 - rows / max(hh - 1, 1)) ** 1.7
    sig = np.sin(2 * np.pi * 0.85 * t_sec + phase) + 0.45 * np.sin(2 * np.pi * 2.3 * t_sec + 1.7 * phase)
    shift = np.round(amp * ww * top * sig).astype(int)
    cols = (np.arange(ww)[None, :] - shift[:, None]).clip(0, ww - 1)
    return np.take_along_axis(rgba, cols[..., None].repeat(4, 2), 1)


def _relight(rgba, scene, bg_mean, side):
    """pull colours toward the scene, add warm rim light on the sun side and a soft falloff on the shadow side."""
    rgb, a = rgba[..., :3].copy(), rgba[..., 3]
    g = float(scene.get("grade", 0.45))
    gain = bg_mean / max(float(bg_mean.mean()), 1e-4)
    rgb *= 1 + g * (gain - 1)                                                     # warm ambient from the street
    hh, ww = a.shape
    xs = np.linspace(0, 1, ww)[None, :]
    toward = xs if side > 0 else 1 - xs                                           # 1 on the sun side
    rgb *= (1 - 0.20 * (1 - toward))[..., None]                                   # shadow side a little darker
    light = scene.get("light", {})
    k = max(1, round(ww * 0.014))
    shifted = np.roll(a, -k * side, axis=1)                                       # pixel that is nearer to the sun
    rim = np.clip(a - shifted, 0, 1) * a
    rim = np.asarray(Image.fromarray((rim * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(max(0.8, k * 0.6)))) / 255.0
    col = np.array(light.get("color", [1.0, 0.62, 0.32]), np.float32)
    rgb += rim[..., None] * col * float(light.get("rim", 0.6)) * 1.4
    return np.dstack([np.clip(rgb, 0, 1), a])


def _cast_shadow(canvas, alpha_img, cx, feet_y, side, strength=0.6):
    """flattened silhouette on the ground (away from the sun) + a tight contact patch under the feet."""
    w_, h_ = alpha_img.size
    sh_h = max(3, int(h_ * 0.2))
    sh = alpha_img.transpose(Image.FLIP_TOP_BOTTOM).resize((w_, sh_h), Image.BILINEAR)
    shear = -side * 0.9 * w_ / max(sh_h, 1) * 0.5
    sh = sh.transform((w_ + int(abs(shear) * sh_h) + 6, sh_h), Image.AFFINE, (1, -shear, 0 if shear < 0 else -shear * sh_h, 0, 1, 0),
                      Image.BILINEAR).filter(ImageFilter.GaussianBlur(2.2))
    m = np.asarray(sh).astype(np.float32) / 255.0
    x0, y0 = int(round(cx - w_ / 2)), int(round(feet_y))
    H, W = canvas.shape[:2]
    x1, y1 = min(x0 + m.shape[1], W), min(y0 + m.shape[0], H)
    if x1 > max(x0, 0) and y1 > max(y0, 0):
        xs0, ys0 = max(x0, 0), max(y0, 0)
        mm = m[ys0 - y0:y1 - y0, xs0 - x0:x1 - x0, None] * strength
        canvas[ys0:y1, xs0:x1] *= 1 - mm * (1 - np.array([0.45, 0.42, 0.56], np.float32))
    yy, xx = np.ogrid[:H, :W]                                                     # contact patch
    e = ((xx - cx) / (w_ * 0.30)) ** 2 + ((yy - feet_y) / (max(h_ * 0.018, 2.0))) ** 2
    canvas *= (1 - 0.40 * np.clip(1 - e, 0, 1) ** 1.5)[..., None]


def _embers(canvas, t, fps, n, zf, wind, seed, w, h):
    if n <= 0:
        return
    r = np.random.RandomState(seed)
    x0, y0, spd, vx, sz, ph = r.rand(n), r.rand(n), 0.05 + 0.13 * r.rand(n), (0.02 + 0.05 * r.rand(n)) * wind, 1 + 2.2 * r.rand(n), r.rand(n) * 6.28
    tau = t / fps
    px, py = (x0 + vx * tau) % 1.0, (y0 - spd * tau) % 1.0
    px, py = (w / 2 + (px * w - w / 2) * zf), (h / 2 + (py * h - h / 2) * zf)
    for i in range(n):
        s_ = sz[i] * zf
        rad = int(s_ * 3) + 1
        xi, yi = int(px[i]), int(py[i])
        xa, xb, ya, yb = max(xi - rad, 0), min(xi + rad + 1, w), max(yi - rad, 0), min(yi + rad + 1, h)
        if xb <= xa or yb <= ya:
            continue
        gy, gx = np.mgrid[ya:yb, xa:xb]
        k = np.exp(-(((gx - px[i]) ** 2 + (gy - py[i]) ** 2) / (s_ ** 2 + 0.3)))
        tw = 0.55 + 0.45 * np.sin(tau * 6 + ph[i])
        canvas[ya:yb, xa:xb] += (k * tw * 0.9)[..., None] * np.array([1.0, 0.55, 0.2], np.float32)


def _smoke_plane(w, h, seed):
    r = np.random.RandomState(seed)
    small = r.rand(14, 40).astype(np.float32)
    big = Image.fromarray((small * 255).astype(np.uint8)).resize((w * 2, h), Image.BICUBIC).filter(ImageFilter.GaussianBlur(10))
    a = np.asarray(big).astype(np.float32) / 255.0
    return np.clip((a - 0.42) * 3.0, 0, 1)


def composite_scene(layout):
    w, h = layout.get("size", [720, 480])
    n, fps = layout.get("frames", 49), layout.get("fps", 24)
    sc = layout["scene"]
    side = 1 if sc.get("light", {}).get("from", "right") == "right" else -1
    cam = sc.get("camera", {})
    push, par, drift, dof = float(cam.get("push", 0.12)), float(cam.get("parallax", 1.0)), float(cam.get("drift", 0.004)), float(cam.get("dof", 1.5))
    wind = float(sc.get("wind", 1.0))
    bg = background(layout["background"], w, h, n)
    bg_mean = bg.reshape(-1, 3).mean(0).astype(np.float32) / 255.0
    layers = sorted(layout["layers"], key=lambda L: L["y"])
    sprites = [make_sprite(L["video"], L.get("key", "green"), L.get("height", 0.5) * h, L.get("flip", False), n) for L in layers]
    lamp = sc.get("lamp")
    fl = _noise1d(n, fps, 3)
    smoke = _smoke_plane(w, h, 5) if sc.get("smoke", 0) > 0 else None
    haze = sc.get("haze", {})
    hcol = np.array(haze.get("color", [0.95, 0.62, 0.45]), np.float32)
    out = np.empty((n, h, w, 3), np.uint8)
    for t in range(n):
        u = _ease(t / max(n - 1, 1))
        tsec = t / fps
        dx = drift * w * np.sin(2 * np.pi * 0.17 * tsec + 0.4)
        dy = drift * h * np.sin(2 * np.pi * 0.23 * tsec + 1.1)

        def zoom(depth):                                                         # nearer things zoom (and drift) more
            return 1 + push * u * max(0.15, 1 + par * (depth - 0.5) * 1.7), 0.35 + depth

        zb, db = zoom(0.0)
        img = Image.fromarray(bg[t])
        if dof > 0:
            img = img.filter(ImageFilter.GaussianBlur(dof * 0.9))
        img = img.resize((int(w * zb) + 1, int(h * zb) + 1), Image.BICUBIC)
        ox, oy = (img.width - w) / 2 - dx * db, (img.height - h) / 2 - dy * db
        canvas = np.asarray(img.crop((int(round(ox)), int(round(oy)), int(round(ox)) + w, int(round(oy)) + h))).astype(np.float32) / 255.0
        if lamp:
            lx, ly = (w / 2 + (lamp["x"] * w - w / 2) * zb), (h / 2 + (lamp["y"] * h - h / 2) * zb)
            rr = lamp.get("radius", 0.3) * w * zb
            gy, gx = np.mgrid[:h, :w]
            glow = np.exp(-(((gx - lx) ** 2 + (gy - ly) ** 2) / rr ** 2))
            f = 1 + float(lamp.get("flicker", 0.3)) * fl[t]
            canvas += (glow * lamp.get("strength", 0.35) * f)[..., None] * np.array(lamp.get("color", [1, .78, .42]), np.float32)
        else:
            f = 1.0
        for L, spr in zip(layers, sprites):
            depth = float(np.clip((L["y"] - 0.6) / 0.4, 0, 1))
            z, dd = zoom(depth)
            z *= 1 + float(L.get("lean", 0.0)) * u
            ph = (hash(L["video"]) % 628) / 100.0 + 0.3 * layers.index(L)
            s0 = spr[(t + L.get("offset", 0)) % len(spr)]
            s0 = _wind_sway(s0, 0.016 * wind * float(L.get("sway", 1.0)) * (0.7 + 0.3 * depth), tsec, ph)
            s0 = _relight(s0, sc, bg_mean, side)
            sh0, sw0 = s0.shape[:2]
            br = 1 + 0.008 * np.sin(2 * np.pi * 0.4 * tsec + ph)                 # breathing
            im = Image.fromarray((s0 * 255).astype(np.uint8), "RGBA")
            size = (max(2, int(sw0 * z)), max(2, int(sh0 * z * br)))
            im = im.resize(size, Image.LANCZOS)
            a_img = im.split()[3]
            far = 1 - depth                                                      # far rows: hazier, slightly soft
            if dof > 0 and far > 0.35:
                im = im.filter(ImageFilter.GaussianBlur(dof * 0.55 * far))
            arr = np.asarray(im).astype(np.float32) / 255.0
            hz = float(haze.get("amount", 0.2)) * (0.25 + 0.75 * far)
            arr[..., :3] = arr[..., :3] * np.array(L.get("tint", [1, 1, 1]), np.float32)
            arr[..., :3] = arr[..., :3] * (1 - hz) + hcol * hz * float(bg_mean.mean() * 1.6)
            feet = h / 2 + (L["y"] * h - h / 2) * z - dy * dd
            cx = w / 2 + ((L["x"] + L.get("dx", 0.0) * tsec) * w - w / 2) * z - dx * dd
            if L.get("shadow", True):
                _cast_shadow(canvas, a_img, cx, feet, side, strength=0.55 * (0.5 + 0.5 * depth) + 0.15)
            x0, y0 = int(round(cx - size[0] / 2)), int(round(feet - size[1]))
            cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x0 + size[0], w), min(y0 + size[1], h)
            if cx1 <= cx0 or cy1 <= cy0:
                continue
            piece = arr[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
            a = piece[..., 3:4]
            lit = 1 + 0.06 * (f - 1) if lamp else 1.0                            # lamp flicker reaches the people too
            canvas[cy0:cy1, cx0:cx1] = piece[..., :3] * lit * a + canvas[cy0:cy1, cx0:cx1] * (1 - a)
        zf = 1 + push * u * (1 + par * 0.9)
        if smoke is not None:
            sx = int((tsec * 14 * wind) % w)
            win = smoke[:, sx:sx + w]
            vert = np.linspace(0.6, 1.0, h)[:, None] ** 2
            al = (win * float(sc["smoke"]) * vert)[..., None]
            canvas = canvas * (1 - al) + np.array([0.30, 0.19, 0.17], np.float32) * al
        _embers(canvas, t, fps, int(sc.get("embers", 0)), zf, wind, 11, w, h)
        yy, xx = np.mgrid[:h, :w]                                                # soft vignette
        vg = 1 - 0.28 * (((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2) / 2
        out[t] = (np.clip(canvas * vg[..., None], 0, 1) * 255).astype(np.uint8)
    return out, fps


def write(frames, fps, out):
    t, h, w, _ = frames.shape
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
                          "-i", "-", "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
    p.communicate(frames.tobytes())


def main():
    layout_path, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
    layout = json.load(open(layout_path))
    os.chdir(os.path.dirname(layout_path))                          # clip paths are relative to the layout file
    frames, fps = composite(layout)
    write(frames, fps, out)
    print(f"wrote {sys.argv[2]}: {len(frames)} frames, {len(layout['layers'])} layers")


if __name__ == "__main__":
    main()
