"""Cinematic 1920x1080 renderer for LunarLander-v3.

Draws the environment's *actual* Box2D state (lander body, legs, terrain,
helipad, engine particles) with our own art: night-sky gradient, stars,
shaded regolith, glowing exhaust. Nothing is invented: every shape on screen
comes from the physics world the agent is acting in.

Make the env with render_mode="rgb_array" (Gymnasium only spawns exhaust
particles when a render mode is set) but never call env.render(): Gymnasium
decays particle lifetimes inside render(), so this renderer applies the same
decay itself (ttl -= 0.15 per frame).
Particles only collide with the ground, never the lander, so the agent's
trajectory is identical with either renderer.
"""
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

W, H = 1920, 1080
S = W / 20.0                 # px per world unit (world is 20 units wide)
Y_BOTTOM = 13.333 - H / S    # world y at the bottom edge (top edge = spawn height)
SS = 2                       # supersampling for anti-aliased shapes

ASSETS = os.path.join(os.path.dirname(__file__), "..", "assets", "fonts")


def to_px(x, y, k=1.0):
    return (x * S * k, (H - (y - Y_BOTTOM) * S) * k)


def _sky():
    t = np.linspace(0.0, 1.0, H)[:, None]
    top, bottom = np.array([4, 5, 14]), np.array([28, 34, 66])
    rows = (top * (1 - t) + bottom * t ** 1.6).astype(np.uint8)
    img = np.repeat(rows[:, None, :], W, axis=1).reshape(H, W, 3)
    return Image.fromarray(img)


def _stars(rng):
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for _ in range(520):
        x, y = rng.uniform(0, W), rng.uniform(0, H * 0.85)
        r = rng.choice([1.0, 1.4, 2.0, 2.8], p=[0.5, 0.3, 0.15, 0.05])
        a = int(rng.uniform(140, 255))
        d.ellipse([x - r, y - r, x + r, y + r], fill=(225, 232, 255, a))
        if r >= 2.8:  # faint halo on the brightest few
            d.ellipse([x - 2.5 * r, y - 2.5 * r, x + 2.5 * r, y + 2.5 * r], fill=(180, 200, 255, 9))
    return layer


def _planet():
    """A distant earth-like planet, top right."""
    size = 300
    layer = Image.new("RGBA", (size * SS, size * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    c, r = size * SS // 2, 64 * SS
    for i in range(30, 0, -1):  # atmosphere glow
        rr = r + i * 2.2 * SS
        d.ellipse([c - rr, c - rr, c + rr, c + rr], fill=(80, 140, 255, int(5 * (30 - i) / 30) + 1))
    d.ellipse([c - r, c - r, c + r, c + r], fill=(46, 98, 186, 255))
    d.ellipse([c - r * 0.55, c - r * 0.6, c + r * 0.1, c + r * 0.05], fill=(64, 140, 92, 255))
    d.ellipse([c + r * 0.1, c + r * 0.15, c + r * 0.65, c + r * 0.6], fill=(70, 146, 96, 255))
    shadow = Image.new("RGBA", layer.size, (0, 0, 0, 0))
    ds = ImageDraw.Draw(shadow)
    off = r * 0.55
    ds.ellipse([c - r + off, c - r + off * 0.4, c + r + off, c + r + off * 0.4], fill=(4, 6, 16, 215))
    mask = Image.new("L", layer.size, 0)
    ImageDraw.Draw(mask).ellipse([c - r, c - r, c + r, c + r], fill=255)
    shadow.putalpha(Image.fromarray(np.minimum(np.asarray(shadow)[..., 3], np.asarray(mask))))
    layer = Image.alpha_composite(layer, shadow)
    return layer.resize((size, size), Image.LANCZOS)


def _terrain(u, rng):
    """Shaded ground polygon built from the env's own terrain line."""
    pts = []
    for poly in u.sky_polys:  # each sky poly's first two points are the terrain segment
        pts.append(poly[0])
        pts.append(poly[1])
    k = SS
    line = [to_px(x, y, k) for x, y in pts]
    ground = line + [(W * k, H * k), (0, H * k)]

    # vertical gradient fill clipped to the ground polygon
    mask = Image.new("L", (W * k, H * k), 0)
    ImageDraw.Draw(mask).polygon(ground, fill=255)
    t = np.linspace(0, 1, H * k)[:, None]
    top, bot = np.array([150, 152, 162]), np.array([52, 54, 66])
    rows = (top * (1 - t) + bot * t).astype(np.uint8)
    fill = Image.fromarray(np.repeat(rows[:, None, :], W * k, axis=1).reshape(H * k, W * k, 3))
    layer = Image.new("RGBA", (W * k, H * k), (0, 0, 0, 0))
    layer.paste(fill, (0, 0), mask)

    d = ImageDraw.Draw(layer)
    # craters, only inside the ground
    craters = Image.new("RGBA", layer.size, (0, 0, 0, 0))
    dc = ImageDraw.Draw(craters)
    for _ in range(46):
        x = rng.uniform(0, W * k)
        y = rng.uniform(0.82, 1.0) * H * k
        rx = rng.uniform(14, 60) * k
        ry = rx * rng.uniform(0.25, 0.4)
        dc.ellipse([x - rx, y - ry, x + rx, y + ry], fill=(30, 32, 42, 110))
        dc.arc([x - rx, y - ry, x + rx, y + ry], 200, 340, fill=(190, 192, 205, 90), width=2 * k)
    craters.putalpha(Image.fromarray(np.minimum(np.asarray(craters)[..., 3], np.asarray(mask))))
    layer = Image.alpha_composite(layer, craters)
    d = ImageDraw.Draw(layer)
    d.line(line, fill=(222, 224, 235, 255), width=3 * k, joint="curve")  # sunlit rim

    # helipad: lit strip + two flags
    y = u.helipad_y
    xa, ya = to_px(u.helipad_x1, y, k)
    xb, _ = to_px(u.helipad_x2, y, k)
    d.rectangle([xa, ya - 3 * k, xb, ya + 4 * k], fill=(70, 74, 88, 255))
    for i in range(9):
        lx = xa + (xb - xa) * (i + 0.5) / 9
        d.ellipse([lx - 4 * k, ya - 2 * k, lx + 4 * k, ya + 6 * k], fill=(120, 255, 170, 255))
    for x in (u.helipad_x1, u.helipad_x2):
        px, py = to_px(x, y, k)
        top_y = py - 1.6 * S * k
        d.line([(px, py), (px, top_y)], fill=(235, 235, 240, 255), width=3 * k)
        d.polygon([(px, top_y), (px + 40 * k, top_y + 11 * k), (px, top_y + 22 * k)],
                  fill=(255, 196, 40, 255))
    return layer.resize((W, H), Image.LANCZOS)


class PrettyRenderer:
    """Call reset(env) after env.reset(), then frame(env) after every env.step()."""

    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        self._base_sky = _sky()
        stars = _stars(rng)
        self._base_sky.paste(stars, (0, 0), stars)
        planet = _planet()
        self._base_sky.paste(planet, (W - 760, 150), planet)  # top-right corner is the facecam
        self._rng = rng
        self.bg = None

    def reset(self, env):
        u = env.unwrapped
        bg = self._base_sky.copy().convert("RGBA")
        bg = Image.alpha_composite(bg, _terrain(u, np.random.default_rng(1234)))
        self.bg = bg.convert("RGB")

    def frame(self, env, action=None):
        """action: the discrete action the agent just took (draws the jet cone)."""
        u = env.unwrapped
        for p in u.particles:          # same decay env.render() would apply
            p.ttl -= 0.15
        img = self.bg.copy()

        # exhaust glow: additive and blurred, computed only inside the particles' bounding box
        live = []
        for p in u.particles:
            if p.ttl > 0:
                x, y = to_px(p.position.x, p.position.y)
                live.append((x, y, float(np.clip(p.ttl, 0, 1))))
        if live:
            m = 70
            bx0 = int(max(0, min(x for x, _, _ in live) - m))
            by0 = int(max(0, min(y for _, y, _ in live) - m))
            bx1 = int(min(W, max(x for x, _, _ in live) + m))
            by1 = int(min(H, max(y for _, y, _ in live) + m))
            if bx1 > bx0 and by1 > by0:
                glow = Image.new("RGB", (bx1 - bx0, by1 - by0), (0, 0, 0))
                dg = ImageDraw.Draw(glow)
                for x, y, a in live:
                    r = 7 + 16 * (1 - a)
                    col = (int(255 * a + 120 * (1 - a)), int(200 * a ** 1.5 + 40 * (1 - a)),
                           int(90 * a ** 3))
                    x, y = x - bx0, y - by0
                    dg.ellipse([x - r, y - r, x + r, y + r], fill=col)
                wide = np.asarray(glow.filter(ImageFilter.GaussianBlur(14)), dtype=np.uint16)
                tight = np.asarray(glow.filter(ImageFilter.GaussianBlur(4)), dtype=np.uint16) // 2
                arr = np.array(img, dtype=np.uint16)
                arr[by0:by1, bx0:bx1] += wide + tight
                img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

        # lander + legs, supersampled in a crop around the craft
        cx, cy = to_px(u.lander.position.x, u.lander.position.y)
        half = 150
        x0, y0 = int(cx - half), int(cy - half)
        crop = Image.new("RGBA", (2 * half * SS, 2 * half * SS), (0, 0, 0, 0))
        d = ImageDraw.Draw(crop)

        def local(v):
            px, py = to_px(v[0], v[1])
            return ((px - x0) * SS, (py - y0) * SS)

        for leg in u.legs:
            for f in leg.fixtures:
                pts = [local(leg.transform * v) for v in f.shape.vertices]
                d.polygon(pts, fill=(150, 156, 172, 255), outline=(60, 64, 80, 255), width=2 * SS)
                foot = local(leg.transform * f.shape.vertices[0])
                ok = leg.ground_contact
                rr = 5 * SS
                d.ellipse([foot[0] - rr, foot[1] - rr, foot[0] + rr, foot[1] + rr],
                          fill=(120, 255, 170, 255) if ok else (90, 94, 110, 255))
        body = u.lander
        rng = self._rng
        jets = []
        if action == 2:   # main engine: downward from the belly
            L = rng.uniform(16, 26)
            jets.append(([(-6, -10), (6, -10)], (0, -10 - L), 1.0))
        elif action == 1:  # left engine fires out of the left side
            L = rng.uniform(9, 14)
            jets.append(([(-17, 1), (-17, -5)], (-17 - L, -2), 0.7))
        elif action == 3:  # right engine fires out of the right side
            L = rng.uniform(9, 14)
            jets.append(([(17, 1), (17, -5)], (17 + L, -2), 0.7))
        for base, tip, w in jets:
            b = [body.transform * (x / 30, y / 30) for x, y in base]
            t = body.transform * (tip[0] / 30, tip[1] / 30)
            outer = [local(b[0]), local(b[1]), local(t)]
            d.polygon(outer, fill=(255, 140, 40, 235))
            mid = ((b[0][0] + b[1][0]) / 2, (b[0][1] + b[1][1]) / 2)
            inner_t = (mid[0] + (t[0] - mid[0]) * 0.6, mid[1] + (t[1] - mid[1]) * 0.6)
            inner_b = [(mid[0] + (v[0] - mid[0]) * 0.55, mid[1] + (v[1] - mid[1]) * 0.55) for v in b]
            d.polygon([local(inner_b[0]), local(inner_b[1]), local(inner_t)],
                      fill=(255, 236, 170, 255))
        for f in body.fixtures:
            pts = [local(body.transform * v) for v in f.shape.vertices]
            d.polygon(pts, fill=(226, 230, 240, 255), outline=(70, 74, 96, 255), width=3 * SS)
            # gold foil band and window, placed in body coordinates
            band = [local(body.transform * v) for v in [(-10 / 30, -2 / 30), (10 / 30, -2 / 30),
                                                         (10 / 30, -7 / 30), (-10 / 30, -7 / 30)]]
            d.polygon(band, fill=(214, 168, 60, 255))
            wc = local(body.transform * (0, 6 / 30))
            wr = 5.5 * SS * (S / 30)
            d.ellipse([wc[0] - wr, wc[1] - wr, wc[0] + wr, wc[1] + wr],
                      fill=(70, 170, 255, 255), outline=(40, 50, 80, 255), width=2 * SS)
        crop = crop.resize((2 * half, 2 * half), Image.LANCZOS)
        img.paste(crop, (x0, y0), crop)
        return np.asarray(img)
