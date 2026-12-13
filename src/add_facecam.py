"""Composite the narrator's camera recording onto the finished showreel.

The camera is cropped to a circle in the top-right corner (the FACECAM zone that
make_showreel.py keeps free) with a thin ring, and its audio becomes the video's
soundtrack, loudness-normalised for YouTube (-16 LUFS). No re-rendering of the
showreel: this is a single ffmpeg overlay pass.

Usage:
  .venv/bin/python src/add_facecam.py --camera ~/Desktop/narration.mov
  .venv/bin/python src/add_facecam.py --camera cam.mov --offset 3.2      # cam starts 3.2 s early
  .venv/bin/python src/add_facecam.py --camera cam.mov --audio mic.wav  # separate mic track
  .venv/bin/python src/add_facecam.py --camera cam.mov --mirror

--offset: seconds into the camera file at which showreel 0:00 happens (e.g. if you
clap or say "start" when you press play, put that moment here).
"""
import argparse
import os
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

W = 1920
X0, Y0, X1, Y1 = W - 350, 30, W - 30, 350   # must match FACECAM in make_showreel.py
D = X1 - X0


def ring_png(path):
    pad = 24
    size = D + 2 * pad
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    shadow = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    ImageDraw.Draw(shadow).ellipse([pad - 4, pad + 2, pad + D + 4, pad + D + 10], fill=(0, 0, 0, 120))
    img = Image.alpha_composite(img, shadow.filter(ImageFilter.GaussianBlur(8)))
    hole = Image.new("L", (size, size), 255)
    ImageDraw.Draw(hole).ellipse([pad + 3, pad + 3, pad + D - 3, pad + D - 3], fill=0)
    a = img.split()[3]
    img.putalpha(Image.fromarray(np.minimum(np.asarray(a), np.asarray(hole))))
    d = ImageDraw.Draw(img)
    d.ellipse([pad, pad, pad + D, pad + D], outline=(245, 247, 252, 255), width=5)
    img.save(path)
    return pad


def duration(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "csv=p=0", path], capture_output=True, text=True, check=True)
    return float(out.stdout.strip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", required=True)
    ap.add_argument("--reel", default="videos/showreel/showreel_full.mp4")
    ap.add_argument("--audio", default=None, help="separate audio file (default: camera audio)")
    ap.add_argument("--offset", type=float, default=0.0)
    ap.add_argument("--audio-offset", type=float, default=None,
                    help="offset for --audio (default: same as --offset)")
    ap.add_argument("--mirror", action="store_true")
    ap.add_argument("--out", default="videos/showreel/showreel_narrated.mp4")
    a = ap.parse_args()

    tmp = tempfile.mkdtemp()
    ring = os.path.join(tmp, "ring.png")
    pad = ring_png(ring)
    r = D // 2
    mirror = ",hflip" if a.mirror else ""
    cam = (f"[1:v]crop='min(iw,ih)':'min(iw,ih)',scale={D}:{D}{mirror},format=rgba,"
           f"geq=r='r(X,Y)':g='g(X,Y)':b='b(X,Y)':"
           f"a='if(lte(hypot(X-{r},Y-{r}),{r - 2}),255,0)'[cam]")
    vf = (f"{cam};[0:v][cam]overlay={X0}:{Y0}:eof_action=pass[v1];"
          f"[v1][2:v]overlay={X0 - pad}:{Y0 - pad}[v]")

    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-stats", "-i", a.reel,
           "-ss", str(a.offset), "-i", a.camera, "-i", ring]
    amap = "1:a"
    if a.audio:
        ao = a.offset if a.audio_offset is None else a.audio_offset
        cmd += ["-ss", str(ao), "-i", a.audio]
        amap = "3:a"
    cmd += ["-filter_complex", vf, "-map", "[v]", "-map", amap,
            "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
            "-t", f"{duration(a.reel):.2f}",
            "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", a.out]
    subprocess.run(cmd, check=True)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
