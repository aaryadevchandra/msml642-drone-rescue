"""
Turn a recorded GIF into a filmstrip PNG for the report.

A PDF cannot animate, so a row of evenly spaced frames with elapsed-time labels
is the usual way to show a trajectory on paper.

    python filmstrip.py                      # all GIFs in videos/
    python filmstrip.py --frames 6 --cols 6
"""
import argparse
import glob
import os

from PIL import Image, ImageDraw, ImageFont

CTRL_HZ = 48.0


def _font(size=15):
    for name in ("arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    return ImageFont.load_default()


def filmstrip(path, out, n_frames=5, cols=5, every=3, gutter=6, label_h=26,
              scale=0.75):
    im = Image.open(path)
    total = im.n_frames
    picks = [round(i * (total - 11) / (n_frames - 1)) for i in range(n_frames)]

    frames = []
    for i in picks:
        im.seek(i)
        f = im.convert("RGB")
        if scale != 1.0:
            f = f.resize((int(f.width * scale), int(f.height * scale)), Image.LANCZOS)
        frames.append(f.copy())

    w, h = frames[0].size
    rows = (n_frames + cols - 1) // cols
    W = cols * w + (cols + 1) * gutter
    H = rows * (h + label_h) + (rows + 1) * gutter
    sheet = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(sheet)
    font = _font()

    for k, (f, idx) in enumerate(zip(frames, picks)):
        r, c = divmod(k, cols)
        x = gutter + c * (w + gutter)
        y = gutter + r * (h + label_h + gutter)
        sheet.paste(f, (x, y))
        draw.rectangle([x - 1, y - 1, x + w, y + h], outline=(190, 186, 180))
        t = idx * every / CTRL_HZ
        draw.text((x + 3, y + h + 5), f"t = {t:4.1f} s", fill=(60, 56, 52), font=font)

    sheet.save(out)
    return sheet.size, total


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--indir", default="videos")
    ap.add_argument("--frames", type=int, default=5)
    ap.add_argument("--cols", type=int, default=5)
    ap.add_argument("--every", type=int, default=3,
                    help="must match the --every used when recording")
    ap.add_argument("--scale", type=float, default=0.75)
    a = ap.parse_args()

    for g in sorted(glob.glob(os.path.join(a.indir, "*.gif"))):
        out = g.replace(".gif", "_strip.png")
        size, total = filmstrip(g, out, a.frames, a.cols, a.every, scale=a.scale)
        print(f"{os.path.basename(g):34s} {total:3d} frames -> "
              f"{os.path.basename(out)}  {size[0]}x{size[1]}")
