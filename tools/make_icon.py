"""Draw the ALBart app icon: a gold record with a garnet label.

Same three colours as WatchBeat, ShotBox and the Reliance Steam app.  Each
variant is described once as a list of shapes and written both as an SVG
(the source of truth) and as PNGs drawn with Pillow.

Usage:
    python3 tools/make_icon.py                 # mock-ups: all variants + contact sheet
    python3 tools/make_icon.py --variant arm   # mock-up of one variant
    python3 tools/make_icon.py --final         # the icon files the app uses

The chosen design is "arm" (Tim, 2026-12-07).  --final writes:
    icon/albart-icon.svg          source artwork, square, full bleed
    icon/albart-icon-1024.png     the same as a PNG (what an iOS app would use)
    icon/ALBart.icns              macOS app icon (rounded square with margin)
    ui/public/favicon.svg, apple-touch-icon.png, icon-512.png   for the web UI
"""

from __future__ import annotations

import argparse
import math
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

NAVY = "#0A0E1A"
GOLD = "#D4A84A"
GOLD_LIGHT = "#E7C777"
GARNET = "#A01830"

SIZE = 1024
SS = 4                      # supersampling for the PNGs
ROOT = Path(__file__).parent.parent
OUT = ROOT / "icon"
CHOSEN = "arm"

# A shape is ("circle", cx, cy, r, fill), ("ring", cx, cy, r, width, colour),
# ("wedge", cx, cy, r_in, r_out, start_deg, end_deg, fill) with angles
# clockwise from 3 o'clock, or ("line", x1, y1, x2, y2, width, colour) with
# round ends.


def record(cx: float, cy: float, r: float, grooves: bool = True,
           sheen: bool = False) -> list[tuple]:
    k = r / 400.0
    shapes: list[tuple] = [("circle", cx, cy, r, GOLD)]
    if sheen:
        for mid in (-45, 135):
            shapes.append(("wedge", cx, cy, 150 * k, r, mid - 11, mid + 11, GOLD_LIGHT))
    if grooves:
        # Bands of music separated by the gaps between tracks.
        for groove_r in (196, 236, 268, 312, 344, 372):
            shapes.append(("ring", cx, cy, groove_r * k, 7 * k, NAVY))
    shapes.append(("circle", cx, cy, 132 * k, GARNET))
    shapes.append(("circle", cx, cy, 20 * k, NAVY))       # spindle hole
    return shapes


def tonearm(pivot: tuple[float, float], tip: tuple[float, float]) -> list[tuple]:
    px, py = pivot
    tx, ty = tip
    # Elbow: the arm runs straight, then the headshell angles in.
    ex, ey = px + (tx - px) * 0.72 + 34, py + (ty - py) * 0.72 - 10
    shapes: list[tuple] = []
    for width, colour in ((58, NAVY), (30, GOLD)):         # navy outline, gold arm
        shapes.append(("line", px, py, ex, ey, width, colour))
        shapes.append(("line", ex, ey, tx, ty, width + 22, colour))
    shapes += [("circle", px, py, 66, NAVY), ("circle", px, py, 52, GOLD),
               ("circle", px, py, 18, NAVY)]
    return shapes


VARIANTS = {
    # Plain record, centred: closest to the Steam disc, told apart by the
    # grooves, the smaller label and the spindle hole.
    "grooves": lambda: record(512, 512, 400),
    # The same with the two highlights a spinning record shows.
    "sheen": lambda: record(512, 512, 400, sheen=True),
    # Record with a tonearm coming in from the top right.
    "arm": lambda: record(478, 546, 372) + tonearm((838, 186), (640, 566)),
}


def to_svg(shapes: list[tuple], title: str) -> str:
    out = [f'<svg width="{SIZE}" height="{SIZE}" viewBox="0 0 {SIZE} {SIZE}" '
           f'xmlns="http://www.w3.org/2000/svg">',
           f"  <title>{title}</title>",
           f'  <rect width="{SIZE}" height="{SIZE}" fill="{NAVY}"/>']
    for s in shapes:
        kind = s[0]
        if kind == "circle":
            _, cx, cy, r, fill = s
            out.append(f'  <circle cx="{cx:g}" cy="{cy:g}" r="{r:g}" fill="{fill}"/>')
        elif kind == "ring":
            _, cx, cy, r, width, colour = s
            out.append(f'  <circle cx="{cx:g}" cy="{cy:g}" r="{r:g}" fill="none" '
                       f'stroke="{colour}" stroke-width="{width:g}"/>')
        elif kind == "wedge":
            _, cx, cy, r_in, r_out, a0, a1, fill = s
            pts = []
            for r, a in ((r_out, a0), (r_out, a1), (r_in, a1), (r_in, a0)):
                pts.append((cx + r * math.cos(math.radians(a)),
                            cy + r * math.sin(math.radians(a))))
            (x0, y0), (x1, y1), (x2, y2), (x3, y3) = pts
            out.append(f'  <path d="M {x0:.1f} {y0:.1f} A {r_out:g} {r_out:g} 0 0 1 {x1:.1f} {y1:.1f} '
                       f'L {x2:.1f} {y2:.1f} A {r_in:g} {r_in:g} 0 0 0 {x3:.1f} {y3:.1f} Z" '
                       f'fill="{fill}"/>')
        elif kind == "line":
            _, x1, y1, x2, y2, width, colour = s
            out.append(f'  <line x1="{x1:g}" y1="{y1:g}" x2="{x2:g}" y2="{y2:g}" '
                       f'stroke="{colour}" stroke-width="{width:g}" stroke-linecap="round"/>')
    out.append("</svg>\n")
    return "\n".join(out)


def to_png(shapes: list[tuple], size: int = SIZE) -> Image.Image:
    n = SIZE * SS
    img = Image.new("RGB", (n, n), NAVY)
    d = ImageDraw.Draw(img)

    def box(cx, cy, r):
        return [(cx - r) * SS, (cy - r) * SS, (cx + r) * SS, (cy + r) * SS]

    for s in shapes:
        kind = s[0]
        if kind == "circle":
            _, cx, cy, r, fill = s
            d.ellipse(box(cx, cy, r), fill=fill)
        elif kind == "ring":
            _, cx, cy, r, width, colour = s
            d.ellipse(box(cx, cy, r + width / 2), outline=colour, width=round(width * SS))
        elif kind == "wedge":
            _, cx, cy, r_in, r_out, a0, a1, fill = s
            pts = [(cx + r_out * math.cos(math.radians(a)), cy + r_out * math.sin(math.radians(a)))
                   for a in frange(a0, a1)]
            pts += [(cx + r_in * math.cos(math.radians(a)), cy + r_in * math.sin(math.radians(a)))
                    for a in reversed(frange(a0, a1))]
            d.polygon([(x * SS, y * SS) for x, y in pts], fill=fill)
        elif kind == "line":
            _, x1, y1, x2, y2, width, colour = s
            d.line([(x1 * SS, y1 * SS), (x2 * SS, y2 * SS)], fill=colour, width=round(width * SS))
            for x, y in ((x1, y1), (x2, y2)):
                d.ellipse(box(x, y, width / 2), fill=colour)
    return img.resize((size, size), Image.LANCZOS)


def frange(a0: float, a1: float, step: float = 0.5) -> list[float]:
    count = max(2, int(abs(a1 - a0) / step) + 1)
    return [a0 + (a1 - a0) * i / (count - 1) for i in range(count)]


def rounded(img: Image.Image, size: int) -> Image.Image:
    """The icon as the macOS Dock shows it: a rounded square with a margin."""
    inner = round(size * 824 / 1024)
    tile = img.resize((inner, inner), Image.LANCZOS).convert("RGBA")
    mask = Image.new("L", (inner * 4, inner * 4), 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        [0, 0, inner * 4 - 1, inner * 4 - 1], radius=round(inner * 4 * 0.2237), fill=255)
    tile.putalpha(mask.resize((inner, inner), Image.LANCZOS))
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    canvas.paste(tile, ((size - inner) // 2,) * 2, tile)
    return canvas


def contact_sheet(images: dict[str, Image.Image], reference: Image.Image | None) -> Image.Image:
    """Every variant at full size and at Dock sizes, on a mid-grey desk."""
    cols = dict(images)
    if reference is not None:
        cols["(Steam, for comparison)"] = reference
    big, pad = 360, 40
    sheet = Image.new("RGB", (pad + len(cols) * (big + pad), 660), "#5A6068")
    d = ImageDraw.Draw(sheet)
    for i, (name, img) in enumerate(cols.items()):
        x = pad + i * (big + pad)
        d.text((x, 14), name, fill="white")
        sheet.paste(rounded(img, big), (x, 40), rounded(img, big))
        cx = x
        for small in (128, 64, 32, 16):
            tile = rounded(img, small)
            sheet.paste(tile, (cx, 430 + (128 - small)), tile)
            cx += small + 18
        d.text((x, 580), "128 / 64 / 32 / 16 px", fill="white")
    return sheet


def write_final() -> None:
    shapes = VARIANTS[CHOSEN]()
    svg = to_svg(shapes, "ALBart")
    full = to_png(shapes)
    public = ROOT / "ui" / "public"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "albart-icon.svg").write_text(svg)
    full.save(OUT / "albart-icon-1024.png")
    (public / "favicon.svg").write_text(svg)
    full.resize((180, 180), Image.LANCZOS).save(public / "apple-touch-icon.png")
    full.resize((512, 512), Image.LANCZOS).save(public / "icon-512.png")

    # macOS: an .iconset folder of fixed sizes, packed by iconutil.
    with tempfile.TemporaryDirectory() as tmp:
        iconset = Path(tmp) / "ALBart.iconset"
        iconset.mkdir()
        for points in (16, 32, 128, 256, 512):
            rounded(full, points).save(iconset / f"icon_{points}x{points}.png")
            rounded(full, points * 2).save(iconset / f"icon_{points}x{points}@2x.png")
        subprocess.run(["iconutil", "-c", "icns", str(iconset), "-o", str(OUT / "ALBart.icns")],
                       check=True)
    print(f"Wrote the icon to {OUT} and {public}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw the ALBart app icon")
    parser.add_argument("--variant", choices=sorted(VARIANTS), help="only this variant")
    parser.add_argument("--reference", type=Path,
                        help="another app's icon to put on the contact sheet")
    parser.add_argument("--final", action="store_true",
                        help="write the icon files the app uses")
    args = parser.parse_args()
    if args.final:
        write_final()
        return

    mockups = OUT / "mockups"
    mockups.mkdir(parents=True, exist_ok=True)
    images = {}
    for name in [args.variant] if args.variant else list(VARIANTS):
        shapes = VARIANTS[name]()
        (mockups / f"albart-{name}.svg").write_text(to_svg(shapes, f"ALBart ({name})"))
        images[name] = to_png(shapes)
        images[name].save(mockups / f"albart-{name}.png")
    reference = Image.open(args.reference).convert("RGB") if args.reference else None
    contact_sheet(images, reference).save(mockups / "contact-sheet.png")
    print(f"Wrote {len(images)} variant(s) and contact-sheet.png to {mockups}")


if __name__ == "__main__":
    main()
