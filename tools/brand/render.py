"""Render the raster files in docs/_static/brand from the SVG sources that build.py wrote.

    uv run --no-project --with resvg-py==0.5.0 --with pillow==13.0.0 python -I tools/brand/render.py

System fonts are disabled, so any text left as <text> would vanish instead of falling back.
"""

import io
import struct
from pathlib import Path

import resvg_py
from PIL import Image

ROOT = Path(__file__).resolve().parents[2] / 'docs' / '_static' / 'brand'


def render(svg: Path, width: int) -> Image.Image:
    png = resvg_py.svg_to_bytes(svg_path=str(svg), width=width, skip_system_fonts=True)
    return Image.open(io.BytesIO(bytes(png))).convert('RGBA')


def png_bytes(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format='PNG', optimize=True)
    return buf.getvalue()


def write_ico(pngs: dict[int, bytes], path: Path) -> None:
    """ICO with PNG-compressed entries, one per size, so each size keeps its own pixel-fitted drawing."""
    head = struct.pack('<HHH', 0, 1, len(pngs))
    offset = 6 + 16 * len(pngs)
    entries, blobs = b'', b''
    for n, data in pngs.items():
        entries += struct.pack('<BBBBHHII', n % 256, n % 256, 0, 0, 1, 32, len(data), offset)
        offset += len(data)
        blobs += data
    path.write_bytes(head + entries + blobs)


def main() -> None:
    write_ico(
        {n: png_bytes(render(ROOT / f'favicon/src/ico-{n}.svg', n)) for n in (16, 32, 48)},
        ROOT / 'favicon/favicon.ico',
    )
    render(ROOT / 'favicon/src/tile-180.svg', 180).convert('RGB').save(
        ROOT / 'favicon/apple-touch-icon.png', optimize=True
    )
    render(ROOT / 'readme/src/pypi-card.svg', 1440).save(ROOT / 'readme/pypi-logo.png', optimize=True)
    render(ROOT / 'social/src/social-preview.svg', 1280).convert('RGB').save(
        ROOT / 'social/social-preview.png', optimize=True
    )
    print('rendered')


if __name__ == '__main__':
    main()
