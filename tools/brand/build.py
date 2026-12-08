"""Generate the StaticLMs identity into docs/_static/brand: logos, favicon and social sources, diagrams and tokens.

    uv run --no-project --with uharfbuzz==0.57.0 --with fonttools==4.69.1 python -I tools/brand/build.py

Every colour comes from PALETTE below; tokens/tokens.css and tokens/tokens.json are written from it too.
All text is converted to outlines (glyph paths in <defs>, placed with <use>), so no SVG needs a font.
The fonts are not in the repository: they are downloaded once from a pinned google/fonts commit into
tools/brand/fonts/ (gitignored) and checked against their SHA-256.
"""

import hashlib
import itertools
import json
import math
import urllib.request
from pathlib import Path

import uharfbuzz as hb
from fontTools.pens.svgPathPen import SVGPathPen

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / 'docs' / '_static' / 'brand'
FONTS = HERE / 'fonts'
FONT_SOURCES = {  # both SIL OFL 1.1
    'Outfit[wght].ttf': (
        (
            'https://raw.githubusercontent.com/google/fonts/5f246070882b903ed95a911dba83d9d4a6836152/ofl/outfit/'
            'Outfit%5Bwght%5D.ttf'
        ),
        'fc7287273e66929776e2ba54f144fe699080bec29f61bf649d70d871468aeade',
    ),
    'JetBrainsMono[wght].ttf': (
        (
            'https://raw.githubusercontent.com/google/fonts/2e05c1cf00a6e4f40a4b931600a90881c26e15cd/ofl/jetbrainsmono/'
            'JetBrainsMono%5Bwght%5D.ttf'
        ),
        '48715a42ec242c21e9f02692891e147d022299a52e48d5e413e1a942193ffeda',
    ),
}
WORD = 'StaticLMs'
TAGLINE = 'Lightweight language models built on static embeddings.'

PALETTE = {
    'light': {
        'page': '#ffffff',
        'surface': '#f6f4f0',
        'code_bg': '#f3f1ec',
        'fg': '#1b2333',
        'muted': '#5b6576',
        'line': '#d5dbe3',
        'ink': '#26344d',
        'accent': '#e8622c',
        'link': '#b9481a',
        'mid': '#7d8ca2',
        'tint': '#c9d1dc',
        'note': '#2f63a8',
        'tip': '#23794f',
        'warning': '#b9481a',
        'danger': '#c0352b',
    },
    'dark': {
        'page': '#0d1117',
        'surface': '#151b24',
        'code_bg': '#161c25',
        'fg': '#e6edf3',
        'muted': '#9aa6b5',
        'line': '#2f3947',
        'ink': '#d9e2ee',
        'accent': '#ff8450',
        'link': '#ff9466',
        'mid': '#64738a',
        'tint': '#3a4658',
        'note': '#7fb0f0',
        'tip': '#5fc794',
        'warning': '#ff9466',
        'danger': '#ff7b72',
    },
}
BOTH = {
    'neutral': '#6b7a90',
    'mono_dark': '#1b2333',
    'mono_white': '#ffffff',
    'tile': '#26344d',
    'tile_cells': '#e9edf3',
    'tile_accent': '#ff8450',
}


def num(v: float) -> str:
    s = f'{v:.2f}'.rstrip('0').rstrip('.')
    return '0' if s == '-0' else s


def fine(v: float) -> str:
    return f'{v:.5g}'


# ---------------------------------------------------------------- text


def font_path(file: str) -> Path:
    """The font file, downloaded on first use and kept only when its SHA-256 matches the pin."""
    url, sha256 = FONT_SOURCES[file]
    path = FONTS / file
    data = path.read_bytes() if path.exists() else None
    if data is None:
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != sha256:
        raise SystemExit(f'{file}: SHA-256 {digest}, expected {sha256}; delete {path} to download it again')
    if not path.exists():
        FONTS.mkdir(exist_ok=True)
        path.write_bytes(data)
    return path


class Face:
    def __init__(self, key: str, file: str, wght: int) -> None:
        self.key = key
        face = hb.Face(hb.Blob.from_file_path(str(font_path(file))))
        self.upem = face.upem
        self.font = hb.Font(face)
        self.font.set_variations({'wght': wght})

    def shape(self, text: str) -> list[tuple[int, int]]:
        buf = hb.Buffer()
        buf.add_str(text)
        buf.guess_segment_properties()
        hb.shape(self.font, buf, {'kern': True})
        return [(i.codepoint, p.x_advance) for i, p in zip(buf.glyph_infos, buf.glyph_positions)]

    def outline(self, gid: int) -> str:
        pen = SVGPathPen(None, ntos=lambda v: str(round(v)))
        self.font.draw_glyph_with_pen(gid, pen)
        return pen.getCommands()

    def top(self, s: str, size: float) -> float:
        """Height of the ink above the baseline, in px."""
        return max(self.font.get_glyph_extents(g).y_bearing for g, _ in self.shape(s)) * size / self.upem

    def width(self, s: str, size: float) -> float:
        return sum(a for _, a in self.shape(s)) * size / self.upem


WORDMARK = Face('w', 'Outfit[wght].ttf', 700)
LABEL = Face('l', 'Outfit[wght].ttf', 600)
BODY = Face('b', 'Outfit[wght].ttf', 400)
MONO = Face('m', 'JetBrainsMono[wght].ttf', 500)


class Doc:
    def __init__(self, w: float, h: float, title: str, x0: float = 0, y0: float = 0) -> None:
        self.w, self.h, self.x0, self.y0, self.title = w, h, x0, y0, title
        self.defs: dict[str, str] = {}
        self.parts: list[str] = []
        self.style = ''

    def add(self, s: str) -> None:
        self.parts.append(s)

    def text(self, face: Face, s: str, size: float, x: float, y: float, fill: str, anchor: str = 'start') -> float:
        sc = size / face.upem
        glyphs = face.shape(s)
        width = sum(a for _, a in glyphs) * sc
        x0 = x - {'start': 0, 'middle': width / 2, 'end': width}[anchor]
        uses, pen = [], 0
        for gid, adv in glyphs:
            d = face.outline(gid)
            if d:
                key = f'{face.key}{gid}'
                self.defs.setdefault(key, f'<path id="{key}" d="{d}"/>')
                uses.append(f'<use href="#{key}" x="{pen}"/>')
            pen += adv
        self.add(
            f'<g fill="{fill}" transform="translate({num(x0)} {num(y)}) scale({fine(sc)} {fine(-sc)})">'
            + ''.join(uses)
            + '</g>'
        )
        return width

    def svg(self) -> str:
        defs = '<defs>' + ''.join(self.defs.values()) + '</defs>' if self.defs else ''
        style = f'<style>{self.style}</style>' if self.style else ''
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{num(self.x0)} {num(self.y0)} {num(self.w)} '
            f'{num(self.h)}" width="{num(self.w)}" height="{num(self.h)}" role="img"><title>{self.title}</title>'
            f'{style}{defs}' + ''.join(self.parts) + '</svg>\n'
        )


def rect(x: float, y: float, w: float, h: float, r: float, fill: str, extra: str = '') -> str:
    return f'<rect x="{num(x)}" y="{num(y)}" width="{num(w)}" height="{num(h)}" rx="{num(r)}" fill="{fill}"{extra}/>'


def write(rel: str, text: str) -> None:
    path = ROOT / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


# ---------------------------------------------------------------- the mark

# 64-unit master: 3x3 cells of 12 on a pitch of 16, the middle row pulled one pitch to the right.
# x starts at 4 so the mass of the cells (not their bounding box) sits on the centre line.
PITCH, CELL, RADIUS, MX, MY = 16, 12, 4, 4, 10
MARK_BOX = (MX, MY, MX + 4 * PITCH - (PITCH - CELL), MY + 3 * PITCH - (PITCH - CELL))  # ink bounds


def mark_cells(ink: str, accent: str, x: float = 0, y: float = 0, s: float = 64) -> str:
    k = s / 64
    out = []
    for row in range(3):
        dx = PITCH if row == 1 else 0
        for c in range(3):
            out.append(
                rect(
                    x + (MX + dx + c * PITCH) * k,
                    y + (MY + row * PITCH) * k,
                    CELL * k,
                    CELL * k,
                    RADIUS * k,
                    accent if row == 1 else ink,
                )
            )
    return ''.join(out)


def hinted_cells(n: int, ink: str, accent: str) -> str:
    """The mark drawn on whole pixels for an n x n raster (16 and 48, where the master falls between pixels)."""
    p = n // 4
    c = round(p * 0.75)
    w, h = 4 * p - (p - c), 3 * p - (p - c)
    x0, y0 = -(-(n - w) // 2), (n - h) // 2
    r = c / 3 if c >= 6 else c * 0.2  # at 16 px a rounder corner turns each cell into a plus sign
    out = []
    for row in range(3):
        dx = p if row == 1 else 0
        for k in range(3):
            out.append(rect(x0 + dx + k * p, y0 + row * p, c, c, r, accent if row == 1 else ink))
    return ''.join(out)


def lockup_parts(
    d: Doc, ink: str, accent: str, word: str, x: float, y: float, mark_h: float
) -> tuple[float, float, float]:
    """Mark box at (x, y) of height mark_h, wordmark to its right. Returns (ink left, ink right, baseline)."""
    k = mark_h / 64
    d.add(mark_cells(ink, accent, x, y, mark_h))
    size = 60 * k
    top = WORDMARK.top(WORD, size)
    cy = y + (MARK_BOX[1] + MARK_BOX[3]) / 2 * k
    base = cy + top / 2
    wx = x + MARK_BOX[2] * k + 20 * k
    w = d.text(WORDMARK, WORD, size, wx, base, word)
    return x + MARK_BOX[0] * k, wx + w, base


SCHEMES = {
    'light': lambda: (PALETTE['light']['ink'], PALETTE['light']['accent'], PALETTE['light']['fg']),
    'dark': lambda: (PALETTE['dark']['ink'], PALETTE['dark']['accent'], PALETTE['dark']['fg']),
    'mono-dark': lambda: (BOTH['mono_dark'],) * 3,
    'mono-white': lambda: (BOTH['mono_white'],) * 3,
}


def logo_mark(scheme: str) -> str:
    ink, accent, _ = SCHEMES[scheme]()
    d = Doc(64, 64, 'StaticLMs')
    d.add(mark_cells(ink, accent))
    return d.svg()


def logo_lockup(scheme: str) -> str:
    ink, accent, word = SCHEMES[scheme]()
    probe = Doc(0, 0, '')
    left, right, _ = lockup_parts(probe, ink, accent, word, 0, 0, 64)
    d = Doc(right - left + 4, MARK_BOX[3] - MARK_BOX[1] + 4, 'StaticLMs', left - 2, MARK_BOX[1] - 2)
    lockup_parts(d, ink, accent, word, 0, 0, 64)
    return d.svg()


def logo_stacked(scheme: str) -> str:
    ink, accent, word = SCHEMES[scheme]()
    size = 44
    ww = WORDMARK.width(WORD, size)
    top = WORDMARK.top(WORD, size)
    w = max(ww, 60) + 4
    mark_h = 96
    k = mark_h / 64
    gap = 18
    ink_top = MARK_BOX[1] * k
    ink_bottom = MARK_BOX[3] * k
    h = ink_bottom - ink_top + gap + top + 4
    d = Doc(w, h, 'StaticLMs', 0, ink_top - 2)
    d.add(mark_cells(ink, accent, w / 2 - 32 * k, 0, mark_h))
    d.text(WORDMARK, WORD, size, w / 2, ink_bottom + gap + top, word, 'middle')
    return d.svg()


# ---------------------------------------------------------------- favicon, README, PyPI, social


def favicon_svg() -> str:
    lt, dk = PALETTE['light'], PALETTE['dark']
    d = Doc(16, 16, 'StaticLMs')
    d.style = (
        f'.i{{fill:{lt["ink"]}}}.a{{fill:{lt["accent"]}}}'
        f'@media (prefers-color-scheme:dark){{.i{{fill:{dk["ink"]}}}.a{{fill:{dk["accent"]}}}}}'
    )
    d.add(hinted_cells(16, 'I', 'A').replace('fill="I"', 'class="i"').replace('fill="A"', 'class="a"'))
    return d.svg()


def raster_mark(n: int, ink: str, accent: str, tile: str | None = None) -> str:
    """Square icon source for an n-px raster. With tile, a full-bleed background and the mark in the middle 62%."""
    d = Doc(n, n, 'StaticLMs')
    if tile:
        d.add(rect(0, 0, n, n, 0, tile))
        s = n * 0.62 * 64 / 60
        d.add(mark_cells(ink, accent, (n - s) / 2, (n - s) / 2, s))
    elif n in (16, 48):
        d.add(hinted_cells(n, ink, accent))
    else:
        d.add(mark_cells(ink, accent, 0, 0, n))
    return d.svg()


def grid_motif(d: Doc, p: dict, x0: float, y0: float, c: float, g: float, rows: int, cols: int, pulled: int) -> None:
    for r in range(rows):
        hi = r == pulled
        for k in range(cols):
            d.add(
                rect(
                    x0 + k * (c + g) + (c + g if hi else 0),
                    y0 + r * (c + g),
                    c,
                    c,
                    c / 3,
                    p['accent'] if hi else p['tint'],
                )
            )


def pypi_card() -> str:
    lt = PALETTE['light']
    d = Doc(720, 180, 'StaticLMs')
    d.add(
        rect(1, 1, 718, 178, 20, lt['surface'], f' stroke="{BOTH["neutral"]}" stroke-opacity="0.45" stroke-width="2"')
    )
    probe = Doc(0, 0, '')
    left, right, _ = lockup_parts(probe, '', '', '', 0, 0, 104)
    x = (720 - (right - left)) / 2 - left
    lockup_parts(d, lt['ink'], lt['accent'], lt['fg'], x, 90 - 104 * (MARK_BOX[1] + MARK_BOX[3]) / 128, 104)
    return d.svg()


def social() -> str:
    lt = PALETTE['light']
    d = Doc(1280, 640, f'StaticLMs: {TAGLINE}')
    d.add(rect(0, 0, 1280, 640, 0, lt['surface']))
    grid_motif(d, lt, 812, 150, 44, 12, 6, 6, 3)
    # Mark 112 tall, centred where a 122-tall one at y 219 was: the wordmark ends about 64 px before the motif.
    lockup_parts(d, lt['ink'], lt['accent'], lt['fg'], 118, 224, 112)
    d.text(BODY, 'Lightweight language models', 38, 136, 430, lt['muted'])
    d.text(BODY, 'built on static embeddings.', 38, 136, 480, lt['muted'])
    return d.svg()


# ---------------------------------------------------------------- diagrams


def dpal(theme: str) -> dict:
    p = dict(PALETTE[theme])
    p['chip'] = '#ffffff' if theme == 'light' else '#161c25'
    p['on_ink'] = PALETTE[theme]['page']
    return p


def arrow(d: Doc, x1: float, y1: float, x2: float, y2: float, col: str, dash: bool = False) -> None:
    a = math.atan2(y2 - y1, x2 - x1)
    hx, hy = x2 - 4 * math.cos(a), y2 - 4 * math.sin(a)
    l, s = 10, 0.55
    p1 = (x2 - l * math.cos(a - s), y2 - l * math.sin(a - s))
    p2 = (x2 - l * math.cos(a + s), y2 - l * math.sin(a + s))
    dsh = ' stroke-dasharray="6 6"' if dash else ''
    d.add(
        f'<path d="M{num(x1)} {num(y1)}L{num(hx)} {num(hy)}" fill="none" stroke="{col}" stroke-width="2.5" '
        f'stroke-linecap="round"{dsh}/>'
    )
    d.add(
        f'<path d="M{num(p1[0])} {num(p1[1])}L{num(x2)} {num(y2)}L{num(p2[0])} {num(p2[1])}" fill="none" '
        f'stroke="{col}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>'
    )


def grid(
    d: Doc, x: float, y: float, rows: int, cols: int, c: float, g: float, fill: str, hi_row: int = -1, hi: str = ''
) -> tuple[float, float]:
    for r in range(rows):
        for k in range(cols):
            d.add(rect(x + k * (c + g), y + r * (c + g), c, c, c * 0.28, hi if r == hi_row else fill))
    return cols * (c + g) - g, rows * (c + g) - g


def chip(
    d: Doc,
    p: dict,
    cx: float,
    cy: float,
    s: str,
    hi: bool = False,
    face: Face = LABEL,
    size: float = 21,
    dim: bool = False,
) -> float:
    w = face.width(s, size) + 30
    stroke = p['accent'] if hi else p['line']
    d.add(rect(cx - w / 2, cy - 21, w, 42, 21, p['chip'], f' stroke="{stroke}" stroke-width="2.5"'))
    d.text(face, s, size, cx, cy + size * 0.36, p['muted'] if dim else p['fg'], 'middle')
    return w / 2


def legend(d: Doc, p: dict, x: float, y: float, items: list[tuple[str, str]]) -> None:
    for col, text in items:
        d.add(rect(x, y - 15, 18, 18, 5, col))
        x += 28 + d.text(BODY, text, 19, x + 28, y, p['muted']) + 32


def diagram_overview(theme: str) -> str:
    p = dpal(theme)
    d = Doc(1040, 380, 'How a StaticLM language model predicts the next token')
    cy, c, g = 118, 18, 5

    def table(x: float, hi_row: int) -> float:
        w, _ = grid(d, x - 56, cy - 56, 5, 5, c, g, p['mid'], hi_row, p['accent'])
        return w / 2

    def vector(x: float) -> float:
        w, _ = grid(d, x - 56, cy - c / 2, 1, 5, c, g, p['accent'])
        return w / 2

    def body(x: float) -> float:
        for i in range(3):
            d.add(rect(x - 60, cy - 54 + i * 38, 120, 30, 9, p['ink']))
        return 60

    steps = [
        (66, lambda x: chip(d, p, x, cy, 'cat'), 'input token', 'input_ids'),
        (240, lambda x: table(x, 1), 'frozen table', 'static_table'),
        (424, vector, 'input embedding', 'input_embedding'),
        (606, body, 'Transformer', 'text_model'),
        (790, lambda x: table(x, 2), 'output layer', 'lm_head'),
        (966, lambda x: chip(d, p, x, cy, 'sat', hi=True), 'next token', ''),
    ]
    spans = []
    for x, draw, main, code in steps:
        hw = draw(x)
        spans.append((x - hw, x + hw))
        d.text(LABEL, main, 22, x, 228, p['fg'], 'middle')
        if code:
            d.text(MONO, code, 17, x, 256, p['muted'], 'middle')
    for (_, a), (b, _) in itertools.pairwise(spans):
        arrow(d, a + 12, cy, b - 12, cy, p['muted'])
    d.add(f'<path d="M24 296H1016" stroke="{p["line"]}" stroke-width="1.5"/>')
    legend(d, p, 24, 336, [(p['mid'], 'frozen'), (p['ink'], 'trained'), (p['accent'], 'looked-up row / chosen token')])
    d.text(BODY, 'shown with input_embedding and output_embedding: static', 17, 1016, 336, p['muted'], 'end')
    return d.svg()


def diagram_embeddings(theme: str) -> str:
    p = dpal(theme)
    d = Doc(1040, 640, 'Which parts are frozen and which are trained')
    c, g = 13, 3

    def block(x: float, y: float, cols: int, fill: str, letter: str) -> float:
        w, h = grid(d, x, y, 4, cols, c, g, fill)
        d.text(MONO, letter, 17, x + w / 2, y + h + 22, p['muted'], 'middle')
        return w

    def proj(x: float, y: float, letter: str) -> float:
        d.add(f'<path d="M{x} {y + 6}L{x + 30} {y}V{y + 61}L{x} {y + 55}Z" fill="{p["ink"]}"/>')
        d.text(MONO, letter, 17, x + 15, y + 61 + 22, p['muted'], 'middle')
        return 30

    # A part is a projection (its letter alone) or a table: (frozen 'f' or trained 't', columns, letter).
    inputs: list[tuple[str, list[str], list[tuple[str] | tuple[str, int, str]]]] = [
        ('learned', ['a learned row', 'per token'], [('t', 6, 'W_e')]),
        ('static', ['frozen table E,', 'then a learned P'], [('f', 6, 'E'), ('P',)]),
        ('static_small', ['E next to a small', 'learned table S'], [('f', 6, 'E'), ('t', 2, 'S'), ('P',)]),
    ]
    outputs: list[tuple[str, list[str], list[tuple[str] | tuple[str, int, str]]]] = [
        ('learned', ['a learned V x H', 'matrix W'], [('t', 6, 'W')]),
        ('small_only', ['low rank: Q, then a', 'narrow learned S'], [('Q',), ('t', 2, 'S')]),
        ('static', ['Q, then scores against', 'the frozen table E'], [('Q',), ('f', 6, 'E')]),
        ('static_small', ['frozen E plus a small', 'learned correction S'], [('Q',), ('f', 6, 'E'), ('t', 2, 'S')]),
    ]
    for col_x, title, key, rows in (
        (24, 'Input', 'input_embedding', inputs),
        (544, 'Output', 'output_embedding', outputs),
    ):
        d.text(LABEL, title, 24, col_x, 40, p['fg'])
        d.text(MONO, key, 18, col_x + LABEL.width(title, 24) + 14, 40, p['muted'])
        for i, (name, desc, parts) in enumerate(rows):
            y = 76 + i * 128
            d.add(rect(col_x, y, 472, 112, 14, p['surface']))
            d.text(MONO, name, 19, col_x + 20, y + 34, p['fg'])
            for j, line in enumerate(desc):
                d.text(BODY, line, 17, col_x + 20, y + 64 + j * 24, p['muted'])
            x = col_x + 250
            for part in parts:
                if len(part) == 1:
                    x += proj(x, y + 16, part[0]) + 12
                else:
                    kind, cols, letter = part
                    x += block(x, y + 16, cols, p['mid'] if kind == 'f' else p['ink'], letter) + 8
        if key == 'input_embedding':
            d.text(BODY, 'Also: static_unit, small_only, static_init', 17, col_x, 76 + 3 * 128 + 16, p['muted'])
    d.add(f'<path d="M24 584H1016" stroke="{p["line"]}" stroke-width="1.5"/>')
    legend(d, p, 24, 620, [(p['mid'], 'frozen (static_table)'), (p['ink'], 'trained')])
    return d.svg()


def diagram_objectives(theme: str) -> str:
    p = dpal(theme)
    d = Doc(1040, 470, 'Two ways to build a model: causal and masked')
    panels: list[tuple[int, str, str, list[str], list[str | None], bool]] = [
        (
            24,
            'StaticLMForCausalLM',
            'causal: predicts the next token',
            ['the', 'cat', 'sat', 'on'],
            ['cat', 'sat', 'on', 'mat'],
            True,
        ),
        (
            544,
            'StaticLMForMaskedLM',
            'masked: reads both directions',
            ['the', '[MASK]', 'sat', 'on'],
            [None, 'cat', None, None],
            False,
        ),
    ]
    for x0, cls, sub, ins, outs, causal in panels:
        d.add(rect(x0, 14, 472, 442, 16, p['surface']))
        d.text(MONO, cls, 19, x0 + 24, 52, p['fg'])
        d.text(BODY, sub, 18, x0 + 24, 80, p['muted'])
        xs = [x0 + 64 + i * 78 for i in range(4)]
        for x, t in zip(xs, outs):
            if t:
                chip(d, p, x, 128, t, hi=True, size=18)
                arrow(d, x, 196, x, 154, p['muted'])
        d.add(rect(x0 + 24, 200, 312, 54, 12, p['ink']))
        d.text(LABEL, 'Transformer', 20, x0 + 180, 234, p['on_ink'], 'middle')
        for x, t in zip(xs, ins):
            grid(d, x - 20, 272, 1, 3, 11, 3, p['mid'])
            arrow(d, x, 300, x, 258, p['muted'])
            chip(d, p, x, 336, t, face=MONO if t.startswith('[') else LABEL, size=16 if t.startswith('[') else 18)
        d.text(BODY, 'static input embedding', 17, x0 + 180, 296 + 98, p['muted'], 'middle')
        gx, gy, gc, gg = x0 + 360, 200, 22, 4
        for r in range(4):
            for k in range(4):
                on = k <= r or not causal
                d.add(rect(gx + k * (gc + gg), gy + r * (gc + gg), gc, gc, 6, p['ink'] if on else p['line']))
        d.text(BODY, 'attention', 17, gx + 50, gy + 128, p['muted'], 'middle')
        note = 'trained body: a sentence encoder' if not causal else 'GPT-2 by default'
        d.text(BODY, note, 17, x0 + 24, 432, p['muted'])
    return d.svg()


def diagram_ecosystem(theme: str) -> str:
    p = dpal(theme)
    d = Doc(1040, 470, 'Where StaticLMs sits next to model2vec, sentence-transformers and Transformers')

    def box(x: float, y: float, w: float, h: float, name: str, lines: list[str], size: float = 23) -> None:
        d.add(rect(x, y, w, h, 16, p['surface'], f' stroke="{p["line"]}" stroke-width="2.5"'))
        d.text(LABEL, name, size, x + w / 2, y + 42, p['fg'], 'middle')
        for i, line in enumerate(lines):
            d.text(BODY, line, 17, x + w / 2, y + 72 + i * 24, p['muted'], 'middle')

    box(24, 40, 196, 170, 'model2vec', ['static embeddings', '(potion-base-8M, ...)'])
    box(784, 40, 232, 170, 'sentence-transformers', ['loads the masked', 'LM body as a', 'sentence encoder'], size=19)
    # staticlms in the middle, with its own mark
    d.add(rect(404, 40, 232, 170, 16, p['page'], f' stroke="{p["accent"]}" stroke-width="2.5"'))
    probe = Doc(0, 0, '')
    left, right, _ = lockup_parts(probe, '', '', '', 0, 0, 38)
    lockup_parts(d, p['ink'], p['accent'], p['fg'], 520 - (right - left) / 2 - left, 67, 38)
    d.text(BODY, 'language models on a', 17, 520, 158, p['muted'], 'middle')
    d.text(BODY, 'frozen static table', 17, 520, 182, p['muted'], 'middle')
    arrow(d, 232, 104, 392, 104, p['muted'])
    d.text(MONO, 'load_static_table', 16, 312, 90, p['muted'], 'middle')
    arrow(d, 392, 150, 232, 150, p['muted'])
    d.text(MONO, 'to_static_model', 16, 312, 176, p['muted'], 'middle')
    arrow(d, 648, 126, 772, 126, p['muted'])
    d.text(MONO, 'StaticLMModel', 16, 710, 112, p['muted'], 'middle')
    # foundation
    d.add(rect(24, 300, 992, 120, 16, p['surface'], f' stroke="{p["line"]}" stroke-width="2.5"'))
    d.text(LABEL, 'Transformers', 23, 520, 344, p['fg'], 'middle')
    d.text(
        BODY,
        'PreTrainedModel, AutoModel, Trainer, and the GPT-2 / BERT bodies StaticLMs runs on',
        17,
        520,
        376,
        p['muted'],
        'middle',
    )
    for x in (464, 576):
        d.add(
            f'<path d="M{x} 210V300" stroke="{p["line"]}" stroke-width="2.5" stroke-dasharray="2 6" '
            'stroke-linecap="round"/>'
        )
    d.text(BODY, 'builds on', 17, 528, 262, p['muted'], 'middle')
    return d.svg()


def diagram_packing(theme: str) -> str:
    p = dpal(theme)
    d = Doc(1040, 590, 'Packing: several texts in one row, attention stays within each text')
    lengths = [6, 5, 4, 1]
    cols = [p['ink'], p['accent'], p['mid'], None]
    doc_ids, pos_ids, fills = [], [], []
    for i, n in enumerate(lengths):
        did = i if cols[i] else -1
        doc_ids += [did] * n
        pos_ids += list(range(n))
        fills += [cols[i]] * n
    T, c, g = 16, 40, 6
    x0 = 24 + 210
    d.text(LABEL, 'one packed row', 21, 24, 72, p['fg'])
    d.text(MONO, 'block_size = 16', 17, 24, 98, p['muted'])
    for t in range(T):
        x = x0 + t * (c + g)
        if fills[t]:
            d.add(rect(x, 50, c, c, 10, fills[t]))
        else:
            d.add(
                rect(
                    x + 1.25,
                    51.25,
                    c - 2.5,
                    c - 2.5,
                    9,
                    'none',
                    f' stroke="{p["mid"]}" stroke-width="2.5" stroke-dasharray="4 4"',
                )
            )
    for row_y, name, vals in ((130, 'document_ids', doc_ids), (160, 'position_ids', pos_ids)):
        d.text(MONO, name, 17, 24, row_y + 6, p['muted'])
        for t, v in enumerate(vals):
            d.text(MONO, str(v), 17, x0 + t * (c + g) + c / 2, row_y + 6, p['fg'], 'middle')
    mc, mg = 14, 2
    for gx, title, causal in ((150, 'causal (GPT-2)', True), (590, 'both directions (BERT)', False)):
        d.text(LABEL, title, 20, gx + 128, 232, p['fg'], 'middle')
        for q in range(T):
            for k in range(T):
                same = doc_ids[q] == doc_ids[k] and (k <= q or not causal)
                x, y = gx + k * (mc + mg), 250 + q * (mc + mg)
                if same and not fills[q]:  # the padding is a text of its own
                    d.add(rect(x + 1, y + 1, mc - 2, mc - 2, 3, 'none', f' stroke="{p["mid"]}" stroke-width="2"'))
                else:
                    d.add(
                        rect(
                            x, y, mc, mc, 3.5, fills[q] if same else p['line'], '' if same else ' fill-opacity="0.45"'
                        )
                    )
        d.text(BODY, 'query', 17, gx - 10, 254 + 8 * (mc + mg), p['muted'], 'end')
        d.text(BODY, 'key', 17, gx + 128, 250 + T * (mc + mg) + 24, p['muted'], 'middle')
    d.text(
        BODY,
        'Each token attends only to the tokens of its own text; position_ids restart at 0 with each text.',
        18,
        520,
        576,
        p['muted'],
        'middle',
    )
    return d.svg()


DIAGRAMS = {
    'overview': diagram_overview,
    'embeddings': diagram_embeddings,
    'objectives': diagram_objectives,
    'ecosystem': diagram_ecosystem,
    'packing': diagram_packing,
}


# ---------------------------------------------------------------- tokens


def tokens() -> None:
    names = {k: k.replace('_', '-') for k in PALETTE['light']}
    common = {
        '--slm-radius-sm': '6px',
        '--slm-radius-md': '10px',
        '--slm-radius-lg': '16px',
        '--slm-font-sans': 'system-ui, -apple-system, "Segoe UI", "Noto Sans", "Hiragino Sans", "Noto Sans JP", '
        'sans-serif',
        '--slm-font-mono': 'ui-monospace, SFMono-Regular, Menlo, Consolas, "Liberation Mono", monospace',
    }

    def block(theme: str) -> str:
        return ''.join(f'  --slm-{names[k]}: {v};\n' for k, v in PALETTE[theme].items())

    css = (
        '/* staticlms design tokens. Generated by tools/brand/build.py from PALETTE; edit there. */\n'
        ':root {\n  color-scheme: light dark;\n'
        + ''.join(f'  {k}: {v};\n' for k, v in common.items())
        + block('light')
        + '}\n'
        '@media (prefers-color-scheme: dark) {\n  :root:not([data-theme="light"]) {\n'
        + block('dark').replace('  --', '    --')
        + '  }\n}\n'
        ':root[data-theme="dark"] {\n' + block('dark') + '}\n'
    )
    write('tokens/tokens.css', css)
    write(
        'tokens/tokens.json',
        json.dumps(
            {
                'color': PALETTE,
                'icon': BOTH,
                'radius': {'sm': 6, 'md': 10, 'lg': 16},
                'font': {
                    'sans': common['--slm-font-sans'],
                    'mono': common['--slm-font-mono'],
                    'wordmark': 'Outfit 700 (outlined in the logo files only)',
                },
            },
            indent=2,
        )
        + '\n',
    )


def main() -> None:
    for scheme in SCHEMES:
        write(f'logo/mark-{scheme}.svg', logo_mark(scheme))
        write(f'logo/lockup-{scheme}.svg', logo_lockup(scheme))
        write(f'logo/stacked-{scheme}.svg', logo_stacked(scheme))
    write('favicon/favicon.svg', favicon_svg())
    for n in (16, 32, 48):
        write(f'favicon/src/ico-{n}.svg', raster_mark(n, BOTH['neutral'], PALETTE['light']['accent']))
    write('favicon/src/tile-180.svg', raster_mark(180, BOTH['tile_cells'], BOTH['tile_accent'], BOTH['tile']))
    for theme in ('light', 'dark'):
        for name, fn in DIAGRAMS.items():
            write(f'diagrams/{name}-{theme}.svg', fn(theme))
    write('readme/src/pypi-card.svg', pypi_card())
    write('social/src/social-preview.svg', social())
    tokens()
    print('built')


if __name__ == '__main__':
    main()
