# StaticLMs brand

The mark is a 3 x 3 grid of rounded cells with the middle row shifted one cell to the right, representing one row read from a fixed table.

StaticLMs is an independent project built on open-source libraries from Hugging Face, model2vec, and sentence-transformers. It is not affiliated with, sponsored by, or endorsed by any of those projects.

## Which file to use

| Need | File |
|---|---|
| README header (GitHub) | `logo/lockup-light.svg` and `logo/lockup-dark.svg` in a `<picture>`, at absolute raw URLs (see the top of `README.md`) |
| PyPI long description | `readme/pypi-logo.png`, the `<img>` fallback of the README's `<picture>`: PyPI strips `<source>` elements and shows this fallback image on any page colour |
| Docs header, 32 to 40 px tall | `logo/lockup-light.svg`, `logo/lockup-dark.svg` |
| Square spaces, avatars | `logo/mark-*.svg`, or `logo/stacked-*.svg` when the name must appear |
| One-colour printing, overlays | `logo/*-mono-dark.svg` on light grounds, `logo/*-mono-white.svg` on dark or photographic grounds |
| Browser tab | `favicon/favicon.svg` (switches with `prefers-color-scheme`) and `favicon/favicon.ico` (16, 32, 48) |
| Home screen | `favicon/apple-touch-icon.png` (180) |
| Repository social preview | `social/social-preview.png` (1280 x 640) |
| Diagrams | `diagrams/<name>-{light,dark}.svg`; alt text in English and Japanese in `diagrams/ALT.md` |

Put the tagline in README text rather than inside the image so translated READMEs can share the same graphic.

## Colour

| Role | Light | Dark |
|---|---|---|
| Ink (mark cells, wordmark ink) | `#26344d` | `#d9e2ee` |
| Accent (the pulled row) | `#e8622c` | `#ff8450` |
| Text | `#1b2333` | `#e6edf3` |
| Muted text | `#5b6576` | `#9aa6b5` |
| Link | `#b9481a` | `#ff9466` |
| Mid (frozen parts in diagrams) | `#7d8ca2` | `#64738a` |
| Page | `#ffffff` | `#0d1117` |
| Surface | `#f6f4f0` | `#151b24` |

Icons that must remain legible on arbitrary backgrounds use the neutral `#6b7a90` with the light accent. Find the full set, including admonition and code colours, in `tokens/tokens.css` and `tokens/tokens.json`. Reserve the accent for the shifted row, a chosen token, or a single highlight. Do not use it for body text: on white its contrast is 3.4:1 (graphic use), so links use `#b9481a` instead.

## Clear space and minimum size

- Clear space: leave one cell pitch (one quarter of the mark's height) on each side. For the lockup, measure from the mark.
- Minimum size: render the lockup at 20 px tall or larger on screen, and the mark alone at 16 px or larger. Below 20 px, use the mark alone.
- At 16 and 48 px, use the pixel-fitted drawings in `favicon/` rather than scaling the master SVG.

## Don't

- Recolour the cells, or place the accent on a row other than the middle one.
- Align the shifted middle row with the other rows, or change the number of cells.
- Stretch, rotate, outline, or add shadows or gradients.
- Set the wordmark in another typeface, or retype it as live text in place of the outlined file.
- Place the light lockup on dark grounds or the dark lockup on light grounds.
- Combine the mark with another project's logo or emoji into one badge.

## Typeface

The wordmark uses Outfit (weight 700), copyright 2021 The Outfit Project Authors, under the SIL Open Font License 1.1. Logo files store vector outlines rather than font references. Diagrams also use JetBrains Mono (weight 500, SIL OFL 1.1) for identifiers. Rather than shipping font files in the repository, `tools/brand/build.py` downloads both fonts from a pinned `google/fonts` commit and verifies their SHA-256 digests. Documentation and README prose use the system font stack in `tokens/tokens.css`.

## Rebuild

From the repository root:

```bash
uv run --no-project --with uharfbuzz==0.57.0 --with fonttools==4.69.1 python -I tools/brand/build.py
uv run --no-project --with resvg-py==0.5.0 --with pillow==13.0.0 python -I tools/brand/render.py
```

`tools/brand/build.py` defines the colour palette and generates the token files and SVGs in this directory. `tools/brand/render.py` renders `favicon.ico`, `apple-touch-icon.png`, `pypi-logo.png`, and `social-preview.png` from the SVG sources in each `src/` subdirectory.
