# DCGFormer project page

Static project website for **"DCGFormer: Surface-Anchored Attention for Anatomy-Aware Retinal Layer Segmentation in OCT Volumes"**.
Code: https://github.com/mohmedelsharkawy/DCGFormer

## Deploy (GitHub Pages)

The site is plain HTML/CSS/JS with no build step. It lives at the root of the `gh-pages` branch (keep `.nojekyll`);
enable Pages for that branch in the repository settings.

The link-preview tags (`og:url`, `og:image`, `twitter:image` in `index.html`) use the absolute address
`https://mohmedelsharkawy.github.io/DCGFormer/`. If the page is published at another address, replace that prefix in those three
tags (link previews ignore relative image paths).

Preview locally with `python -m http.server 8000` and open http://localhost:8000 (the 3-D viewer loads its data with
`fetch`, so opening `index.html` directly from disk will not show it). Python's simple server does not answer byte-range requests,
so jumping to a step of the walkthrough video only works on a server that does (GitHub Pages does).

External resources: Google Fonts (Newsreader, Inter) and three.js 0.160.0 from jsDelivr (loaded only when the 3-D viewer
scrolls into view). Icons are inline SVG; the attention equation is a pre-rendered inline SVG.

## Page structure

1. Title, authors, affiliations, venue and link buttons (the Paper button is disabled until the paper is public)
2. Teaser: a 14-second loop of LOUVRE volume V128 (16:9 file on wide screens, 4:5 file on phones) and a one-line tagline
3. TL;DR, four key numbers, abstract and index terms, the five contributions (short cards; the paper's wording in a collapsible block)
4. Method: Fig. 2, the four building blocks, the step-by-step walkthrough video (chapter buttons), Surface-Anchored Attention (Fig. 3)
5. Datasets: LOUVRE (numbers of Table I, an annotated B-scan, availability), Duke DME and HCMS with their download pages
6. Results: qualitative videos (tabs), Table II (the only table of the page: LOUVRE comparison, five-fold cross-validation; overall
   metrics first, per-layer Dice on request), interactive 3-D viewer, plain vs. surface-anchored attention (slider and layer thickness)
7. Code and compared methods: the repository, three steps to run it on public data, links to the code and paper of the 16 compared
   methods, BibTeX
8. Footer

## Contents

| Path | What it is |
| --- | --- |
| `index.html` | the page; Table II is static HTML generated from the paper's LaTeX table (five-fold cross-validation, 16 baselines, DCGFormer-XS/S/M/L) |
| `assets/css/style.css` | styles (white theme, responsive down to 360 px, reduced-motion aware) |
| `assets/js/main.js` | sticky-nav state, lazy video loading and autoplay while visible, walkthrough chapter buttons, video tabs, Table II column toggle, before/after slider, lightbox, back-to-top |
| `assets/js/viewer.js` | interactive 3-D layer viewer (three.js 0.160.0 from jsDelivr, imported on demand); the camera is fitted to the viewer's width-to-height ratio |
| `assets/data/viewer_meta.json`, `viewer_surfaces.u16`, `viewer_bscans.jpg` | surfaces of LOUVRE test volume V76 for the viewer (uint16, 7 methods x 12 surfaces x 11 B-scans x 256 A-scans, row x 4, B-scans flattened to the ILM for display; 65535 = A-scan not drawn) and its flattened B-scans |
| `assets/video/teaser_wide.mp4`, `teaser_tall.mp4` (+ `.jpg` posters) | the teaser loop, 1920 x 1080 and 1080 x 1350 (phone version, every label at least 40 px); an inline script next to the video picks the file |
| `assets/video/walkthrough.mp4`, `walkthrough.jpg`, `walkthrough_chapters.vtt` | the step-by-step pipeline video of the same volume (68 s, click to play; it follows B-scan 10 and, before its summary, shows the three best-segmented LOUVRE test volumes), its title poster and its chapters |
| `assets/video/turntable.mp4`, `hero.mp4`, `sweep_duke.mp4`, `sweep_hcms.mp4` (+ posters) | qualitative videos, all on white: the seven label volumes and the rotating DCGFormer block of LOUVRE V76, B-scan sweeps of Duke DME and HCMS |
| `assets/img/*.webp` | paper figures (Fig. 2, Fig. 3, layer-thickness figure), the before/after slider images (LOUVRE V45, B-scan 5) and the annotated LOUVRE B-scan (V60, B-scan 6) |
| `assets/img/og_card.jpg` | 1200 x 630 link-preview card |

Videos below the fold carry `data-src` and receive their `src` from `main.js` when they scroll into view; they then
play muted while visible. To replace the teaser, overwrite `assets/video/teaser_wide.mp4`, `teaser_tall.mp4` and their posters; the
caption in `index.html` (marked `CASE-CAPTION`) names the volume, so update it together with the videos.

## Data and privacy

Every number in the text and in Table II is taken from the paper. LOUVRE volumes are identified only by anonymous indices
(e.g. V128, V76); no original file or folder names are included. LOUVRE itself is not distributed here; it will be released upon
acceptance of the paper.
