# MaskPlanner website

Source of the project page. It is a static site (Vite + TypeScript + three.js) that GitHub Pages serves from
`docs/` on `main`. `docs/` is build output: edit files here, then rebuild.

## Build

```bash
cd site
npm install
npm run dev        # local dev server, http://127.0.0.1:5183
npm run build      # writes the static site to ../docs
npm run preview    # serves the built site, http://127.0.0.1:5184
```

To publish, commit the rebuilt `docs/` and push to `main`.

## Layout

| Path | Content |
| --- | --- |
| `index.html`, `src/` | page, styles and the 3D viewer |
| `public/assets/` | videos, figures, icons (copied as-is to `docs/assets/`) |
| `public/data/` | one binary file and one thumbnail per gallery object, plus `manifest.json` |
| `scripts/` | `thumbs.mjs` (gallery thumbnails), `social.mjs` (link-preview image), `check.mjs` (smoke test of a served build), `shots.mjs`, `tour.mjs`, `one.mjs` (screenshots for review). They need Chrome and a running dev or preview server. |
| `pipeline/` | Python scripts that produced `public/data/` |

## Regenerating the 3D data (optional)

The files in `public/data/` are committed, so this is only needed to change the gallery.

1. Put the following in `site/pipeline/work/` (or point `MASKPLANNER_WORK` elsewhere):
   - `code/`: a checkout of [vandal-lab/MaskPlanner](https://github.com/vandal-lab/MaskPlanner);
   - `zenodo/<category>.zip`: the category archives of the
     [Extended PaintNet dataset](https://zenodo.org/records/14967945);
   - `runs/<RUN>/`: the folders of the training runs listed below, each with `config.yaml` and the
     `last_test_batch*.npy` files written at the end of training (and `last_checkpoint.pth` for timing).
2. Run, from `site/pipeline/`:

```bash
uv run python extract.py cuboids-v2          # per category: keeps only the test-split files
uv run python from_runs.py                   # converts the saved outputs of every run, all categories
uv run python build_data.py                  # picks the gallery objects and writes ../public/data
cd .. && npm run dev & node scripts/thumbs.mjs
```

Optional, for the forward-pass time shown in the panel (run before `from_runs.py`):
`MASKPLANNER_RUN=work/runs/<RUN> MASKPLANNER_PRED=pred_rerun_timing uv run python infer.py <category>`.

## What the page shows

Everything in 3D comes from the test outputs saved by the training runs evaluated in the paper. Nothing is
generated again by a model; for MaskPlanner only the standard postprocessing is run again on the saved
segments, masks and confidences.

| | Cuboids | Windows | Shelves | Containers |
| --- | --- | --- | --- | --- |
| MaskPlanner | O5OQ1-S80 | WM4RT-S82 | BKO0J-S83 | U1MIP-S82 |
| MaskPlanner without AP2S | WZLHU-S29 | X2O41-S81 | V8C85-S28 | BVDZ5-S29 |
| Point-wise | QQGMV-S82 | C8ERQ-S27 | OWMWG-S24 | 73ECH-S81 |
| Autoregressive | H2WKL-S46 | VY9HX-S47 | YAI8W-S46 | ADMJF-S46 |
| Path-wise | LB1W4-S42 | U5W6W-S42 | GHFT8-S42 | RW21Y-S42 |

- Walkthrough and hero: window `101_wr1fr_1`, with the model whose paths were executed on the real robot
  (`GZ9WH-S52`). The real-robot cuboid `232_cube_1000_719_1396` uses `JJ486-S52`.
- First object of each category: the one in the paper's qualitative figure (test samples 10, 13, 13 and 10).
  The explorer shows only these four, with a picker for the method. The other gallery objects are still
  exported; `SHOW_GALLERY` in `src/main.ts` and a commented block in `index.html` bring them back.
- Remaining gallery objects: picked automatically to cover different shapes, among the 80% of test objects
  closest to the expert paths. The limitations section shows hand-picked objects from the other end.
- Baselines: final output only. The point-wise baseline predicts unordered poses, so it is drawn as points.
- Each run uses its own normalisation (`utils/disk.py` in the code). `from_runs.py` converts positions to the
  one of the public preprocessed files, 776.17 mm per unit.
- The spray animation is a simple powder-deposition model computed in the browser (`src/paint.ts`): each
  waypoint deposits powder inside the footprint of its spray cone (radius 110 mm), most at the centre, and the
  amounts add up to full cover. It is an illustration, not the paint simulator used for the coverage numbers
  in the paper.
