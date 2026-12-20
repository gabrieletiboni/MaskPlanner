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
| `scripts/` | `thumbs.mjs` (gallery thumbnails), `social.mjs` (link-preview image), `check.mjs` (smoke test of a served build). They need Chrome and a running dev or preview server. |
| `pipeline/` | Python scripts that produced `public/data/` |

## Regenerating the 3D data (optional)

The files in `public/data/` are committed, so this is only needed to change the gallery.

1. Put the following in `site/pipeline/work/` (or point `MASKPLANNER_WORK` elsewhere):
   - `code/`: a checkout of [vandal-lab/MaskPlanner](https://github.com/vandal-lab/MaskPlanner) with
     `pretrained_models/EBW7Q-S42/` (joint cuboids + windows + shelves model);
   - `zenodo/<category>.zip`: the category archives of the
     [Extended PaintNet dataset](https://zenodo.org/records/14967945);
   - `containers_pred/`: final container predictions in offline format (or set `CONTAINERS_PRED_DIR`).
2. Run, from `site/pipeline/`:

```bash
uv run python extract.py cuboids-v2          # per category: keeps only the test-split files
uv run python infer.py cuboids-v2            # per category: runs the model, stores every intermediate output
uv run python from_run.py work/runs/WM4RT-S82 windows-v2 1014.656   # paper run: saved outputs, 1014.656 mm per unit
uv run python stats.py cuboids-v2 shelves-v2 && MASKPLANNER_PRED=pred_official uv run python stats.py windows-v2
uv run python build_data.py                  # picks the gallery objects and writes ../public/data
cd .. && npm run dev & node scripts/thumbs.mjs
```

What the page shows, and how it was chosen:

- Windows: the raw test outputs saved by the windows model used for the paper's figures (run `WM4RT-S82`:
  segments, masks, mask confidences), with the standard postprocessing run again by `from_run.py`. The first
  object is the window of the paper's qualitative figures, the second the window painted on the real robot.
- Cuboids and shelves: raw outputs of the joint checkpoint (`EBW7Q-S42`) on test objects, same postprocessing.
- For each category, the remaining objects are picked automatically to cover different shapes, among the 80%
  of test objects closest to the expert paths.
- Containers: final paths only, from the container-only model evaluated in the paper.
- The paint animation marks surface within reach of the spray cone. It is an illustration, not the paint
  simulator used for the coverage numbers in the paper.
