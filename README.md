# Procedural vessels for vessel segmentation

This repository contains the image and mask generator used in *Towards Universal Vessel Segmentation via Mechanistic Interpretability* by Dylan Joseph and Heng Fan. It supplied the procedural training images and ten of the sixteen vessel trees in the renderer comparison in Appendix E.

## Generate the image and mask pairs

Run these commands from the repository root. The first generation command creates the training pool. The second writes the separate validation manifest.

```bash
python -m pip install -r requirements.txt
python generate_dataset.py --out paper-data -n 1000000 --workers 4
python generate_dataset.py --out paper-data --start 1000000 -n 2000 --workers 4 --manifest manifest_val.csv
```

For a small check, use `-n 15` in the first command. This covers all five presets and all three palettes.

Each row of `manifest.csv` or `manifest_val.csv` identifies a WebP image in `images/` and its binary PNG mask in `masks/`. The files are grouped by thousands. For example, index 0 gives `images/0000/0000000.webp` and `masks/0000/0000000.png`. Mask value 1 marks a vessel.

## Reproduce the ten tree masks in Appendix E

The paper used seeds 1 and 2 for each preset. The five presets produce sparse, radial, coronary, fan-shaped and retinal trees, respectively.

```python
from generate_vessels import CONFIGS, generate

masks = {
    (preset, seed): generate(**config(seed))
    for preset, config in CONFIGS.items()
    for seed in (1, 2)
}
```

The study combined these ten masks with six trees from its separate evaluation code. The **Repository** columns in Appendix E use `render_input` from [generate_vessels.py](generate_vessels.py) with the contrast sign set separately for bright and dark vessels. The original and cylinder renderers belong to the evaluation code.
