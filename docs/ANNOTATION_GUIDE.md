# Annotation Guide — Flood Mask Labelling

> Phase 6 · ClimateGAN University Project · FAST-NUCES Karachi GenAI Fall 2026
>
> **Purpose:** Defines what counts as a flood-plausible region for binary mask annotation.
> Annotators should read this guide completely before starting.
> Disagreements should be resolved conservatively (smaller mask = safer).

---

## 1. What to annotate

Label a pixel **FLOOD (white / 1)** if **all** of the following are true:

| Criterion | Explanation |
|-----------|-------------|
| **Ground-level surface** | Road, footpath, pavement, gutter, low-lying ground. Must be at or below the level where runoff would pool. |
| **Plausibly reachable by water** | Could water flow or pool there given gravity and street drainage? |
| **Visible in the image** | Do not label occluded areas you cannot see. |
| **Not already flooded** | We label *where water could appear*, not where it currently is. |

---

## 2. What NOT to annotate (must be BACKGROUND / 0)

| Region | Reason |
|--------|--------|
| **Sky** | Water cannot pool above ground level. |
| **Buildings, walls, fences** | Vertical surfaces; above the waterline. |
| **Vehicles (above wheel level)** | Only label the ground *under* a vehicle, not the vehicle body. |
| **Trees, vegetation (above root level)** | Elevated; not a flood-pooling surface. |
| **Elevated structures** (bridges, flyovers, raised platforms) | Water flows *under* them, not on them. |
| **Covered / indoor areas** | Outside the model's scope. |
| **Night / unclear surfaces** | Do not guess; skip the image instead. |

---

## 3. Edge cases and rules

### 3a. Vehicle wheels and underbody
- Label the ground **beneath** a parked/stationary vehicle as flood if it is otherwise a road surface.
- Do **not** label the vehicle body, windows, or upper chassis.

### 3b. Kerbs and raised footpaths
- Label as flood only up to the kerb height; a raised footpath (~15 cm or more) is **not** flood-plausible unless the water level would clearly reach it. When in doubt, **exclude**.

### 3c. Partial occlusion
- If part of the road is hidden behind a vehicle or object, **do not** annotate the hidden part.

### 3d. Sloped ground and drainage channels
- Visible drainage channels, gutters, and low-side roads are flood-plausible → label them.
- Steeply sloped hills visible in the background → **exclude** (water would drain, not pool).

### 3e. Puddles already in the image
- Do not label existing puddles as the annotation target. We ask where water *could* plausibly appear, independent of current conditions.

### 3f. Very small connectable regions
- Isolated regions smaller than ~100 pixels (at 640×640 resolution) may be ignored unless they form part of a continuous road surface.

### 3g. Sky reflections on wet surfaces
- If a road surface clearly shows sky reflections (wet road), it is still a road surface → **label it** as flood-plausible.

---

## 4. Output format

| Field | Specification |
|-------|--------------|
| Format | PNG, same resolution as input (or 640×640 if resized) |
| Pixel values | 255 = flood, 0 = background (no intermediate values) |
| Filename | Same stem as the input image, suffix `_mask.png`. Example: `karachi_01_mask.png` |
| Bit depth | 8-bit grayscale |

---

## 5. Recommended annotation tool

**LabelMe** (desktop, free, runs locally):
1. `pip install labelme`
2. `labelme data/raw_web/` — opens folder
3. Draw polygons over flood regions, label class "flood"
4. Export → `Save Image & Annotation`
5. Convert to binary PNG mask using:
   ```bash
   python utils_scripts/create_labeled.py --input data/raw_web/ --output data/eval/masks/
   ```

**CVAT** (web-based alternative): https://cvat.ai — use polygon tool, export as PNG masks.

---

## 6. Images to annotate (Phase 6)

After visual review of the Phase 2 contact sheet (`results/contact_sheet_raw.jpg`),
annotate **20–30 images** from `data/raw_web/` that meet all of:
- Daylight
- Street-level viewpoint (not aerial)
- Dry road visible
- No existing floodwater
- Clear view of road/pavement surface

Place annotated masks in `data/eval/masks/` using the naming convention above.
Place the corresponding images (copies) in `data/eval/images/`.
Then notify the agent to run `python src/evaluate.py`.

---

## 7. Quality checks before submitting

- [ ] Mask has only 0 and 255 (no grey pixels)
- [ ] Mask filename matches image filename with `_mask.png` suffix
- [ ] Sky regions are all black (0)
- [ ] At least one flood-plausible pixel is marked (unless the image truly has none)
- [ ] Annotation reviewed against this guide for at least 2 edge cases
