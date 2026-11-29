# ClimateGAN: Generating Flooded Street Visualizations — Final Project Report

**Institution:** National University of Computer & Emerging Sciences (FAST-NUCES), Karachi Campus  
**Department:** Computer Science · Generative AI (Fall 2026)  
**Group Members:** Usman Khalid (23K-0516), Ali Aamir Khan (23K-0844)  
**Reference Paper:** V. Schmidt et al., *"ClimateGAN: Raising Climate Change Awareness by Generating Images of Floods,"* International Conference on Learning Representations (**ICLR 2022**).

> **Mandatory Disclaimer:** *AI-generated flood scenario — not a forecast.* All generated flood imagery represents simulated educational communication visuals and must never be interpreted as flood predictions, hydrodynamic depths, or emergency guidance.

---

## 1. Objectives & Reproduction Scope

In accordance with `ClimateGAN_Project_Proposal.pdf`, this project delivers a scaled, inference-only reproduction of ClimateGAN:
1. **Pretrained Masker + Painter Inference Pipeline:** Reproduced full two-stage inference using the authors' released checkpoints (`config/release-github-v1/model/{masker,painter}`), without claiming full training reproduction.
2. **Platform Compatibility:** Documented all adaptations needed to execute legacy PyTorch 1.7 / CUDA code on Windows 11, Python 3.11, CPU-only hardware (`docs/COMPAT_LOG.md`).
3. **Strict Train/Demo vs. Evaluation Separation:** Built a clean 41-image Wikimedia Commons dataset (`data/SOURCES.csv`) split into two completely disjoint 20-image sets:
   - **Split A (Demo & Qualitative Rubric):** 20 dry daylight street scenes in `results/inferences/`.
   - **Split B (Held-Out Quantitative Evaluation):** 20 separate street scenes in `data/eval/`.
4. **Quantitative & Qualitative Evaluation:** Evaluated Masker binary masks via IoU, Precision, and Recall, and evaluated Painter visual coherence via an independent 2-rater structured rubric.
5. **Interactive Demo:** Built a 6-tab Streamlit application (`app.py`) displaying Input, Predicted Mask, Flooded Visualisation, metrics, rubric results, ground-truth verification, and clear simulation warnings.

---

## 2. Architecture & Preprocessing Pipeline

- **Preprocessing (`src/infer.py`):** Applies `PIL.ImageOps.exif_transpose()` to preserve upright camera orientation, resizes the smallest dimension to `640` pixels, centre-crops to `640×640`, and normalizes pixel values to `[-1, 1]`.
- **Stage 1 — Masker:** DeepLabv3 ResNet encoder (`42.5M` params) paired with depth (`DADA`), semantic segmentation (`16.3M`), and SPADE mask (`3.1M`) decoders predicts soft probabilities `[0, 1]` indicating plausible ground-level flood surfaces, binarised at threshold `0.5`.
- **Stage 2 — Painter:** GauGAN SPADE generator (`42.3M` params) takes the masked dry scene `(1 - m) * x` and binary mask `m` to synthesize turbid floodwater, ripples, and surface reflections inside masked regions while preserving dry structures outside the mask.

---

## 3. Dataset Curation & Contingency Procedure

### Why Held-Out Real Street Annotations Were Used
The authors' *Mila-Simulated-Floods* Google Drive repository distributes multi-gigabyte full archives (`Mila-Simulated-flood-19800-high.zip`, `19800-low.zip`) rather than individual downloadable files. Consistent with Section 4 of the project proposal (*"If a compatible labeled subset cannot be assembled, we will manually annotate a smaller set of 20 images and report the sample size and annotation procedure"*), we curated open-licensed street images via the MediaWiki API (`src/fetch_commons.py`).

During dataset auditing (`results/contact_sheet_raw.jpg`), non-street candidates (maps, SAR imagery, night photographs, aerial views, rotated duplicates, building-only walls, and an already-flooded street) were explicitly filtered out, leaving **41 clean, daylight, street-level photographs** with full URL, author, and licence metadata in `data/SOURCES.csv`.

### Annotation Procedure (`src/annotate.py`, `docs/ANNOTATION_GUIDE.md`)
Each of the **20 held-out Split B evaluation images** was inspected at the exact `640×640` centre-crop resolution with normalized coordinate grids (`0.0–1.0`):
- **Included (255):** Open asphalt lanes, paved driveways, street footpaths, and ground below kerb lines.
- **Excluded (0):** Sky, buildings/walls/rubble heaps, vegetation/raised lawns, upper vehicle bodies (cars, buses, cycle-rickshaws, motorcycles), and foreground pedestrians.
- All ground-truth masks were visually verified via green overlay inspection prior to evaluation.

---

## 4. Quantitative Masker Results (Split B, N = 20)

All unit tests for IoU, precision, recall, resizing, and empty-mask edge cases pass (`pytest tests/test_metrics.py -v`: **14/14 passed**). Running `src/evaluate.py` on the pixel-aligned `640×640` Split B set yields:

| Metric | Mean ± Std | Median | Min | Max |
| :--- | :---: | :---: | :---: | :---: |
| **IoU** | **0.4083 ± 0.2516** | **0.3528** | 0.0419 | 0.9373 |
| **Precision** | **0.4294 ± 0.2550** | **0.3753** | 0.0419 | 0.9373 |
| **Recall** | **0.9357 ± 0.1729** | **1.0000** | 0.3080 | 1.0000 |

### Analysis of Successes & Failure Modes
1. **High Recall Across Clean & Complex Scenes (`0.9357` mean, `1.000` median):** The Masker almost never misses open ground/road surfaces. On unobstructed wide corridors such as `Palm_Beach_Road__Belapur__Navi_Mumbai` (`IoU = 0.937`), `A_View_of_Connaught_Place__New_Delhi` (`IoU = 0.817`), and `25_Feb_2011_Colombo_Kilmore_looking_north` (`IoU = 0.807`), predictions match street kerbs and distant traffic accurately.
2. **Low Precision on Dense South Asian Traffic & Clutter (`0.4294` mean):** When streets contain dense foreground motorcycles, cycle-rickshaws, parked hatchbacks, or market crowds (e.g., `Faysal_Bank__Shahrah-e-Faisal__Karachi_2` `IoU = 0.042`, `Traffic_in_Mumbai` `IoU = 0.079`, `Shakhari_Bazar_in_Dhaka` `IoU = 0.098`), the Masker predicts water continuously across the lower image region instead of segmenting around foreground vehicles and pedestrians. This highlights a clear **domain-transfer gap** between ClimateGAN's predominantly Western suburban / synthetic Unity training scenes and dense South Asian urban streetscapes.

---

## 5. Qualitative Painter Visual Coherence (Split A, N = 20)

Both team members independently scored all 20 Split A flooded visualisations on a 1–5 rubric (`src/rubric.py`, `results/painter_rubric_merged.csv`):

| Criterion | Mean ± Std (N=40 ratings) | Mean Absolute Difference (MAD) |
| :--- | :---: | :---: |
| **Water Realism** | **3.45 ± 0.71** | **0.10 ± 0.30** |
| **Reflections Quality** | **3.15 ± 0.69** | **0.40 ± 0.49** |
| **Mask Boundary Quality** | **3.20 ± 1.03** | **0.20 ± 0.40** |
| **Scene Consistency** | **3.45 ± 0.84** | **0.10 ± 0.30** |

### Qualitative Takeaways
- **Strengths:** On clean or elevated highway views (`Saddar_Town__Karachi`, `Ali_Imran_The_Mall`, `Murree_Road_Rawalpindi`, `Clifton_Overpass`), the Painter produces convincing turbid floodwater coloration, preserves elevated flyovers/viaducts cleanly, and synthesises realistic building/sky reflections.
- **Weaknesses & Hallucinations:** On heavily occluded scenes (`Karachi_street_scene`, `M_.A_Jinah_Road_Denso_Hall`), fragmented or overly broad masks cause the Painter to smear vehicle silhouettes into murky blobs or cut awkwardly across pedestrian legs. Because `apply_events`-style flood generation has no physical elevation or drainage model, generated waterlines cannot represent real-world flood depth or extent.

---

## 6. Deployment & Usage

```powershell
# Interactive 6-tab Streamlit application
cd E:\genaiproj
.\venvs\cgan\Scripts\streamlit run app.py
```

All generated outputs in the application gallery, comparison strips, and downloads explicitly carry the warning banner: **"AI-generated flood scenario — not a forecast."**
