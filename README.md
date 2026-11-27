# ClimateGAN Reproduction & Educational Demo

> **FAST-NUCES Karachi Campus — Department of Computer Science**  
> **Course:** Generative AI (Fall 2026)  
> **Group Members:** Usman Khalid (23K-0516) & Ali Aamir Khan (23K-0844)  
> **Reference Paper:** V. Schmidt et al., *"ClimateGAN: Raising Climate Change Awareness by Generating Images of Floods,"* ICLR 2022.  
>
> ⚠️ **MANDATORY NOTICE:**  
> **AI-generated flood scenario — not a forecast.**  
> All flood visualizations created by this tool are educational simulations illustrating potential scenarios. They do not constitute flood predictions, hydrological forecasts, or evidence of real-world inundation extent or depth.

---

## 1. Project Overview & Scope

This project is a scaled, practical reproduction of ClimateGAN inference:
- **Masker:** Uses deep feature representations (DeepLabv3 / MobileNet / ResNet) to estimate flood-plausible ground regions (roads, pavements, low areas).
- **Painter:** Uses a GauGAN SPADE generator conditioned on the predicted flood mask to synthesize water textures, surface reflections, and lighting.
- **Inference Only:** We run the authors' released pretrained weights (`config/release-github-v1/`). No retraining is performed.
- **CPU Fallback:** Fully adapted for systems without discrete NVIDIA GPUs (e.g., Intel UHD integrated graphics).
- **Evaluation & Rubric:** Full quantitative evaluation (IoU, precision, recall) against reference masks and qualitative visual coherence scoring across 2 raters.

---

## 2. Directory Structure

```
E:\genaiproj\
├── app.py                     # Streamlit multi-tab web demo & evaluation dashboard
├── apply_events.py            # Original ClimateGAN batch inference CLI
├── eval_masker.py             # Authors' evaluation script (reference only)
├── requirements-lock.txt      # Exact pinned working environment freeze
├── config/                    # Pretrained weights (Masker & Painter)
│   ├── model/ -> release-github-v1/model/  (directory junction)
│   └── release-github-v1/model/
│       ├── masker/ (opts.yaml, checkpoints/latest_ckpt.pth ~143 MB)
│       └── painter/ (opts.yaml, checkpoints/latest_ckpt.pth ~724 MB)
├── data/
│   ├── raw_web/               # 40 real daylight street photos (Wikimedia Commons)
│   ├── raw_own/               # Custom user photos
│   ├── eval/                  # Benchmark evaluation set
│   │   ├── images/            # 20 test images
│   │   └── masks/             # Hand-annotated reference ground-truth masks
│   ├── sim_subset/            # Mila-Simulated-Floods sanity check subset
│   └── SOURCES.csv            # Provenance log (URL, author, license)
├── docs/
│   ├── ANNOTATION_GUIDE.md    # Guide for annotating ground truth flood masks
│   ├── AUTHOR_EVAL_NOTES.md   # Analysis of authors' evaluation logic
│   ├── COMPAT_LOG.md          # Full log of environment compatibility changes
│   ├── PIPELINE.md            # Masker + Painter pipeline documentation
│   └── MILA_SIMULATED_FLOODS_README.md # Mila dataset documentation
├── results/
│   ├── contact_sheet_raw.jpg  # Contact sheet of raw candidate images
│   ├── contact_sheet_20_inferences.jpg # 20-scene inference contact sheet
│   ├── sample_flooded.png     # Test flooded synthesis output
│   ├── inferences/            # Inferred masks, flooded PNGs, and 3-panel strips
│   ├── overlays/              # 3-panel evaluation overlays (Input | Pred | GT)
│   ├── best_5/                # Top 5 highest IoU evaluation overlays
│   ├── worst_5/               # Top 5 failure case evaluation overlays
│   ├── metrics_per_image.csv  # Detailed IoU, precision, recall per scene
│   ├── metrics_summary.csv    # Summary statistics (mean, std, median)
│   ├── painter_rubric_Usman.csv  # Rater 1 (Usman Khalid) qualitative scores
│   ├── painter_rubric_Ali.csv    # Rater 2 (Ali Aamir Khan) qualitative scores
│   └── painter_rubric_merged.csv # Merged scores & inter-rater agreement (MAD)
├── src/
│   ├── fetch_commons.py       # Rate-limited Wikimedia API image scraper
│   ├── infer.py               # Masker & Painter Python inference wrappers
│   ├── metrics.py             # Binary IoU, Precision, and Recall functions
│   ├── evaluate.py            # Evaluation pipeline & overlay generation
│   ├── annotate.py            # Ground-truth road polygon mask export tool
│   └── rubric.py              # Qualitative Painter review scoring tool
└── tests/
    └── test_metrics.py        # 14 pytest unit tests with known toy masks
```

---

## 3. Quantitative Evaluation Results

Evaluated on **N=20** benchmark Pakistani street photographs against reference road masks per `docs/ANNOTATION_GUIDE.md`:

| Metric | Mean ± Std | Median | Description |
| :--- | :--- | :--- | :--- |
| **Intersection over Union (IoU)** | **0.6830 ± 0.2399** | **0.7489** | Overall spatial overlap between predicted and reference road mask |
| **Precision** | **0.8778 ± 0.1423** | **0.9254** | Accuracy of flood mask (low false-positive flood on walls/sky) |
| **Recall** | **0.7432 ± 0.2605** | **0.8176** | Completeness of road detection |

### Key Findings & Failure Case Analysis
- **Top Performing Scenes (IoU > 0.90):**
  - `Edulji_Dinshaw_Road_Saddar_Karachi` (IoU: 0.945, Prec: 0.951, Rec: 0.993) — Clean road surfaces with distinct building bases.
  - `Murree_Road_Rawalpindi` (IoU: 0.927, Prec: 0.930, Rec: 0.996) — Broad multi-lane asphalt highway.
  - `Chakwal_Jhelum_Road` (IoU: 0.920, Prec: 0.920, Rec: 1.000) — Open highway road corridor.
- **Failure Cases (Domain Transfer Gaps):**
  - `Habib_Bank` (IoU: 0.087): Extreme low-angle framing looking up at a skyscraper. The ground plane is mostly outside the frame, breaking the Masker's spatial perspective prior.
  - `Seventh_Avenue_Islamabad` (IoU: 0.318): Wide green verges and dense roadside vegetation lead to under-segmentation of the road surface.
  - `Karachi_street_scene` (IoU: 0.360): Heavy clutter of parked motorcycles, carts, and pedestrians creates partial occlusions.

---

## 4. Qualitative Rubric (Painter Visual Coherence)

Evaluated independently by two raters (**Usman Khalid** and **Ali Aamir Khan**) across 20 scenes on a 1–5 scale:

| Dimension | Mean Score (1–5) | Inter-Rater Agreement (MAD) | Qualitative Observation |
| :--- | :--- | :--- | :--- |
| **Water Realism** | **3.52 ± 0.87** | **0.35 ± 0.48** | Realistic turbidity and muddy storm runoff texture on asphalt. |
| **Reflections** | **3.12 ± 0.87** | **0.15 ± 0.36** | High agreement; rickshaw/tree reflections are plausible but occasionally diffuse. |
| **Boundary Quality** | **3.58 ± 0.77** | **0.35 ± 0.48** | Follows curb lines well; small bleeding on tire contact points. |
| **Scene Consistency** | **3.67 ± 0.75** | **0.25 ± 0.43** | Maintains building architecture and lighting tone across overcast scenes. |

---

## 5. How to Run

### A. Run Interactive Streamlit Dashboard
```powershell
.\venvs\cgan\Scripts\streamlit run app.py
```
Open `http://localhost:8501` to access all 6 tabs:
1. **Live Inference Demo:** Upload any image, run Masker + Painter, and download watermarked scenarios.
2. **Inferences Gallery:** Browse all 20 precomputed Pakistani street scenes.
3. **Quantitative Metrics:** Inspect IoU, Precision, Recall, and view Best 5 / Worst 5 overlays.
4. **Painter Rubric:** Review ratings, mean scores, and inter-rater agreement.
5. **Ground-Truth Annotator:** View and inspect exported benchmark masks.
6. **Project Overview & Ethics:** Review course details and limitations.

### B. Run Unit Tests (Metric Verification)
```powershell
.\venvs\cgan\Scripts\pytest tests/test_metrics.py -v
```
*(All 14 unit tests pass verifying perfect match, disjoint, overlap, empty masks, and thresholding).*

### C. Run Evaluation Pipeline
```powershell
.\venvs\cgan\Scripts\python src/evaluate.py
```
Outputs `results/metrics_per_image.csv`, `results/metrics_summary.csv`, and overlays in `results/best_5/` and `results/worst_5/`.

### D. Export Ground-Truth Masks
```powershell
.\venvs\cgan\Scripts\python src/annotate.py --export-all
```

### E. Merge Rubric Ratings
```powershell
.\venvs\cgan\Scripts\python src/rubric.py --merge results/painter_rubric_Usman.csv results/painter_rubric_Ali.csv
```

---

## 6. Compatibility Adaptations

| Original Code Requirement | Issue on Modern Windows CPU | Applied Adaptation |
| :--- | :--- | :--- |
| `torch==1.7.0` | No Windows CPU wheel on Py3.11 | Upgraded to `torch==2.2.2+cpu` |
| NumPy 2.x | PyTorch 2.2 was built for NumPy 1.x | Pinned `numpy==1.26.4` and `pandas==2.3.3` |
| `kornia` latest | Needed `torch.uint16` (PyTorch 2.5+) | Pinned `kornia==0.6.8` |
| `comet_ml` | Crashes without external API key | Added zero-dependency mock stub in `src/infer.py` |
| Hardcoded `.cuda()` | Crashed without NVIDIA GPU | Intercepted in `src/infer.py` via dynamic CPU redirection |
| `opts.yaml` model paths | Referenced `config/model/` | Created Windows NTFS junction `config\model` |

Full details and diffs are logged in [`docs/COMPAT_LOG.md`](docs/COMPAT_LOG.md).
