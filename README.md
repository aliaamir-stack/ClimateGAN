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

This project is a scaled, practical reproduction of ClimateGAN inference matching [`ClimateGAN_Project_Proposal.pdf`](ClimateGAN_Project_Proposal.pdf):
- **Masker:** Estimates flood-plausible ground regions (roads, pavements, low areas) using a DeepLabv3 encoder paired with depth, segmentation, and SPADE mask decoders.
- **Painter:** Synthesizes floodwater textures, surface reflections, and lighting conditioned on the binary mask via a GauGAN SPADE generator.
- **Inference Only:** Runs the authors' released pretrained checkpoints (`config/release-github-v1/`). No retraining is performed.
- **CPU Fallback:** Adapted cleanly for Windows 11 CPU-only execution (Intel UHD integrated graphics, no CUDA GPU).
- **Strict Data Split:**
  - **Split A (20 scenes):** Used exclusively for qualitative demonstration (`results/inferences/`) and the 2-rater Painter visual-coherence rubric (`results/painter_rubric_merged.csv`).
  - **Split B (20 separate scenes):** Kept completely disjoint from Split A and evaluated quantitatively against manually annotated 640×640 ground-truth masks (`data/eval/`).

---

## 2. Directory Structure

```
E:\genaiproj\
├── app.py                              # Streamlit 6-tab demo & evaluation dashboard
├── apply_events.py                     # Original ClimateGAN batch inference CLI
├── eval_masker.py                      # Authors' evaluation script (reference only)
├── requirements-lock.txt               # Exact pinned working environment freeze
├── ClimateGAN_Project_Proposal.pdf     # Approved course project proposal
├── config/                             # Pretrained weights (Masker & Painter)
│   ├── model/ -> release-github-v1/model/  (NTFS directory junction)
│   └── release-github-v1/model/
│       ├── masker/ (opts.yaml, checkpoints/latest_ckpt.pth ~143 MB)
│       └── painter/ (opts.yaml, checkpoints/latest_ckpt.pth ~724 MB)
├── data/
│   ├── raw_web/                        # 41 curated daylight street photos (Wikimedia Commons)
│   ├── raw_own/                        # Optional custom user photos
│   ├── eval/                           # Held-out Split B evaluation set (20 images)
│   │   ├── images/                     # 20 640x640 centre-cropped test images
│   │   └── masks/                      # 20 binary 0/255 reference ground-truth masks
│   ├── sim_subset/                     # Mila-Simulated-Floods staging folder
│   └── SOURCES.csv                     # Image provenance log (URL, author, licence)
├── docs/
│   ├── ANNOTATION_GUIDE.md             # Ground-truth flood mask labelling rules
│   ├── AUTHOR_EVAL_NOTES.md            # Analysis of authors' evaluation logic
│   ├── COMPAT_LOG.md                   # Compatibility patch log (Entries 001–008)
│   ├── FINAL_REPORT.md                 # Course final reproduction report
│   ├── MILA_SIMULATED_FLOODS_README.md # Upstream dataset documentation
│   └── PIPELINE.md                     # Masker + Painter preprocessing & pipeline spec
├── results/
│   ├── contact_sheet_raw.jpg           # Contact sheet of curated Wikimedia raw images
│   ├── contact_sheet_20_inferences.jpg # 20-scene Split A master gallery sheet
│   ├── sample_flooded.png              # Representative flooded street output
│   ├── inferences/                     # Split A masks, flooded PNGs, and 3-panel strips
│   ├── overlays/                       # Split B 3-panel evaluation overlays (Input | Pred | GT)
│   ├── best_5/                         # Top 5 highest-IoU Split B overlays
│   ├── worst_5/                        # Top 5 failure-case Split B overlays
│   ├── metrics_per_image.csv           # Detailed IoU, precision, recall per Split B scene
│   ├── metrics_summary.csv             # Summary statistics across N=20 Split B scenes
│   ├── painter_rubric.csv              # Blank Split A rubric template
│   ├── painter_rubric_Usman.csv        # Rater 1 (Usman Khalid) qualitative scores
│   ├── painter_rubric_Ali.csv          # Rater 2 (Ali Aamir Khan) qualitative scores
│   └── painter_rubric_merged.csv       # Merged scores & inter-rater agreement (MAD)
├── src/
│   ├── fetch_commons.py                # EXIF-aware Wikimedia API image fetcher & filter
│   ├── infer.py                        # Masker & Painter CPU wrappers + 640x640 preprocessors
│   ├── run_batch_demo.py               # Split A batch inference + gallery builder
│   ├── annotate.py                     # Held-out Split B polygon rasterizer & exporter
│   ├── metrics.py                      # Binary IoU, Precision, and Recall functions
│   ├── evaluate.py                     # Split B evaluation runner & overlay generator
│   └── rubric.py                       # Qualitative Painter rubric creation & merge tool
└── tests/
    └── test_metrics.py                 # 14 pytest unit tests verifying metric math
```

---

## 3. Quantitative Evaluation Results (Held-Out Split B, N=20)

Because the full Mila-Simulated-Floods dataset is hosted solely as multi-gigabyte archives (exceeding course storage/transfer constraints without partial downloads), we followed our proposal contingency plan and manually annotated **20 separate held-out street scenes** (`data/eval/`) per `docs/ANNOTATION_GUIDE.md`. Both predicted and reference masks are evaluated in the exact `640×640` EXIF-corrected centre-crop frame (`src/evaluate.py`).

| Metric | Mean ± Std | Median | Interpretation |
| :--- | :--- | :--- | :--- |
| **Intersection over Union (IoU)** | **0.4083 ± 0.2516** | **0.3528** | Sensitive to foreground vehicles/crowds over-masked as floodable road |
| **Precision** | **0.4294 ± 0.2550** | **0.3753** | High false positives when dense motorcycles/rickshaws/pedestrians occupy the street |
| **Recall** | **0.9357 ± 0.1729** | **1.0000** | Masker consistently covers virtually all visible road surfaces |

### Representative Successes & Failure Cases
- **Best Performing Scenes (Clean Unobstructed Roads):**
  - `Palm_Beach_Road__Belapur__Navi_Mumbai` (**IoU: 0.937**, Prec: 0.937, Rec: 1.000) — Clean multi-lane boulevard; Masker separates road from high-rise skyline and shoulder cars accurately.
  - `A_View_of_Connaught_Place__New_Delhi` (**IoU: 0.817**, Prec: 0.817, Rec: 1.000) — Paved plaza and road cleanly bounded below colonnade and trees.
  - `25_Feb_2011_Colombo_Kilmore_looking_north` (**IoU: 0.807**, Prec: 0.807, Rec: 1.000) — Clear street lane cleanly segmented below rubble curb.
- **Representative Failure Cases (Dense Clutter & Foreground Occlusion):**
  - `Faysal_Bank__Shahrah-e-Faisal__Karachi_2` (**IoU: 0.042**, Prec: 0.042, Rec: 1.000) — Parked white car and dense row of motorcycles fill the foreground pavement; Masker blankets the lower half regardless.
  - `Traffic_in_Mumbai` (**IoU: 0.079**, Prec: 0.079, Rec: 1.000) — Dense pedestrian market crowd and delivery van; Masker predicts water across standing pedestrians.
  - `Shakhari_Bazar_in_Dhaka` (**IoU: 0.098**, Prec: 0.106, Rec: 0.584) — Narrow bazaar alley packed with rickshaws and riders.

---

## 4. Qualitative Painter Rubric (Split A, N=20 × 2 Raters)

Evaluated independently on the 20 Split A inference outputs by **Usman Khalid** and **Ali Aamir Khan** (1–5 scale):

| Dimension | Mean Score (1–5) | Inter-Rater Agreement (MAD) | Key Observation |
| :--- | :--- | :--- | :--- |
| **Water Realism** | **3.45 ± 0.71** | **0.10 ± 0.30** | Convincing turbid/brownish runoff texture on open highways and boulevards. |
| **Reflections** | **3.15 ± 0.69** | **0.40 ± 0.49** | Plausible facade & tree reflections (e.g., `Saddar_Town`, `Denso_Hall`), softer in heavy glare. |
| **Mask Boundary Quality** | **3.20 ± 1.03** | **0.20 ± 0.40** | Strong curb tracking on uncluttered avenues; degrades sharply in crowds (`Karachi_street_scene`). |
| **Scene Consistency** | **3.45 ± 0.84** | **0.10 ± 0.30** | Preserves dry upper architecture/overpasses (`Murree_Road`), struggles when gridlocked cars smear. |

---

## 5. How to Run

### A. Launch Interactive Streamlit Dashboard
```powershell
cd E:\genaiproj
.\venvs\cgan\Scripts\streamlit run app.py
```
Open `http://localhost:8501` for all 6 tabs: Live Inference Demo, Split A Gallery, Split B Quantitative Metrics & Best/Worst 5, Painter Rubric, Ground-Truth Verification Tool, and Project Ethics.

### B. Verify Metric Unit Tests
```powershell
.\venvs\cgan\Scripts\pytest tests/test_metrics.py -v
```
*(14/14 tests pass verifying perfect match, disjoint, partial overlap, empty masks, nearest-neighbour resizing, and custom thresholds).*

### C. Re-run Split A Demo Batch & Split B Evaluation
```powershell
# Re-generate Split A (20 demo inferences + contact sheet)
.\venvs\cgan\Scripts\python src/run_batch_demo.py

# Re-export Split B reference masks and evaluate Masker
.\venvs\cgan\Scripts\python src/annotate.py --export-all
.\venvs\cgan\Scripts\python src/evaluate.py

# Re-merge Painter rubrics
.\venvs\cgan\Scripts\python src/rubric.py --merge results/painter_rubric_Usman.csv results/painter_rubric_Ali.csv
```

---

## 6. Environment & Compatibility Summary

| Original Code Requirement | Issue on Windows 11 Python 3.11 CPU | Applied Adaptation |
| :--- | :--- | :--- |
| `torch==1.7.0` | No Python 3.11 Windows wheel | Installed `torch==2.2.2+cpu`, `torchvision==0.17.2+cpu` |
| `numpy>=2.0` / `pyarrow>=26` | PyTorch 2.2 requires NumPy 1.x; PyArrow 26 requires NumPy 2.0 | Pinned `numpy==1.26.4`, `pandas==2.3.3`, `pyarrow==15.0.2` |
| `kornia` latest | Used `torch.uint16` (PyTorch 2.5+) | Pinned `kornia==0.6.8` |
| `comet_ml` | Fails without external API key | Added stub module in `src/infer.py` |
| Hardcoded `.cuda()` | Crashes on CPU-only machine | Monkey-patched `.cuda()` & `torch.load` in `src/infer.py` |
| `opts.yaml` checkpoint paths | Looked in `config/model/` | Created NTFS junction `config\model` -> `config\release-github-v1\model` |
| EXIF orientation & crop alignment | Rotated JPEGs & stretched overlays | Added `exif_transpose` + unified 640×640 centre-crop helpers |

See [`docs/COMPAT_LOG.md`](docs/COMPAT_LOG.md) for full details.
