# Cellpose-SAM Segmentation, Classification and Quantification SOP

This SOP takes a 2D or 3D microscopy dataset from raw images to per-cell measurements and per-cell-type counts with [Cellpose-SAM](https://www.biorxiv.org/content/10.1101/2025.04.28.651001v1) (cellpose 4.2 or newer). It works for conventional 2D images, slide-scanner crops, and cleared-tissue or live light-sheet volumes.

The workflow has one decision point: if the pretrained model already meets your acceptance criteria on held-out data, skip annotation and segment the dataset straight away. Otherwise, fine-tune it with human-in-the-loop annotation first.

Tools used (all in this repository unless noted):

| Tool | Used for |
| --- | --- |
| napari + the napari-cellposesam plugin (this fork: bfloat16 fix and progress bar) | Interactive segmentation, viewing, proofreading, quick single-image work |
| Cellpose GUI (`python -m cellpose`, part of cellpose) | Annotating training and test crops, human-in-the-loop training |
| `scripts/cellpose_pipeline.py` | Crops, training, evaluation, batch and distributed segmentation, quantification |
| `scripts/classify_cells.py` | Sorting segmented cells into cell types with a trained classifier |
| napari-skimage-regionprops, napari-clusters-plotter (optional napari plugins) | Interactive measurement and gating of cell types |

| `cellpose_pipeline.py` command | What it does | Main output |
| --- | --- | --- |
| `make-crops` | Cuts random YX, YZ and XZ training crops and splits off a test set | `train/` and `test/` folders of TIFFs |
| `train` | Fine-tunes Cellpose-SAM on GUI annotations (`_seg.npy`) | `train/models/<name>` + loss log |
| `evaluate` | Scores models against held-out annotations | `eval_summary.csv`, `eval_per_image.csv` |
| `segment` | Batch-segments a file or folder of 2D images or 3D stacks | `<name>_masks.tif` per image + `run_params.json` |
| `to-zarr` | Converts TIFF or HDF5 volumes to chunked zarr | `.zarr` folder |
| `segment-distributed` | Blockwise segmentation of larger-than-memory 3D volumes | Labels zarr + bounding boxes |
| `quantify` | Per-object measurements in physical units | One CSV per image + `summary.csv` |

```mermaid
flowchart LR
    A["Baseline check<br/>Step 1"] --> B["Crops + test labels<br/>Steps 2–3"] --> C["Evaluate<br/>Step 5"] --> D{"Meets<br/>criteria?"}
    D -- no --> E["Annotate, fine-tune<br/>Steps 3–4"] -- "retrain from built-in,<br/>re-score" --> C
    D -- yes --> F["Segment<br/>Step 6 (7 if huge)"] --> G["QC + proofread<br/>Step 8"] --> H["Quantify<br/>Step 9"] --> I["Classify cell types<br/>Step 10"]
```

The test set is built either way. Annotating training crops and fine-tuning happen only when Step 5 says the pretrained model falls short.

## Requirements and setup

| Resource | Minimum | Recommended |
| --- | --- | --- |
| GPU | NVIDIA with 8 GB VRAM (training at batch size 1), or Apple silicon | 12–24 GB VRAM for faster 3D work |
| System RAM | 8 GB | 16–32 GB for 3D stacks; 64 GB+ per worker for distributed runs |
| Disk | Raw data + about 2× for masks (zlib-compressed uint16/uint32) | Fast local SSD for zarr volumes |

Without a GPU everything still runs on the CPU, but only small images and crops are practical.

**Installation.** Full instructions for Apple-silicon macOS and Windows 11, including the GPU checks and known pitfalls, are in [`CELLPOSE_SAM_TOOLS.md`](CELLPOSE_SAM_TOOLS.md). In short, using a fresh Miniforge environment:

```bash
conda create -y -n cellpose-sam python=3.12 git
conda activate cellpose-sam
# Windows + NVIDIA only: first install CUDA PyTorch from pytorch.org (PyPI's Windows build is CPU-only)
python -m pip install "napari[all]" "git+https://github.com/<this-repo-owner>/napari-cellposesam.git" \
    scikit-learn pandas h5py hdf5plugin
python -m pip install "cellpose[gui]"                    # Cellpose GUI for annotation (Step 3)
python -m pip install "cellpose[distributed]" "zarr<3"   # only for Step 7
```

On Apple-silicon Macs, use the arm64 Miniforge installer. An Intel (x86_64) Anaconda running under Rosetta can only install PyTorch 2.2.2, which breaks with current NumPy.

The first segmentation downloads the Cellpose-SAM weights, about 1.2 GB, to `~/.cellpose/models`.

**Folder layout.** Keep raw data read-only. Every step writes to its own folder and records its parameters as JSON beside its output.

```
project/
  raw/          original images (read-only)
  crops/train/  training crops + _seg.npy annotations; models/ is created here
  crops/test/   held-out crops + _seg.npy annotations (never trained on)
  qc/           evaluate output
  seg/          <name>_masks.tif, run_params.json, segment_log.csv
  quant/        <name>_objects.csv, summary.csv
  examples/     napari Points CSVs, one per cell type (Step 10)
  classes/      classifier, per-cell classes, class maps, class_summary.csv (Step 10)
```

## Quick start: one 2D image in napari

Use this to try Cellpose-SAM on a single image before setting up a full project.

1. **Open** napari with the plugin: `conda activate cellpose-sam`, then `napari -w napari-cellposesam`. Drag your TIF into the window.
   - If the image is multichannel (C × Y × X), set **channel axis** in the widget to the C axis.
   - RGB images need no setting.
2. **Model:** leave **model type** at `cpsam_v2`.
3. **Diameter:** leave **diameter** at 30, which means no rescaling. Change it only if cells are outside roughly 7.5–120 px across: enter the typical cell diameter in pixels and the image is rescaled so cells are about 30 px.
4. **Run:** click **run segmentation**. The progress bar shows tiles done, seconds per tile, time remaining and elapsed time, then a timer while masks are computed.
5. **Check the results.** The plugin adds `<name>_cp_masks_000` (shown), plus `_cp_outlines_000`, `_cp_flows_000` and `_cp_cellprob_000` (hidden).
6. **Tune** the sliders, then click **recompute last masks with new cellprob**. This reuses the network output, so it takes seconds.
   - **cellprob_threshold** (default 0): lower it for more or larger cells, raise it to drop dim false positives.
   - **flow_threshold** (default 0.4): raise it to keep more oddly shaped masks.
   - **min size (px)**: removes small debris.
7. **Fix errors** on the masks layer with napari's label tools: paint (a new cell needs an unused label number), erase, fill.
8. **Save:** select the masks layer, choose **File → Save Selected Layers…**, and name it `<imagename>_masks.tif` in a `seg/` folder. Keep the original image in `raw/`.
9. **Measure:** `python scripts/cellpose_pipeline.py quantify --masks seg/ --images raw/ --voxel-size <Y µm> <X µm> --out quant/`.

**Image size matters more than file size.** The network processes the image in 256 × 256 px tiles, and for a 2D image cellpose holds all tiles in memory at once. A crop of a few thousand pixels per side is fine. A whole slide-scanner image, for example 40,000 × 60,000 px, needs well over 100 GB of RAM and will stall. Crop large slides into regions first. The pipeline script's `segment` command prints the tile count and a memory estimate before it starts.

## Step 1 — Baseline check of the pretrained model

Run the built-in model on 3–5 representative images or volumes before annotating anything. Cellpose-SAM was trained to ignore channel order and object size and to tolerate noise, blur and undersampling, so it often works without fine-tuning.

1. Pick images that span the dataset: the brightest and dimmest, the densest and sparsest regions, and every stain or condition.
2. Segment them with the default model. For 2D images, leave out `--do-3d` and `--anisotropy`:

   ```bash
   python scripts/cellpose_pipeline.py segment --input raw/baseline_subset --out seg_baseline \
       --model cpsam_v2 --do-3d --anisotropy 4.0
   ```

3. Open each image with its `_masks.tif` in napari (load the masks as a Labels layer). For volumes, check all three orthogonal views, not only XY.
4. Note systematic failures: merged neighbours, split cells, missed dim cells, false positives in background or autofluorescent structures, ring artifacts in Z.

**Decision rule.** The visual check only tells you whether the model is worth measuring. The decision itself is made in Step 5, on held-out annotations:

- **No systematic failures:** still build a small test set (Steps 2–3, test crops only) and run Step 5 on `cpsam_v2`. If it meets your acceptance criteria, go straight to Step 6.
- **Systematic failures, or Step 5 misses the criteria:** fine-tune (Steps 2–5).

Set `--anisotropy` to the Z step divided by the XY pixel size. For example, a 4 µm Z step with 1 µm XY pixels gives 4.0.

## Step 2 — Build training and test sets

Annotate 2D crops, not whole volumes. For 3D data the cellpose documentation recommends random, well-separated XY, YZ and XZ slices, because 3D mode predicts flows on all three orientations and averages them.

```bash
python scripts/cellpose_pipeline.py make-crops --input raw/ --out crops --anisotropy 4.0 \
    --n-per-plane 4 --crop-size 256 --test-fraction 0.2 --split-by volume
```

| Option | Default | When to change it |
| --- | --- | --- |
| `--anisotropy` | 1.0 | Always set it for 3D (Z step / XY pixel). YZ and XZ crops are upsampled in Z so cells look as they do in 3D mode. |
| `--crop-size` | 256 px | Larger crops give more context per file but take longer to annotate; 256 matches the model's tile size. |
| `--n-per-plane` | 4 | Crops per orientation per image. Raise it when you have few images. |
| `--min-foreground` | 0.05 | Rejects crops with less than 5% of pixels above an Otsu threshold, so you don't annotate empty background. Set 0 to keep all. |
| `--split-by` | crop | `volume` holds out whole samples. Use it with 5 or more images; it tests generalisation to unseen samples. |
| `--channel-axis`, `--channels` | none | Multichannel data. Cellpose uses at most 3 channels, in any order. |

`crops_manifest.csv` records the source, orientation and position of every crop, so each annotation can be traced back to the raw data.

**How much to annotate:** the [Cellpose 2.0 study](https://www.nature.com/articles/s41592-022-01663-4) reached expert-level models from about 100–200 annotated cells with human-in-the-loop training. Start there, and add crops from conditions where the model still fails. Draw test crops from every condition, enough that no single crop dominates the score.

## Step 3 — Annotation and human-in-the-loop training

Annotate the test crops first. Then grow the training set by correcting model output in the Cellpose GUI. Start it with `python -m cellpose`; crops are 2D, so the 2D GUI is the right one. Then drag a crop in.

| Action | Control |
| --- | --- |
| Draw a mask | Right-click, move the mouse without holding the button, return to the red circle |
| Delete a mask | Ctrl+left-click (Cmd on Mac) |
| Merge the last two masks | Alt+left-click |
| Undo | Ctrl+Z |
| Save `_seg.npy` | Ctrl+S |
| Train a model | Ctrl+T |
| Next / previous image | Right / left arrow |
| Masks on/off, outlines on/off | X, Z |

**Annotation rules** (agree on these before anyone starts):

- **Label every object** in a crop, including dim cells and cells cut by the crop edge. Unlabelled pixels are learned as background.
- **Draw each 2D mask as one stroke.** Multiple strokes on one plane break the flow fields used for training.
- **Masks can't overlap:** a new mask is cropped where it meets an existing one.
- **Write down the boundary convention** (membrane or nucleus edge, how to split touching cells) and keep it fixed.
- **Save before moving on.** The GUI autosaves after each drawn mask but not after running a model, so press Ctrl+S first.

**Test crops:** annotate them before fine-tuning, and never train on them.
- Labelling from scratch is unbiased but slow. Correcting baseline output is faster, but it nudges the labels toward the baseline and flatters it in Step 5.
- For an annotator-agreement reference, have a second person label the same test crops independently.

**Training crops: the loop.**

1. Run the built-in model on a crop and fix every error.
2. Press Ctrl+S, then Ctrl+T. Start from a built-in model (`cpsam_v2` or `cpsam`) and give the new model a name.
3. The new model trains on every labelled image in the folder, then runs on the next crop. Correct it and repeat.
4. Stop when a crop needs only a few corrections and the remaining errors are ambiguous cases. Then run the final training (Step 4).

Always retrain from the built-in model, never from your previous custom model, because retraining a custom model over-weights the images it saw first. Keep all training crops in one folder so every retrain uses all of them.

## Step 4 — Final model training

Train the production model from the script so the run is logged and repeatable. The defaults are the fine-tuning settings the cellpose documentation recommends for Cellpose-SAM.

```bash
python scripts/cellpose_pipeline.py train --train-dir crops/train --test-dir crops/test \
    --model-name my_cells_v1 --n-epochs 100 --learning-rate 1e-5 --weight-decay 0.1 --batch-size 1
```

| Setting | Value | Note |
| --- | --- | --- |
| Base model | `cpsam_v2` | Always a built-in model |
| Epochs | 100 | Documentation default |
| Learning rate | 1e-5 | Documentation default |
| Weight decay | 0.1 | Documentation default |
| Batch size | 1 | Fits 8–12 GB GPUs |
| Labels | `_seg.npy` from the GUI | Use `--mask-filter _masks` for TIFF label images |

Outputs go to `crops/train/models/`:

- `my_cells_v1`: the model. Pass its path to `--model` in later steps.
- `my_cells_v1_losses.csv`: training and validation loss per epoch.
- `my_cells_v1_training.json`: the image list, ROI count, every setting and the software versions.

The script skips unlabelled images and names them in the log. It warns when the training set has fewer than 100 ROIs.

- **Never overwrite a model.** Bump the version (`_v2`, `_v3`) and record which model produced which results.
- **Don't tune on the validation loss.** `--test-dir` only reports it; choosing epochs or settings by watching it leaks the test set into training. To tune, hold out a separate validation folder.

## Step 5 — Evaluate on the held-out test set

Accept a model only if it beats the baseline on the held-out test crops and meets criteria you wrote down before looking at the results. Score the baseline and the fine-tuned model in one run:

```bash
python scripts/cellpose_pipeline.py evaluate --test-dir crops/test \
    --models cpsam_v2 crops/train/models/my_cells_v1 --out qc --save-preds
```

To score a second annotator's labels for the same crops, pass their folder instead of a model, e.g. `--models cpsam_v2 my_model annotator2/`. That gives the annotator-agreement reference that the Cellpose-SAM paper uses as a realistic performance target.

| Metric (`eval_summary.csv`) | Definition | Read it as |
| --- | --- | --- |
| `mean_AP@0.5`, `@0.75`, `@0.9` | TP / (TP + FP + FN) per image at that IoU, averaged | Overall quality; 0.75 and 0.9 reward accurate boundaries |
| `precision@0.5` | TP / (TP + FP), pooled | Low = false positives |
| `recall@0.5` | TP / (TP + FN), pooled | Low = missed cells |
| `errors_per_true@0.5` | (FP + FN) / true objects | Errors per real cell; compare with the annotator row |

**Acceptance criteria** (fill in before evaluating):

- [ ] Fine-tuned model beats `cpsam_v2` on `mean_AP@0.5`.
- [ ] `errors_per_true@0.5` is at or below the second annotator's, or at or below a target written here: ____.
- [ ] No condition in `eval_per_image.csv` does markedly worse than the rest.
- [ ] A visual check of `qc/pred_<model>/` shows no systematic error type.

**If it fails:**

1. Sort `eval_per_image.csv` by AP to find the worst crops.
2. Add training crops from the same conditions and correct them.
3. Retrain from the built-in model (Steps 3–4).

These scores come from 2D crops; 3D assembly is checked in Step 8.

## Step 6 — Batch segmentation

Tune settings on one or two images, freeze them, then run the whole dataset with the same model and settings. If a setting changes partway through, rerun every image.

```bash
python scripts/cellpose_pipeline.py segment --input raw/ --out seg/ \
    --model crops/train/models/my_cells_v1 --do-3d --anisotropy 4.0 --min-size 100
```

To freeze settings, put them in a JSON or YAML file and pass `--config seg_params.json`. The keys are the option names, e.g. `{"model": "crops/train/models/my_cells_v1", "do_3d": true, "anisotropy": 4.0, "min_size": 100}`. Flags on the command line override the file.

**Progress and logs:**

- For each image you see a progress bar with tiles done, seconds per tile and time remaining, then a timer while masks are computed. Add `--no-progress` when logging to a file.
- 2D images first get a memory check that warns if the image is too large for the machine.
- The run is resumable: images that already have masks are skipped unless you pass `--overwrite`.
- A failed file is logged and the run continues.
- `segment_log.csv` lists file, shape, object count, seconds and status. `run_params.json` records every setting and software version.
- Masks are zlib-compressed uint16 TIFFs, or uint32 above 65,534 objects.

| Option | Default | Use |
| --- | --- | --- |
| `--do-3d` | off | Flows on YX, ZY and ZX slices are averaged, then masks are built in 3D. The standard mode for volumes. |
| `--anisotropy` | none | Z step / XY pixel. |
| `--min-size` | 15 | Removes small objects (pixels or voxels). The main false-positive filter in 3D, which ignores the flow threshold. |
| `--flow3d-smooth` | 0 | Smooths 3D flows; use it for fragmented cells or ring artifacts. One value, or Z Y X (e.g. `2 0 0`). |
| `--stitch-threshold` | 0 | Alternative to `--do-3d`: segment each plane in 2D and link masks with IoU ≥ threshold. |
| `--cellprob-threshold` | 0.0 | Lower (e.g. −1) to catch dim cells; raise it to be stricter. |
| `--tile-norm` | off | Normalises intensity in tiles (e.g. 128 px). Helps with uneven illumination, and makes full images look more like the individually normalised training crops. |
| `--norm-percentile` | 1 99 | Intensity percentiles mapped to 0 and 1. |
| `--diameter` | none | Optional; Cellpose-SAM is size-invariant. Setting it rescales the image so cells are about 30 px. |
| `--batch-size` | 8 | Tiles per GPU batch. Lower it if the GPU runs out of memory. |

## Step 7 — Larger-than-memory 3D volumes

Whole organs and other volumes that don't fit in RAM are segmented in overlapping blocks with cellpose's distributed module, then stitched into one label volume. The input must be a single-channel ZYX zarr array. This step is for 3D volumes only; crop large 2D slides instead.

1. **Convert to zarr.** HDF5 and TIFF are copied chunk by chunk, so the volume never has to fit in memory. Run the first command without `--h5-dataset` to list the datasets in the file:

   ```bash
   python scripts/cellpose_pipeline.py to-zarr --input raw/sample01.h5
   python scripts/cellpose_pipeline.py to-zarr --input raw/sample01.h5 --h5-dataset <path> \
       --out zarr/sample01.zarr --chunks 256 256 256
   ```

2. **Test one block** first; it saves the central block's image and masks as TIFFs to inspect:

   ```bash
   python scripts/cellpose_pipeline.py segment-distributed --input zarr/sample01.zarr \
       --out seg/sample01_labels.zarr --model crops/train/models/my_cells_v1 \
       --anisotropy 4.0 --min-size 100 --test-block
   ```

3. **Run the whole volume.** Use one worker per GPU. An optional foreground mask (TIFF or zarr, any resolution, same field of view) skips blocks with no tissue:

   ```bash
   python scripts/cellpose_pipeline.py segment-distributed --input zarr/sample01.zarr \
       --out seg/sample01_labels.zarr --model crops/train/models/my_cells_v1 \
       --anisotropy 4.0 --min-size 100 --mask zarr/sample01_tissue_mask.tif \
       --n-workers 1 --ncpus 8 --memory-limit 64GB
   ```

Outputs are the stitched labels zarr, `bounding_boxes.csv` and `distributed_params.json`.

- **Block overlap** is 2 × `--diameter`. The default 30 gives 60 voxels of overlap; raise it if objects are larger than about 50 voxels.
- **`--blocksize`** defaults to 256³. Smaller blocks use less GPU memory.
- **Clusters:** LSF is supported through `--cluster-kwargs` (JSON). SLURM is not built in.
- **cellpose 4.2.1 needs zarr 2** for this module (`pip install "zarr<3"`). Its block merging also fails when only one block needs processing. The script checks for both and says what to do.
- **If a run stalls,** check the `dask_worker_logs_<timestamp>` folder first.

## Step 8 — QC and proofreading

Check every run three ways before quantifying:

1. **Logs.** In `segment_log.csv`, any status other than `ok` means that file must be fixed and rerun. Compare object counts across comparable samples; outliers are the first to inspect.
2. **Visual review.** Open each image, or a random 10% plus every count outlier, in napari with its masks. Check for merges, splits, Z fragmentation and false positives. After distributed runs, also look along block boundaries.
3. **Spot-check score.** For every new batch of data, cut 2–3 crops from unseen images (`make-crops --test-fraction 1.0`), annotate them, and run `evaluate` with the production model. A drop against the Step 5 scores means the data has drifted; add those crops to training and retrain.

**Proofreading:**

- **2D images and small stacks:** run `segment` with `--save-seg` on a working copy to write `<image>_seg.npy` beside each image. Fix the masks in the Cellpose GUI and press Ctrl+S.
- **Large volumes:** edit the masks in napari and save them as a new, versioned `_masks.tif`. Never overwrite the original output.
- **Reuse corrections:** corrected crops are good training data for the next model version.

**QC log** (one row per image):

| Image | Model | Reviewer | Date | Result | Notes |
| --- | --- | --- | --- | --- | --- |
| | | | | Pass / fix / rerun | |

## Step 9 — Quantification

`quantify` measures every object in physical units. It works block by block, so the same command handles TIFF masks and very large label zarrs. Its counts, centroids, bounding boxes and intensities matched scikit-image `regionprops` exactly in testing.

```bash
# masks from Step 6, intensities from the raw images
python scripts/cellpose_pipeline.py quantify --masks seg/ --images raw/ --voxel-size 4.0 0.65 0.65 \
    --out quant/ --exclude-border --min-volume 50

# labels from Step 7, one zarr per intensity channel
python scripts/cellpose_pipeline.py quantify --labels-zarr seg/sample01_labels.zarr \
    --intensity-zarr zarr/sample01_c0.zarr zarr/sample01_c1.zarr --voxel-size 4.0 0.65 0.65 --out quant/
```

`--voxel-size` is in µm, ordered Z Y X (Y X for 2D). Take it from the acquisition metadata. For multichannel or RGB 2D images, add `--channel-axis` (`-1` for RGB).

| Column (`<name>_objects.csv`) | Meaning |
| --- | --- |
| `label` | Object ID in the mask |
| `n_voxels`, `volume_um3` (2D: `n_pixels`, `area_um2`) | Size |
| `eq_diameter_um` | Diameter of a sphere (circle) of the same volume (area) |
| `centroid_*_px`, `centroid_*_um` | Centre of mass |
| `bbox_*0`, `bbox_*1` | Bounding box (end exclusive) |
| `touches_border` | Object touches the image edge, so it is probably truncated |
| `mean_<channel>`, `max_<channel>` | Raw intensity inside the mask |

`summary.csv` has one row per image, with:
- total objects, objects touching the border, and objects kept after filters
- median and mean size of the kept objects
- imaged area or volume, and objects per mm² (mm³)

Notes:

- **Filters:** `--exclude-border` and `--min-volume` filter the per-object table and the size statistics. Counts and density always use all objects.
- **Density** is per imaged area or volume, background included. Divide by a tissue or region mask for per-tissue density.
- **Intensities** are raw values with no background subtraction.
- **Per-region counts:** for atlas-registered data, map the centroids into atlas space with your registration tool (e.g. BrainGlobe).

## Step 10 — Classify cells into groups

Segment all cell types together with one model, then assign each mask to a group from its measurements. This keeps segmentation consistent, avoids double-counting, and quantifies every group the same way. Train separate Cellpose models per cell type only if the types look so different that one model can't segment them all.

**Before classifying,** check that every type is segmented well. Long, thin or branched objects (hyphae, neurites) are where segmentation most often fails. A classifier can't recover cells that were never segmented, so fine-tune first (Steps 2–5) with annotated examples of any type that is missed or fragmented.

Choose a method by how clearly the groups separate:

| Method | Best when | Effort |
| --- | --- | --- |
| A. Rules on measurements | Groups differ clearly in one or two properties | Lowest; easiest to report |
| B. Interactive gating in napari | You need to find which properties separate the groups | Low; manual, per image |
| C. Trained classifier (`scripts/classify_cells.py`) | Many images, or groups that overlap in every single property | Moderate; most consistent |

A common sequence is to explore with B, then use A if one or two properties separate the groups cleanly, and C otherwise.

### A. Rules on measurements

Write each group as thresholds on the measurement table. For example, on the output of `quantify`:

```python
import pandas as pd

t = pd.read_csv("quant/sample01_objects.csv")
t["group"] = "other"
t.loc[(t.area_um2 < 40) & (t.mean_ch1 > 500), "group"] = "small_bright"
t.loc[t.area_um2 >= 40, "group"] = "large"
print(t.groupby("group").agg(count=("label", "size"), median_area_um2=("area_um2", "median")))
```

`quantify` measures size and intensity. For shape (circularity, aspect ratio, solidity, eccentricity), use the tables from method B or C. The `<name>_classes.csv` files from `classify_cells.py` contain every feature, and rules can be applied to them the same way.

### B. Interactive gating in napari

This works like gating in flow cytometry. Install the two plugins once:

```bash
python -m pip install napari-skimage-regionprops napari-clusters-plotter
```

1. Segment the image, or open the image and its `_masks.tif`, and select the masks layer.
2. **Tools → Measurement tables → Regionprops:** choose size, shape (perimeter, eccentricity, solidity) and intensity. A per-cell table is attached to the masks layer.
   - To separate groups by colour in brightfield RGB images, right-click the image layer and choose **Split RGB**, then measure against the channel that separates them.
3. **Plugins → napari-clusters-plotter → Plotter widget:** plot two features, e.g. area against solidity, and draw a loop around each cluster. Hold Shift to add another group. Cells are colour-coded on the image as you draw, so you can check that each gate captures one cell type.
4. If no pair of features separates the groups, use the **Dimensionality Reduction Widget** (UMAP) to combine all features, then gate on that plot. **Clustering Widget** (e.g. k-means) offers automatic grouping as a starting point.
5. Each gate adds a cluster column to the masks layer's table. To save it, open napari's console (the `>_` button below the layer list) and run, with your layer's name:

   ```python
   viewer.layers["sample01_cp_masks_000"].features.to_csv("sample01_gated.csv", index=False)
   ```

Gates are drawn per image. For a dataset, write the gates down as rules (method A), or switch to method C.

### C. Trained classifier for whole datasets

`scripts/classify_cells.py` learns the groups from example cells that you mark, then classifies every cell in every image. It measures:
- **size:** area, axis lengths
- **shape:** circularity, aspect ratio, solidity, eccentricity, extent
- **intensity:** mean, min, max and standard deviation per channel, so colour counts in RGB images

The classifier is a random forest (scikit-learn).

**1. Mark examples in napari.** Open one representative image and its masks. For each group:

1. Click the new-points-layer button above the layer list and rename the new layer to the group name, e.g. `round_cells`.
2. Choose the add-points tool and click inside 20–50 typical cells of that group. Spread the clicks across the image and include borderline examples you are sure about.
3. With that layer selected, choose **File → Save Selected Layers…** and save it as `examples/round_cells.csv`. The file name becomes the group name.

Points that land on background are ignored, with a warning. If napari shows the image in µm (the image layer has a physical scale), add `--points-scale <pixel size>` when training.

**2. Train**, and classify the example image:

```bash
python scripts/classify_cells.py train --image raw/sample01.tif --masks seg/sample01_masks.tif \
    --examples examples/ --out classes/ --pixel-size 0.65
```

The log reports the examples per group and an **out-of-bag accuracy**: each tree of the forest is tested on the examples it didn't see, so this estimates accuracy on new cells.
- **Aim for at least 0.9.** If it's lower, add examples, especially of the cells that get confused (check `classes/sample01_classes.csv` and the class map).
- **`feature_importance.csv`** shows which measurements separate the groups.

**3. Check the result.** Open `classes/sample01_class_map.tif` in napari as a Labels layer over the image:
- **Values:** 0 is background, and 1, 2, … are the groups in alphabetical order; `class_summary.csv` lists the value of each group.
- **Uncertain cells:** `<name>_classes.csv` has every cell's group, its `probability`, the probability of each group, and all measurements. Cells with low probability are the uncertain ones.

**4. Apply to the whole dataset**, with the same `--pixel-size` as in training:

```bash
python scripts/classify_cells.py apply --model classes/cell_classifier.joblib \
    --images raw/ --masks seg/ --out classes/ --pixel-size 0.65
```

Masks are matched to images by name (`<name>_masks.tif` ↔ `<name>.tif`). The outputs are:
- one `<name>_classes.csv` and `<name>_class_map.tif` per image
- `class_summary.csv`, with the count, fraction and median size of each group in each image

**Rules for a reliable classifier:**

- **Representative examples:** mark them on images that represent the dataset. If staining or imaging varies between batches, add examples from several images. Mark each image's points in its own folder and train on the image with the most variety, or merge the training tables.
- **Consistent conditions:** keep the pixel size, channel order and imaging settings the same between training and application. Intensity features assume the same exposure and gain.
- **Validate:** hold back a few dozen hand-labelled cells per group from a different image and check them against the classifier's output. Report this accuracy alongside your counts.
- **Version the classifier:** keep `cell_classifier.joblib`, `training_examples.csv` and the example CSVs with the results, and version them like the segmentation model (`_v1`, `_v2`).

## Troubleshooting

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| Run never finishes on a large 2D image | Image too large to hold in memory | Crop into regions; `segment` prints a memory estimate first |
| Cells fragmented along Z, or ring artifacts | 3D flows disagree between orientations | Raise `--flow3d-smooth` (e.g. `2 0 0`); add YZ/XZ crops to training |
| Neighbouring cells merged | Too few touching-cell examples; wrong anisotropy | Check `--anisotropy`; annotate crowded crops and retrain |
| Dim cells missed | Threshold too strict; uneven brightness | Lower `--cellprob-threshold`; add `--tile-norm 128`; add dim examples |
| False positives in background | Debris, autofluorescence | Raise `--min-size` and `--cellprob-threshold`; use `--mask` in Step 7 |
| Good on crops, worse on full images | Different normalisation | `--tile-norm 128` or `--norm-percentile` |
| Cut or duplicated cells at block edges | Block overlap smaller than objects | Raise `--diameter` in Step 7 |
| GPU out of memory | Batch or block too large | Lower `--batch-size`; smaller `--blocksize` |
| "model … is neither a file nor a known model" | Typo in the model name or path | Fix it (plain cellpose silently uses the default model instead) |
| "no labelled training images" | Labels not beside images, or wrong `--mask-filter` | Keep `_seg.npy` next to each crop; `--mask-filter _masks` for TIFF labels |
| `classify_cells.py`: most points "not on a cell" | Points saved in µm, not pixels | Add `--points-scale <pixel size>` |
| Classifier accuracy below 0.9 | Too few or unrepresentative examples, or groups not separable by these features | Add examples, especially borderline ones; check that segmentation is correct for each type |
| Install, GPU or plugin errors | See the known-issues table | [`CELLPOSE_SAM_TOOLS.md`](CELLPOSE_SAM_TOOLS.md) |

## Record keeping

Keep these with the dataset; together they reproduce every number:

- [ ] Segmentation model, `<model>_training.json` and `<model>_losses.csv`
- [ ] `crops_manifest.csv` and the annotated `crops/` folders
- [ ] `qc/eval_summary.csv` and `qc/eval_per_image.csv`
- [ ] `seg/run_params.json` and `seg/segment_log.csv` (or `distributed_params.json`)
- [ ] `quant/quantify_params.json`, the per-object CSVs and `summary.csv`
- [ ] `examples/`, `classes/cell_classifier.joblib`, `training_examples.csv`, `feature_importance.csv`, `class_summary.csv` and your classifier validation result
- [ ] The QC log from Step 8

Every JSON file written by `cellpose_pipeline.py` records the cellpose, torch and Python versions and the GPU used.

## Citations

- **The model:** cite the [Cellpose-SAM paper](https://www.biorxiv.org/content/10.1101/2025.04.28.651001v1) (Pachitariu, Rariden & Stringer, 2025, bioRxiv).
- **Human-in-the-loop training:** if you used it, also cite the [Cellpose 2.0 paper](https://www.nature.com/articles/s41592-022-01663-4) (Pachitariu & Stringer, 2022, *Nature Methods*).
- **Classification:** for method B, cite [napari-clusters-plotter](https://github.com/BiAPoL/napari-clusters-plotter). For method C, cite [scikit-learn](https://scikit-learn.org/) (Pedregosa et al., 2011, *JMLR*) and [scikit-image](https://scikit-image.org/) (van der Walt et al., 2014, *PeerJ*).

Cellpose models are trained on CC-BY-NC-licensed data; check that your use complies.

## Sources

- [Cellpose-SAM preprint](https://www.biorxiv.org/content/10.1101/2025.04.28.651001v1.full.pdf)
- [MouseLand/cellpose on GitHub](https://github.com/MouseLand/cellpose)
- Cellpose documentation: [GUI](https://cellpose.readthedocs.io/en/latest/gui.html), [Training](https://cellpose.readthedocs.io/en/latest/train.html), [3D segmentation](https://cellpose.readthedocs.io/en/latest/do3d.html), [Big data](https://cellpose.readthedocs.io/en/latest/distributed.html), [Outputs](https://cellpose.readthedocs.io/en/latest/outputs.html)
- [napari-cellposesam (upstream plugin)](https://github.com/DBI-INFRA/napari-cellposesam)
- [napari-clusters-plotter documentation](https://biapol.github.io/napari-clusters-plotter/usage/overview.html)
- [Object classification, dimensionality reduction and clustering practical (light-sheet image analysis workshop 2026)](https://bruvellu.github.io/light-sheet-image-analysis-workshop-2026/practicals/practical_object_classification/)
- [Cellpose 2.0 paper](https://pmc.ncbi.nlm.nih.gov/articles/9718665)
