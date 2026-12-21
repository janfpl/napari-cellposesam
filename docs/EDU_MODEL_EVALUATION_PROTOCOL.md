# EdU nuclei: protocol for evaluating Cellpose-SAM and µSAM2

December 20, 2026, revised December 21 · Draft for review · Phase 4a of [INTEGRATION_PLAN.md](INTEGRATION_PLAN.md)

Nothing here has been run on the EdU stack yet. Commands use cellpose 4.2.1.1, micro_sam 2.0.2 and the scripts in this repository's `scripts/` folder. The four helpers a first pass needs (H1–H4, listed at the end) are written and tested on synthetic volumes. H3 has not yet run real µSAM2 inference, which needs a GPU. H5 (fine-tuning only) and H6 (optional) are not written yet.

Throughout, **L0** means full resolution (`Data`) and **L2** the 2× pyramid level (`Data_2_2_2`).

## What one annotated test set answers

You annotate a set of 3D test blocks once, on raw data. That ground truth then settles four questions:

1. **Which model:** Cellpose-SAM (`cpsam_v2`, and the original `cpsam`) or µSAM2 (`hvit_t/b/l_cells`, in AIS and APG modes).
2. **At which resolution:** L0 or L2. L2 is 8× cheaper.
3. **Whether fine-tuning is needed:** only if no configuration meets acceptance criteria you set in advance.
4. **What production needs:** settings, GPU memory and runtime per node type, all stored in a model card.

Deconvolution waits until the pipeline works. The same ground truth can test it then (see "Later: deconvolution" near the end).

Rough effort:

- **Setup:** 1 day.
- **Annotation:** 1.5–2 days for 350–450 nuclei.
- **Model runs:** one night on one GPU.
- **Scoring and review:** half a day.
- **Blind repeat:** 1–2 h, two weeks later.
- **Fine-tuning, only if needed:** 3–5 days more.

## 1. What exists and what is missing

| Step | Existing tool | Gap, and the helper for it |
| --- | --- | --- |
| Tissue and spot masks | `cellpose_pipeline.py make-mask` reads `.lux.h5` and picks a pyramid level. `--spots` marks bright objects. | – |
| Place and cut test blocks at L0 and L2 | napari-luxendo exports crops at full resolution only, and regenerates the pyramid levels | **H1**, `eval_blocks.py` (written): place blocks by density, cut padded blocks from any stored level, and compute the fixed normalization |
| Open a block for annotation | napari (no voxel size for TIFF blocks) | **H6** (optional, not written): open a block with the right scale, contrast and layers |
| Annotate 3D blocks | napari-nninteractive; `micro_sam annotator segmentation` (3D prompts) | – |
| Cellpose-SAM on blocks | `cellpose_pipeline.py segment` (`--do-3d`, `--stitch-threshold`, `--anisotropy`); `segment-spots` (whole volume, fixed `--norm-range`) | **H2** (written): `segment` and `evaluate` had no fixed normalization. Both now take `--norm-range LOW HIGH`, as `segment-spots` does |
| µSAM2 on blocks | `micro_sam inference segmentation` (AIS or APG, 3D, tiling, threshold pass-through) | **H3**, `run_musam2_blocks.py` (written): the command line cannot pass fixed `norm_bounds` (the Python API can) and does not log GPU memory |
| Score 3D blocks | `cellpose.metrics.average_precision` works in 3D, but `cellpose_pipeline.py evaluate` only loads 2D images: `load_labelled` requires label shape = image shape[:2] | **H4**, `score_blocks.py` (written): 3D block scorer |
| Fine-tune Cellpose-SAM | `cellpose_pipeline.py train` (2D images with `_masks` labels) | **H5** (not written): cut 2D training planes from annotated 3D blocks |
| Fine-tune µSAM2 | `micro_sam train` (3D patches, `--mode automatic`) | – |
| Production run | CellposeAgent: `plan.py --norm auto`; the worker uses `do_3D=True` and a fixed `lowhigh` | µSAM2 worker (plan Phase 4b). For scoring, `eval_blocks.py cut-labels` (written) cuts the test blocks out of whole-volume labels |

## 2. Set up

### 2.1 Environments

- **`cellpose-sam`** (exists): cellpose 4.2.1.1 and napari-cellposesam.
- **`musam2`** (new): micro_sam 2.0.2 only. Keep it out of the Cellpose environment. µSAM2 pins `napari>=0.7.1,<0.11`, `sam2==1.1.0` and `segment-anything-py`, while Cellpose imports `segment_anything`, so the two may clash.
- **Annotation:** napari-nninteractive in its own environment. Its weights are licensed CC BY-NC-SA 4.0 (non-commercial; see plan Q16). The fallback is the µSAM2 annotator in `musam2`.
- **CUDA:** on the RTX 5070 nodes, every environment needs a CUDA 12.8 build of torch.
- **Weights:** download every model before the first timed run, so no run includes a download.
  - µSAM2: set `MICROSAM_CACHEDIR` to a local folder, then run each model once on one small block.
  - Cellpose: weights go to `%USERPROFILE%\.cellpose` on first use.
- **Versions:** save `pip freeze` for each environment in `edu_eval/env/`.

### 2.2 One GPU for the comparison

- Run every comparison on the same card, the RTX 4000 Ada (20 GB). Runtimes are then comparable, and no model fails for lack of memory.
- Check the winner on the 8 GB and 12 GB cards afterwards (step 10).
- During each run, log GPU memory:

```bash
nvidia-smi --query-gpu=timestamp,memory.used --format=csv -l 1 > edu_eval/runs/<config>_gpu.csv
```

### 2.3 Folder layout

```text
edu_eval/
  PREREGISTRATION.md                acceptance criteria and decision rules, written before scoring
  blocks.csv                        id, role (test/tune/train), stratum, density, L0 origin and size,
                                    tissue and spot fractions, seed, sample, minutes
  blocks_qc.png                     the blocks outlined on projections of the tissue and spot masks
  norm.json                         fixed low/high per sample
  mask/                             tissue and spot masks
  images/<L0|L2>/B01.tif            padded blocks (block + margin), ImageJ TIFFs with the voxel size
  images/<L0|L2>/B01.json           where the block lies inside the padded TIFF; level, voxel size
  annotate/B01.tif                  the bare L0 block (no margin), for annotation
  cut_report.json                   whether each stored coarser level lines up with L0
  gt_v1/B01_masks.tif               ground truth, L0, block only (no margin); frozen
  gt_v1/B01_census.csv              one point per nucleus you are sure of
  gt_v1/B01_uncertain.csv           one point per object you could not decide
  gt_repeat/                        blind re-annotation of 3 blocks
  preds/<config>/<L0|L2>/           B01_masks.tif per block, with run_params.json and segment_log.csv
  runs/                             configs.json, GPU logs
  scores/                           scorer output
```

### 2.4 Write the rules down first

Before you look at any model output on a test block, copy the criteria and rules from step 9 into `PREREGISTRATION.md`, and set the numbers you need. Changing them after seeing results makes the comparison meaningless.

## 3. Choose the levels to test

Segmentation time grows with the number of voxels. The coarsest level that keeps accuracy is therefore the one to use in production.

Take the EdU stack from the deconvolution report as the worked example: `Cam_right_00000.lux.h5`, voxel size 1.0008 × 0.325 × 0.325 µm. In that report, Cellpose masks had a median diameter of 6.3 µm in xy. Their z extent was 12 µm on raw data and 9–10 µm after deconvolution.

| Level | Voxel z × y × x (µm) | Nucleus across, xy | Nucleus height, z | Voxels vs L0 |
| --- | --- | --- | --- | --- |
| L0 `Data` | 1.0 × 0.325 × 0.325 | ~19 px | ~12 planes | 1 |
| L2 `Data_2_2_2` | 2.0 × 0.65 × 0.65 | ~10 px | ~6 planes | 1/8 |
| `Data_4_4_4` | 4.0 × 1.3 × 1.3 | ~5 px | ~3 planes | 1/64 |

- **Test L0 and L2.** At ~5 px across, `Data_4_4_4` is too coarse for masks.
- **Anisotropy:** z step ÷ xy pixel is 3.08 at every level, because the pyramid halves all three axes.
- **Why the level matters:**
  - Speeds measured so far:
    - CellposeAgent's planner uses 11.6 µs per voxel on an RTX 3070 for large blocks (17.2 µs for small ones).
    - The report's Cellpose 3D run took 353 s for 100 × 512 × 512 voxels, about 13.5 µs per voxel.
  - At those speeds, a 350 GB channel takes roughly 550–650 GPU-hours at L0 and 70–80 at L2, before tissue masking.
- **Other samples:** measure 20 nuclei in napari first (xy diameter, and z extent in a side view) and redo the table.

## 4. Select and cut the blocks

### 4.1 Masks for choosing blocks (no model involved)

```bash
python scripts/cellpose_pipeline.py make-mask --input Cam_right_00000.lux.h5 --out edu_eval/mask/tissue.tif
python scripts/cellpose_pipeline.py make-mask --input Cam_right_00000.lux.h5 --out edu_eval/mask/spots.tif --spots 700 900 1200
```

Use the `--spots` threshold whose mask marks nuclei but not background. In this stack, tissue background is about 460 counts and nuclei about 2100 (dim ones about 1400), so 900 is a reasonable start. With several thresholds, `make-mask` writes one mask and QC image per threshold (`spots_700.tif`, `spots_900.tif`, `spots_1200.tif`). The fraction of spot voxels around a point then serves as a density map that involves no model.

### 4.2 Strata and numbers

Each block is 64 × 512 × 512 voxels at L0 (64 × 166 × 166 µm), which is 32 × 256 × 256 at L2. Origins are multiples of 8, so blocks line up on L2 and on coarser levels.

| Role | Blocks | How chosen |
| --- | --- | --- |
| Test: dense | 3 | Random, inside tissue, top third of spot density |
| Test: medium | 3 | Middle third |
| Test: sparse | 3 | Bottom third, at least one nucleus visible |
| Test: hard | 3 | One each: tissue surface; the dimmest deep region; an artefact (stripes, vessel, debris). Placed by hand |
| Test: empty tissue | 2 | Inside tissue with no EdU+ nucleus visible; measures false positives |
| Tuning | 3 | Separate places. Make the report's 100-plane test slab (z 536–636, y 768–1280, x 304–816) one of them. You've already seen Cellpose results there, so it can't be a test block, but its 61 Cellpose-found nuclei make it a good dry-run block. |
| Training (step 11 only) | 8–12 | Chosen later, never overlapping test or tuning blocks |

- **Count targets:** at least 300 annotated nuclei in the test blocks, and at least 50 in each density stratum. Use the spot mask to preview counts, and add a block to any stratum that falls short.
- **Placement:** `eval_blocks.py place` makes a seeded random draw for the dense, medium, sparse and empty strata and the tuning blocks, and records the seed in `blocks.csv`. Strata are thirds of the spot fraction among tissue blocks that have spots; tissue blocks without spots are the empty stratum. The hard blocks and the report's slab are added by hand with `--add`. Never pick a block by looking at model results; choose hard blocks from the raw data alone.
- **Spacing:** blocks stay at least `--gap` apart. The default is the cut margin (16 planes, 64 px), so no two padded blocks share a voxel and no nucleus lies in two blocks. The first draft asked for a whole block between blocks, which leaves at most four positions per layer of a 2048 × 2048 stack; `--gap 64 512 512` restores it.
- **Freeze:** once `blocks.csv` is written, don't change it. `place` refuses to overwrite it without `--overwrite`.
- **Second sample:** if you have another EdU sample, add 4 test blocks from it (one per density stratum, plus one empty), with `place --append` and that sample's masks. It is the only check that results hold beyond one sample. Report it separately.

```bash
python scripts/eval_blocks.py place --input Cam_right_00000.lux.h5 \
    --tissue-mask edu_eval/mask/tissue.tif --spot-mask edu_eval/mask/spots_900.tif \
    --add tune:report:536,768,304:100,512,512 \
    --add test:hard:Z,Y,X --add test:hard:Z,Y,X --add test:hard:Z,Y,X \
    --seed 7 --out edu_eval/blocks.csv
```

- **`--add ROLE:STRATUM:Z,Y,X[:SZ,SY,SX]`** takes the block's L0 origin, and a size if it differs from the default. The report's slab keeps its 100 planes. Use origins that are multiples of 8. Note in `PREREGISTRATION.md` which hard block is which.
- **Output:** `blocks.csv`, `blocks_qc.png` (every block outlined on projections of the masks) and `blocks_place_params.json`. IDs are B01… for test, T01… for tuning and R01… for training blocks.
- **Counts:** the log gives the spot objects per stratum, a preview of the nucleus counts. If a stratum falls short, raise its `--n-…` and redo the draw before anything is annotated.

### 4.3 Cut padded blocks and fix the normalization (H1)

```bash
python scripts/eval_blocks.py cut --input Cam_right_00000.lux.h5 --blocks edu_eval/blocks.csv --out edu_eval
python scripts/eval_blocks.py norm --input Cam_right_00000.lux.h5 --out edu_eval/norm.json
```

- **Input:** the raw stack, `Cam_right_00000.lux.h5`.
- **Padded blocks:** for each block and level, `cut` writes the block plus a margin to `images/<level>/`: 16 planes and 64 px per side at L0, 8 and 32 at L2 (`--margin`, in L0 voxels). Models see that context, and the scorer crops their output back to the block. At the edge of the stack the margin is cut short. A JSON sidecar beside each TIFF says where the block lies inside it.
- **Annotation blocks:** `annotate/<id>.tif` is the bare L0 block, without margin.
- **Alignment:** for each block, `cut` downsamples the L0 block and compares it with the stored coarser level, shifted by up to one voxel per axis. `cut_report.json` gives the result, and a level that lines up better when shifted is flagged.
- **Normalization:** `norm` writes the sample's low/high to `norm.json`, computed the same way as `CellposeAgent/code/plan.py --norm auto`. Low is the 1st percentile of the finest level with at most 100 M voxels. High is the 99.25th percentile of that level inside the tissue mask. If the cluster has already run on the stack, `norm --from-job job.json` takes the job's values instead.
- **Level names:** Luxendo names pyramid levels `Data_W_H_D`, x factor first, as shifter and napari-luxendo read them. `cut` does the same, so anisotropic levels such as `Data_2_2_1` also work.

### 4.4 Dry run on one tuning block

Before annotating everything, run the whole chain on one tuning block: cut it, annotate it, run CP1 and MS1 on it, and score it. This catches format, scale and naming problems while they are cheap to fix.

## 5. Annotate

Annotate the 14 test blocks and the 3 tuning blocks the same way.

### 5.1 Ground rules

- **Where to annotate:** at L0, inside the block only: open `annotate/<id>.tif`, which has no margin.
- **Input:** the raw stack only. Draw boundaries and decide on dim objects using the raw image.
- **Scale:** set the layer scale to the voxel size (1.0008, 0.325, 0.325) so side views show the true shape. H6 would do this; until it exists, type `viewer.layers['B01'].scale = (1.0008, 0.325, 0.325)` in napari's console for every layer, the Points and Labels layers included.
- **Contrast:** use the same contrast limits for every block (the low/high from `norm.json`), so "dim" means the same everywhere.
- **No model output:** show no candidate model's output on a test block until that block is finished.
  - Prefer napari-nninteractive: it is neither Cellpose nor µSAM2, so the ground truth favours neither.
  - If you use the µSAM2 annotator, note it. Then treat a µSAM2 advantage at IoU 0.75 with caution.
- **Time:** record the minutes spent per block in `blocks.csv`.

### 5.2 Census first, masks second

1. Add two Points layers, `census` and `uncertain`.
2. Step through the block every 4th plane (4 µm, a third of a nucleus height, so none is skipped). Click once in every EdU+ nucleus: in `census` if you are sure, in `uncertain` if not.
3. Draw one mask per point with the interactive tool, each nucleus with its own label ID in one Labels layer. Check each mask in xy and in a side view (napari transpose or roll dims, or 3D), and fix it with the brush and eraser.
4. Save `B01_masks.tif` (uint16 labels), `B01_census.csv` and `B01_uncertain.csv` (File → Save Selected Layers).

Every mask must contain exactly one point, and every point must lie in exactly one mask. The scorer (H4) checks this and lists mismatches in `census_check.csv`. Points saved in µm (with the layer scale) or in voxels both work; the scorer tells which.

### 5.3 EdU rules

| Situation | Rule |
| --- | --- |
| Clearly labelled nucleus | One label for the whole nucleus |
| Punctate pattern (early or late S phase) | One label for the nucleus outline around the foci, not one per focus |
| Dim, but nucleus-shaped and brighter than the tissue around it over several planes | Label it, with a `census` point. The scorer measures contrast itself and reports dim nuclei separately, so you don't tag them. |
| Can't decide (speck, partial, odd shape) | Label it, with an `uncertain` point. It is left out of scoring. |
| Two touching nuclei, e.g. a daughter pair | Two labels if any view shows a dip in intensity or a notch; otherwise one label with an `uncertain` point |
| Mitosis | One label up to metaphase. Two labels once the chromatin has separated into two masses. |
| z boundary | Where the nucleus has faded to about half its peak brightness in the side view. Use the same rule for every nucleus. |
| Nucleus cut by the block face | Label the part inside the block |
| Debris, autofluorescent specks, vessel walls, stripes | Don't label |

### 5.4 Freeze, then repeat blind

- **Freeze:** when all blocks are done, keep the folder as `gt_v1/` and never edit it. If you find an error later, fix it in `gt_v2/` and re-score everything.
- **Blind repeat:** at least two weeks later, re-annotate 3 test blocks without opening the first annotation: one dense, one sparse, one hard. Save them in `gt_repeat/`.
- **Self-agreement:** scoring `gt_repeat/` against `gt_v1/` gives your self-agreement. No model can be shown to do better than that.

## 6. Fix the normalization

Production (CellposeAgent) uses one fixed low/high pair per sample, not percentiles per block. Use the `norm.json` values for every block, level and model:

- **Cellpose-SAM:** `normalize={"lowhigh": [low, high]}`, which is `segment --norm-range LOW HIGH` (H2).
- **µSAM2:** `norm_bounds` in `automatic_instance_segmentation`, which `run_musam2_blocks.py --norm-json edu_eval/norm.json` passes (H3).

Per-block percentiles are risky for a sparse stain. In a block with few nuclei, the upper percentile (Cellpose's 99th, µSAM2's 98th) falls in the background, and noise is stretched to the full range. Round 2 in step 7.3 measures this.

## 7. Run the candidates

### 7.1 Configurations

| ID | Model | Mode | Settings | Why |
| --- | --- | --- | --- | --- |
| CP1 | Cellpose-SAM `cpsam_v2` | 3D (`--do-3d`) | Anisotropy 3.08, cellprob 0, no diameter | Current production setting (CellposeAgent) |
| CP2 | `cpsam_v2` | Each plane in 2D, then stitched (`--stitch-threshold`) | Start at 0.25 | The µSAM2 preprint found this better than 3D for Cellpose-SAM |
| CP3 | `cpsam` (original weights) | 3D | As CP1 | Is v2 better on EdU? |
| MS1 | µSAM2 `hvit_l_cells` | AIS, 3D | Defaults | Largest model, fast mode |
| MS2 | µSAM2 `hvit_l_cells` | APG, 3D | Defaults | Most accurate mode in the preprint, and the slowest |
| MS3 | µSAM2 `hvit_b_cells` | AIS, 3D | Defaults | Smaller; may fit the 8 GB cards |
| MS4 | µSAM2 `hvit_t_cells` | AIS, 3D | Defaults | µSAM2's default and fastest model |
| CP4 (optional) | `cpsam_v2` through `segment-spots` | 3D, only in boxes around bright spots | `--norm-range`, spot mask from 4.1 | The production path for sparse stains. It misses any nucleus below the spot threshold. Run it on the whole stack, then cut the blocks out of its output with `eval_blocks.py cut-labels`. |

The scorer removes objects smaller than 10 µm³ (about 95 voxels at L0, 12 at L2) from every configuration and from the ground truth alike. Keep each tool's own minimum size below that: Cellpose's default of 15 voxels is fine, and µSAM2's default is 0. Don't raise it: in the deconvolution report, the objects the methods disagreed on had a median of only 169 voxels at L0.

### 7.2 Tuning, on the tuning blocks only

1. Score the defaults on the 3 tuning blocks.
2. Vary at most two settings per engine, one at a time:
   - **Cellpose-SAM:** `--cellprob-threshold` (−1, 0, 1); `--flow3d-smooth` (0 or 1; 3D only); `--stitch-threshold` (0.1, 0.25, 0.5; CP2 only).
   - **µSAM2:** `--foreground_threshold` (AIS and APG) and `--candidate_threshold` (APG only), each at the default ± 0.1.
3. Keep a change only if it raises F1 at IoU 0.5 by at least 0.02. Otherwise keep the default.
4. Write the frozen settings to `runs/configs.json`. Never tune on test blocks.

### 7.3 Run matrix

| Round | Configurations | Level | Blocks |
| --- | --- | --- | --- |
| 1: model and level | CP1–CP3, MS1–MS4 | L0 and L2 | All test blocks |
| 2: normalization | The best 2 from round 1 | Best level | Sparse and empty blocks, with each tool's default per-block normalization |
| 3: nodes | The winner | Chosen | 1 dense block on an RTX 3070 and on an RTX 5070 |

Cellpose-SAM, in the `cellpose-sam` environment, with LOW and HIGH from `norm.json`:

```bash
# CP1 at L0
python scripts/cellpose_pipeline.py segment --input edu_eval/images/L0 \
    --out edu_eval/preds/CP1/L0 --model cpsam_v2 --do-3d --z-axis 0 \
    --anisotropy 3.08 --norm-range LOW HIGH
# CP2: --stitch-threshold 0.25 in place of --do-3d and --anisotropy
# CP3: --model cpsam
# L2: images/L2 and preds/.../L2
```

µSAM2, in the `musam2` environment, with H3:

```bash
# MS1 at L0
python scripts/run_musam2_blocks.py --input edu_eval/images/L0 --out edu_eval/preds/MS1/L0 \
    --model hvit_l_cells --engine ais --norm-json edu_eval/norm.json --sample Cam_right_00000
# MS2: --engine apg; MS3: --model hvit_b_cells; MS4: --model hvit_t_cells
# L2: images/L2 and preds/.../L2
# Round 2: --norm block (micro_sam's own per-block normalization) and preds/MS1_blocknorm/...
```

For round 2, micro_sam's own command line gives the same per-block normalization, without the timing and memory log: `micro_sam inference segmentation -i edu_eval/images/L0 --pattern "*.tif" -o edu_eval/preds/MS1_blocknorm/L0 -m hvit_l_cells --engine ais --ndim 3 --batch_size auto`. For Cellpose-SAM, leave out `--norm-range`.

**Run time:** roughly 6–9 GPU-hours for round 1 on 14 test blocks, almost all of it CP1 and CP3 at L0; L2 adds about one more hour. This is extrapolated from the Cellpose speeds in step 3 and the per-slice times in the µSAM2 preprint, and is not measured.

**Record for every run:**

- `run_params.json`, with settings and versions. `segment` and `run_musam2_blocks.py` write it in the output folder.
- `segment_log.csv`, with seconds per block. `run_musam2_blocks.py` adds peak GPU memory.
- The GPU log from step 2.2.
- The SHA-256 of each weights file. `run_musam2_blocks.py` stores them in `run_params.json`; for Cellpose-SAM, run `sha256sum` on the files in `~/.cellpose/models`.

## 8. Score (H4)

```bash
python scripts/score_blocks.py --gt edu_eval/gt_v1 --blocks edu_eval/blocks.csv --images edu_eval/images \
    --pred edu_eval/preds/CP1/L0 edu_eval/preds/CP1/L2 edu_eval/preds/MS1/L0 edu_eval/preds/MS1/L2 ... \
    --reference CP1/L0 --background-offset 113 --out edu_eval/scores/round1
```

- Each `--pred` folder is one configuration, named after its last two folders (`CP1/L0`), or `NAME=FOLDER`.
- `--background-offset 113` is the camera offset, subtracted before the contrast ratio.
- Tuning blocks (step 7.2) are scored the same way with `--roles tune`.
- A configuration with no prediction for a block is scored without it, with a warning. Check `n_blocks` in `summary.csv`.

For each block and configuration, the scorer:

1. Crops the prediction to the block (drops the margin), using the sidecars from `cut`. It upsamples L2 predictions 2× per axis (nearest neighbour) onto the L0 grid.
2. Removes objects under 10 µm³ from both ground truth and prediction. It also removes ground-truth objects with an `uncertain` point, and any predicted object that lies more than half inside one.
3. Relabels both sequentially and matches objects at IoU 0.5, 0.75 and 0.9 with Cellpose's rule (`cellpose.metrics`). The rule is reimplemented so the scorer needs no torch; a test checks it gives Cellpose's counts.
4. Computes the metrics below. It gives 95% intervals by resampling blocks within their strata 1000 times. Each configuration is compared with `--reference` by their paired difference on the same resamples, over the blocks both have.

| Metric | Why |
| --- | --- |
| **F1 at IoU 0.5** (primary) | Counts and densities depend on detection |
| Precision and recall at IoU 0.5 | Which way a model errs |
| Count error (predicted ÷ true − 1), overall and per stratum | Density maps need unbiased counts in sparse and dense regions alike |
| Recall by contrast bin (nucleus vs. a 2 µm shell around it: under 1.5×, 1.5–2.5×, over 2.5×) | Dim nuclei are where methods disagreed in the deconvolution report |
| Splits and merges | A split nucleus counts twice, and a merge hides a neighbour |
| False positives per mm³, all blocks and empty blocks | Cost in large sparse regions |
| AP at IoU 0.75; volume and z-extent ratio of matched pairs | Shape, which matters for size and shape measures and for co-label intensities |
| F1 by centroid match (within 3 µm) | Detection without boundary effects; a check on the primary metric |
| GPU-seconds per million voxels; peak GPU memory | Production cost per node type |
| mSA | The µSAM papers' metric, for comparison with the preprint |

Cellpose's "AP" is TP / (TP + FP + FN), and F1 = 2·AP / (1 + AP).

**Self-agreement:** add `--pred self=edu_eval/gt_repeat`. The blind repeat is scored like any configuration, on its 3 blocks. To compare each model with it on those blocks, score again with `--reference self`.

**Output** in `--out`:

- `summary.csv`: every metric per configuration, with its interval.
- `paired.csv`: differences from `--reference`, with intervals.
- `strata.csv` and `contrast.csv`: by stratum and by contrast bin.
- `per_block.csv`, `per_object_gt.csv` and `per_object_pred.csv`.
- `census_check.csv`.
- `errors/`: the error points for step 8.1.
- `score_params.json`.

### 8.1 Look at the errors

- The scorer writes the centroids of misses, false positives, splits and merges as a napari points file per block and configuration: for example `errors/CP1_L0/B01_errors.csv`, in L0 voxels of the block. Give the points layer the block's scale.
- For the best 2–3 configurations, open the block, ground truth, prediction and error points in napari, and sort each error: missed dim nucleus, split along z, merged neighbours, debris, or block edge. This takes 15–30 min per configuration.
- The sorting shows whether settings or fine-tuning could fix the errors.

## 9. Decide

Proposed acceptance criteria. Edit them in `PREREGISTRATION.md` before scoring.

| Criterion | Proposed default |
| --- | --- |
| F1 at IoU 0.5, all test blocks | At least 0.90, or within 0.03 of your self-agreement if that is lower |
| Count error, all test blocks | Within ±5% |
| Count error, each density stratum | Within ±10% |
| False positives in empty tissue | Below 10% of the EdU+ density of your sparsest region of interest |
| Runs on | At least the 12 GB and 20 GB nodes; all nodes preferred |

Rules, in order:

1. **Level:** use L2 unless L0 raises F1 at IoU 0.5 by more than 0.02, with the paired 95% interval above zero, or L0 fixes a stratum that fails the count criterion. L0 costs 8× more.
2. **Model:** among configurations that pass, take the cheapest in GPU time per mm³ at the chosen level. Take a more expensive one only if it beats the cheapest by more than 0.02 F1, with the paired interval above zero.
3. **Normalization:** fixed per-sample bounds, unless round 2 shows no difference.
4. **If nothing passes:** fine-tune the two best configurations (step 11).

## 10. Check on the nodes

Round 3 runs the winner on one dense test block on an RTX 3070 (8 GB) and on an RTX 5070 (12 GB); record peak memory and time.

If it doesn't fit in 8 GB, either:

- send its jobs only to the 12 GB and 20 GB nodes, or
- lower the batch or tile size, and re-score that block to make sure the result holds.

## 11. Fine-tune, only if step 9 calls for it

1. **Blocks:** pick 8–12 training blocks of the same size where the errors from step 8.1 occur, plus a few at random. They must not overlap test or tuning blocks. Aim for 500 or more nuclei.
2. **Labels:** pre-fill them with the best configuration's output and correct it. Pre-fill bias matters little in training data, and correcting is several times faster than drawing. Use no `uncertain` points: decide every object.
3. **Validation:** hold out 2 training blocks.
4. **Training:** train both engines on the same blocks at the chosen level. H5 prepares the data: 2D planes for Cellpose-SAM, and labels downsampled to L2 if needed.

   ```bash
   # Cellpose-SAM: YX planes plus anisotropy-corrected ZY and ZX planes
   python scripts/cellpose_pipeline.py train --train-dir edu_eval/train2d --test-dir edu_eval/val2d \
       --mask-filter _masks --base-model cpsam_v2 --model-name edu_cpsam_v2_ft1 --n-epochs 100

   # µSAM2 on the 20 GB card; use --patch_shape 8,256,256 at L2
   micro_sam train -i edu_eval/train/images --image_key "*.tif" -l edu_eval/train/labels --label_key "*.tif" \
       --val_images edu_eval/val/images --val_labels edu_eval/val/labels \
       --mode automatic -m hvit_l_cells --patch_shape 16,384,384 -s edu_eval/train/musam2 --name edu_hvit_l_ft1
   ```

   If `hvit_l_cells` doesn't fit, use `hvit_b_cells` or a smaller patch.
5. **Re-score:** score the fine-tuned models on the frozen test blocks and compare them, paired, with the pretrained ones. If you have a second sample, its blocks show whether the gain carries over.

## 12. Record the result in a model card

Store it with the model in the registry (plan §4.6):

- **Model:** engine, name, version, and the SHA-256 of each weights file. For a fine-tuned model, add the base model and the training blocks.
- **Settings:**
  - level, and the input (raw);
  - the normalization rule (fixed low/high per sample, computed as in `plan.py`);
  - anisotropy, thresholds and minimum size;
  - tile and batch settings.
- **Results:**
  - every metric from step 8, with intervals, per stratum and per contrast bin;
  - self-agreement;
  - the ground-truth version, the sample IDs and the date.
- **Cost:** GPU-seconds per million voxels and peak memory for each GPU type, and the projected GPU-hours for a 350 GB channel.
- **Known failure modes**, from step 8.1.

## 13. Check the production run

After deciding:

1. Segment the whole EdU stack through the cluster (CellposeAgent) with the chosen settings. µSAM2 can go through the cluster only once Phase 4b adds its worker.
2. Cut the test blocks out of the cluster's labels and score them:

   ```bash
   python scripts/eval_blocks.py cut-labels --input JOB/seg.zarr/labels --blocks edu_eval/blocks.csv \
       --level L2 --out edu_eval/preds/cluster/L2
   ```

   `--level` is the level the cluster segmented (`plan.py --level 2` is L2). The cluster writes zarr 3, so reading `seg.zarr/labels` needs zarr 3; the job's `<job>_cp_masks.tif` works with either.
3. The scores should match step 8 within the intervals. A drop points to block seams, empty-block skipping (`empty_above`) or normalization in the distributed run.

## Later: deconvolution

Deconvolution waits until the pipeline works. When you come back to it:

- **No new annotation is needed.** Cut the same blocks from the deconvolved stack, for example `Cam_right_00000_destriped_rl8um10it.lux.h5`. H1 handles any `.lux.h5`.
- **Run the chosen configuration** and its runner-up on those blocks, and score them against the same ground truth.
- **Judge it on detection:** F1 at IoU 0.5, count error and recall of dim nuclei.
  - The ground truth's z boundaries follow the raw image, where nuclei look about 12 µm tall instead of 9–10 µm.
  - So deconvolved masks will score lower on IoU 0.75 and on volume, even where they are closer to the true shape.
- **Why it matters:** this also answers the open question in the [deconvolution report](reports/edu_deconvolution/README.md), whether the shorter nuclei improve counts.

## Time budget (rough)

| Step | Effort |
| --- | --- |
| Environments, weights, masks, blocks | 1 day |
| Annotate 14 test and 3 tuning blocks: 350–450 nuclei at 30–60 s each, plus checks | 1.5–2 days |
| Tune and run every configuration | Half a day of your time, one night of GPU |
| Score, review errors, decide | Half a day |
| Blind repeat of 3 blocks, two weeks later | 1–2 h |
| Fine-tuning, if needed | 3–5 days |

## Helpers

H1–H4 are in `scripts/`, with tests in `tests/` on synthetic volumes. H5 and H6 are not written. Run any script with `-h` for every option.

| ID | What it does | Status | Needed for |
| --- | --- | --- | --- |
| H1 | `eval_blocks.py`: `place` draws stratified, seeded block positions from the tissue and spot masks and writes `blocks.csv`. `cut` writes padded blocks from any level of a `.lux.h5`, and checks that each coarser level lines up with L0. `norm` writes `norm.json`, computed as `plan.py --norm auto` does; a test checks it against `plan.py` itself. `cut-labels` cuts the blocks out of whole-volume labels. | Written | Steps 4, 6, 13 |
| H2 | `--norm-range LOW HIGH` for `segment` and `evaluate` in `cellpose_pipeline.py`, as `segment-spots` already had | Written | Step 7 |
| H3 | `run_musam2_blocks.py`: µSAM2 block runner, AIS or APG with fixed `norm_bounds`. Writes masks, `run_params.json` (with weight hashes) and `segment_log.csv` with seconds and peak GPU memory. Tested with a stand-in model; its bounds match micro_sam's format. | Written; not yet run on a GPU | Step 7 |
| H4 | `score_blocks.py`: 3D block scorer, all of step 8, the census check, and the error points for napari. Torch-free; a test checks its matching against `cellpose.metrics`. | Written | Step 8 |
| H5 | Training data: 2D planes with labels for Cellpose-SAM, and labels downsampled to L2 for µSAM2 | To write (~80 lines) | Step 11 only |
| H6 | Opens a block in napari with the right scale and contrast, and empty `census`, `uncertain` and labels layers that save to the right names | To write (~60 lines) | Optional, step 5 |
