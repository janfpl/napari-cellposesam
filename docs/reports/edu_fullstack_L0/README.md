# EdU stack, full resolution: µSAM2 and Cellpose-SAM on the whole volume

December 22, 2026 · First whole-stack run of both engines · No ground truth yet, so nothing here is an accuracy score

Both engines segmented the raw EdU stack `Cam_right_00000.lux.h5` at full resolution (L0, `Data`, 1182 × 2048 × 2048 voxels, 1.0008 × 0.325 × 0.325 µm) with `scripts/run_musam2_volume.py`. They used the same blocks, tissue skipping, normalization and stitching, so they differ only in the model.

## Settings

| | MS1: µSAM2 | CP1: Cellpose-SAM |
| --- | --- | --- |
| Model | `hvit_l_cells`, AIS, 3D, `mode=sparse` | `cpsam_v2`, 3D, anisotropy 3.08, cellprob 0, no diameter |
| Software | micro_sam 2.0.2, torch 2.13.0 (CUDA 13.4), conda-forge | cellpose 4.2.1.1, torch 2.14.1+cu126 |
| Batch | micro_sam's `auto` | 16 (see GPU memory below) |
| Normalization | fixed low 110, high 773 (`eval_blocks.py norm`, as `plan.py --norm auto`) | same |
| Blocks | core 64 × 512 × 512, halo 16 × 64 × 64; 63 of 304 blocks hold tissue (Otsu 222 on `Data_4_4_4`), the other 241 were skipped | same |
| Stitching | each object is kept by the block whose core holds its centroid; first writer wins on overlaps | same |
| GPU | RTX 3070, 8 GB (workstation, not the 20 GB card the protocol specifies) | same |

Full settings, versions and weight hashes: `MS1_run_params.json`, `CP1_run_params.json`. Bounds: `norm.json`.

## Time, memory and objects

| | MS1: µSAM2 | CP1: Cellpose-SAM |
| --- | --- | --- |
| GPU time, 63 blocks | 7,856 s (2.2 h) | 32,080 s (8.9 h) |
| Seconds per block: mean (min–max) | 125 (118–135) | 509 (386–598) |
| µs per voxel (padded block, 96 × 640 × 640) | 3.2 | 13.0 |
| Peak GPU memory (PyTorch allocated) | 21,664 MB: more than the card holds, so Windows spilled into shared system memory | 2,416 MB |
| Objects | **372** | **6,006** |
| Objects ≥ 10 µm³ (95 voxels, the protocol's cut-off) | 372 | 3,942 |
| Objects ≥ 500 voxels (53 µm³) | 372 | 1,584 |
| Objects 500–30,000 voxels (nucleus-sized) | 362 | 1,565 |
| Objects > 30,000 voxels (3,200 µm³, blobs) | 10 | 19 |
| Median object volume | 3,324 voxels (351 µm³) | 170 voxels (18 µm³) |
| Objects in the deconvolution report's test slab (z 536–636, y 768–1280, x 304–816; Cellpose found 61 there) | 46 | 62 |

- **Timing caveat:** µSAM2's peak far exceeds 8 GB, so its times include traffic to shared memory. On a 20 GB card it should be faster. Cellpose-SAM at its default batch (64) also overflowed (7.9 GB) and took 1,584 s on one block, about 3× slower than at batch 16.
- **Small objects:** 74% of Cellpose-SAM's objects are under 500 voxels and 34% are under the protocol's 10 µm³ cut-off. Most are probably fragments, specks or pieces of nuclei cut at block faces, but that is unchecked.
- **Blobs:** both engines label a few large regions of tissue or bright background as one object; µSAM2's largest is 6.0 M voxels (label 301, near z 676, y 352, x 610).

## Agreement between the engines

Counted by centroid: an object agrees if its centroid falls inside any object of the other engine. Only nucleus-sized objects (500–30,000 voxels) are counted.

| | Objects | Centroid inside the other engine's object |
| --- | --- | --- |
| µSAM2 | 362 | 335 (93%) |
| Cellpose-SAM | 1,565 | 424 (27%) |

Nearly every nucleus µSAM2 finds, Cellpose-SAM finds too. Cellpose-SAM finds about four times as many nucleus-sized objects. In the rendered outlines (z 580), µSAM2 outlines the bright nuclei and leaves smaller, dimmer spots unlabelled. Whether Cellpose-SAM's extra objects are real dim nuclei or false positives can only be settled by the annotated test blocks (protocol steps 5–8).

## Files

| File | Content |
| --- | --- |
| `MS1_blocks.csv`, `CP1_blocks.csv` | one row per block: origin, tissue fraction, status, objects segmented and kept, seconds, peak GPU MB |
| `MS1_objects.csv`, `CP1_objects.csv` | one row per object: label, centroid z/y/x (L0 voxels), volume in voxels, block |
| `MS1_run_params.json`, `CP1_run_params.json` | settings, versions, weights |
| `norm.json` | the sample's fixed bounds |

The label volumes (`labels.zarr`, ~20 GB each uncompressed) stay on the workstation in `D:\cellpose\edu_eval\preds\{MS1,CP1}_fullstack\L0\`.

## Reproduce

```bash
python scripts/eval_blocks.py norm --input Cam_right_00000.lux.h5 --out edu_eval/norm.json
# µSAM2 environment (Windows: put <env>\Library\bin on PATH)
python scripts/run_musam2_volume.py --input Cam_right_00000.lux.h5 --out edu_eval/preds/MS1_fullstack/L0 \
    --norm-json edu_eval/norm.json --model hvit_l_cells --engine ais
# Cellpose-SAM environment
python scripts/run_musam2_volume.py --input Cam_right_00000.lux.h5 --out edu_eval/preds/CP1_fullstack/L0 \
    --norm-json edu_eval/norm.json --model cpsam_v2 --engine cellpose --batch-size 16
```
