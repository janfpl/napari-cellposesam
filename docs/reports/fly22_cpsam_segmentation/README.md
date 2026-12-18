# Fly 22 MuVi-SPIM stacks: Cellpose-SAM 3D segmentation, benchmarks and troubleshooting

Dec 13, 2026

## Summary

Cellpose-SAM (`cpsam_v2`) segmented all four raw views of fly 22 in 3D at full resolution: 1089 and 1029 nuclei in the rfp left and right views, and 2567 and 2198 objects in the gfp views. On a single RTX 3070 it runs at about 11 µs per voxel. Cropping each stack to its tissue bounding box cut the work by 43–71%, so a stack took 1–1.75 hours instead of about 3.6.

| Measure | rfp left | rfp right | gfp left | gfp right |
| --- | --- | --- | --- | --- |
| Objects | 1089 | 1029 | 2567 | 2198 |
| Median object volume (voxels / µm³) | 1705 / 146 | 1890 / 162 | 181 / 15 | 161 / 14 |
| Segmented crop (z × y × x) | 271 × 1672 × 768 | 269 × 1664 × 760 | 281 × 2024 × 1040 | 281 × 2048 × 1168 |
| Fraction of the stack segmented | 30% | 29% | 50% | 57% |
| Segmentation time | 65 min | 64 min | 104 min | 182 min (shared GPU) |
| Throughput (µs per voxel) | 11.3 | 11.2 | 10.6 | 16.2 (shared GPU) |

- **The rfp masks are good.** Every bright nucleus (607 left, 641 right) overlaps a mask, 93% of bright voxels fall inside masks, and the median mask is a sphere-equivalent 6.5–6.8 µm across.
- **The gfp masks are of limited use.** This channel shows dense small puncta and a bright central structure, not separate nuclei. Its masks are tenfold smaller (about 3 µm) and cover only part of the signal.
- **Most troubleshooting time went to one hung run and to GPU sharing.** The first gfp right run produced no output for 14 hours and had to be restarted. Two Cellpose jobs on the same 8 GB GPU slowed a small job by up to 1000×.

![Max projection over z 100–180 of each raw view (left) with its masks in random colours (right). Top: gfp left, gfp right. Bottom: rfp left, rfp right.](figures/masks_overview.png)

## Data

The four raw stacks are the 2 channels × 2 objective/camera sides of one acquisition, taken before any fusion or registration.

| Item | Value |
| --- | --- |
| Acquisition | `final fly/22/2024-11-14_190451/raw/` (Luxendo MuVi-SPIM) |
| Stacks | `stack_1-22_channel_{2-gfp22,3-rfp22}_obj_{left,right}/Cam_{left,right}_00000.lux.h5` |
| Size | 281 × 2048 × 2048 voxels each, uint16, 2.7 GB, no pyramid levels |
| Voxel size (z, y, x) | 1.0 × 0.2925 × 0.2925 µm (anisotropy 3.42) |
| Nucleus size (rfp) | about 15–20 px, or 4.5–6 µm, across in xy |
| Background offset | about 125 counts (median of the z max projection) |

The processed folders next to `raw/` hold 17 registration and fusion runs. An earlier plan to segment the fused `Task_3_voxelhighest_rf` ch-3 volume (381 × 3015 × 2963) was dropped in favour of the raw views, so that each mask stack lines up voxel-for-voxel with an acquired image.

![z max projections of the four raw stacks: gfp left, gfp right, rfp left, rfp right](figures/raw_mips_z.png)

## Method

Each stack was read whole into RAM (4 s), cropped to its tissue bounding box, and segmented in one `CellposeModel.eval` call. The masks were then pasted back into a zero volume the size of the raw stack.

| Setting | Value | Reason |
| --- | --- | --- |
| Model | `cpsam_v2` (cellpose 4.2.1.1) | Requested; default model of this cellpose version |
| Mode | `do_3D=True`, `anisotropy=3.42` | Full 3D flows from YX, ZY and ZX passes |
| Diameter | `None` (no rescaling) | Nuclei of 15–20 px are inside the size range Cellpose-SAM handles without rescaling |
| Flow smoothing | `flow3D_smooth=[2, 1, 1]` | Reduces splitting of nuclei along the coarser z axis |
| Batch size | 8 | Fits the 8 GB GPU |
| Other thresholds | defaults (flow 0.4, cellprob 0, min size 15) | |

**Tissue bounding box.** Block maxima were taken over 8 × 8 px in xy. A block counted as tissue if it was brighter than the median plus 10% of the range up to the 99.9th percentile. The box was then padded by 64 px in xy and 8 planes in z. The gfp boxes came out wider than the tissue, probably because of bright specks outside it. This cost time but not accuracy.

**Output.** One label stack per view: 281 × 2048 × 2048, ZYX, uint16, BigTIFF with zlib compression and the voxel size in the resolution tags. Each file is about 3.2 MB on disk (2.4 GB uncompressed). Label IDs run contiguously from 1 to N. A `.json` file beside each TIFF records the source, crop box, settings, object count and run time.

## Throughput benchmarks

Cellpose-SAM 3D runs at about 11 µs per segmented voxel on an RTX 3070 when it has the GPU to itself. The network passes take over 99% of that time.

### Time per stage, gfp right (restarted run)

This run had Cellpose's own logging switched on, which records when each pass starts.

| Stage | Size | Time |
| --- | --- | --- |
| Resize z by 3.42 (281 → 960 planes) | 281 × 2048 × 1168 | 3 s |
| YX pass | 960 planes of 2048 × 1168 | 98.5 min (GPU shared with another Cellpose job) |
| ZY pass | 2048 planes of 960 × 1168 | 41.4 min |
| ZX pass | 1168 planes of 960 × 2048 | 40.3 min |
| Resize flows back to 281 planes | | 7 s |
| Flow smoothing | | about 28 s |
| Mask creation (flow following) | | 19 s |
| **Total** | | **181.5 min** |

- **The z upsampling triples the YX pass.** With anisotropy 3.42, Cellpose interpolates the 281 acquired planes to 960 before running YX, so the YX pass segments mostly interpolated planes. The ZY and ZX passes are fixed by the xy size.
- **Mask creation is cheap.** Flow following on the GPU took 19 s for a 672 million voxel crop with 2198 objects.

### Rate by run

| Run | Voxels segmented | Time | µs / voxel | GPU |
| --- | --- | --- | --- | --- |
| Test block, rfp left (64 × 512 × 512) | 17 M | 7.8 min | 27.9 | alone |
| rfp left | 348 M | 65.3 min | 11.3 | alone |
| rfp right | 340 M | 63.7 min | 11.2 | alone |
| gfp left | 592 M | 104.4 min | 10.6 | alone |
| gfp right, restarted | 672 M | 181.5 min | 16.2 | shared with `run_levels.py` for the first 1.5 h |
| EdU ROI, full res (256 × 512 × 512) | 67 M | 13.5 min | 12.0 | shared with `decon.py` |

- **Small test blocks overstate the cost 2.5×.** The test block ran at 27.9 µs per voxel against 11 for full crops, because tile edges and fixed per-pass costs weigh more on a small block. An estimate from the test block predicted about 15 hours for all four stacks. The rfp stacks and gfp left took 3.9 hours together.
- **Cropping is the cheapest speed-up.** At 11 µs per voxel, a whole 281 × 2048 × 2048 stack would take about 3.6 hours. The tissue crops took 1.1–1.7 hours.
- **The voxel content does not matter.** Dense gfp and sparse rfp ran at the same rate, so time can be predicted from crop size alone.

## GPU sharing

Two Cellpose jobs on one 8 GB GPU slow each other far more than twice. With the memory full, the smaller job can stall almost completely.

The EdU pyramid-level study (`run_levels.py`, same machine) ran its levels while this segmentation and other jobs were on the GPU. Timings from the same ROI at each level:

| EdU ROI level | Size | Time with GPU alone or lightly shared | Time with a fly segmentation on the GPU | Slowdown |
| --- | --- | --- | --- | --- |
| 8× | 32 × 64 × 64 | 10 s | 10,400 s (2.9 h) | about 1000× |
| 4× | 64 × 128 × 128 | 18 s | 10,309 s (2.9 h) | about 570× |
| 2× | 128 × 256 × 256 | 3561 s (with `decon.py`) | 6545 s | – |

The slow 8× and 4× runs are from the diameter-rescaled series (`timingd_8_4_2.json`), so they did slightly different work from the uncontended runs. The size of the gap, minutes against hours, is not explained by that. GPU memory stood at 7.8–8.0 of 8 GB while both jobs ran, and utilisation read 100%. The 8× and 4× runs overlapped the hung gfp right run (08:46–14:32), so that run was still holding the GPU while producing nothing.

Recommendation: run one Cellpose job per GPU at a time. Queue jobs with a wait-for-PID loop, as was done here before starting the fly runs.

## Troubleshooting log

| Problem | Symptom | Cause | Fix |
| --- | --- | --- | --- |
| gfp right hung | No log output for 14 h (00:38 to 14:47); process busy on about 2 CPU cores with 60 GB RAM and slowly growing; gfp left had taken 1.7 h | Unknown. The script logged nothing between start and finish, so the stage it was stuck in cannot be told. From 08:46 a second Cellpose job shared the GPU | Killed and restarted with the same settings and Cellpose logging on. Finished in 3 h, with mask creation taking 19 s |
| No progress visibility | Only a start and an end line per stack | Cellpose logs to the `logging` module, which is silent unless set up | `from cellpose import io; io.logger_setup()` prints each pass, tile progress with timestamps, and stage times |
| TIFF write failed after 7.8 min of segmentation | `TypeError: argument should be a string or a Rational instance` in `tifffile` | `element_size_um` from HDF5 is `numpy.float32`, and `tifffile` builds the resolution tag with `Fraction()`, which rejects it | Cast to Python `float`: `resolution=(float(1 / vox[2]), float(1 / vox[1]))` |
| Raw HDF5 could not be opened | `PermissionError: [Errno 13]` from `h5py.File` on the rfp right stack; file ACLs normal | Another process briefly held the file open; it was not identified | Retried a few minutes later and it opened |
| GPU full before starting | 7.8 of 8 GB in use | `run_levels.py` and `decon.py` were already running | Waited for both PIDs to exit before starting, as the user chose |
| A failed run left a 16-byte TIFF | The script skips stacks whose output exists | The TIFF writer failed after creating the file | Deleted the stub before rerunning; the skip check should also test file size |
| Over-estimated run time | 15 h predicted for four stacks; the three that ran alone took 3.9 h | Estimate scaled from a 17 M voxel test block (see above) | Scale from a block of at least 256 × 512 × 512, or from the measured 11 µs per voxel |

## Caveats and open questions

- **No ground truth.** Quality was checked only against bright rfp blobs (99.9th percentile, at least 20 voxels at half resolution) and by eye. Splits and merges of touching nuclei have not been scored.
- **gfp is not a nuclear signal** in these stacks. The gfp masks segment puncta and parts of the central structure. Whether they are useful depends on what the gfp marks.
- **One bad gfp mask:** a thin horizontal streak near the top of gfp right is probably an artifact.
- **Left and right views are segmented separately.** Their masks are in each camera's own frame and are not matched to each other. Matching them would need the registration transform from the processed runs.
- **The hang is unexplained.** If it recurs with logging on, the log will show which pass it is in.
- **Diameter was not tuned.** The default (no rescaling) worked for rfp; other values were not tried on the fly stacks.
- **Related:** the [EdU deconvolution report](../edu_deconvolution/README.md) notes that its deconvolved stack had not yet been segmented end to end. The throughput numbers here (about 11 µs per voxel, so about 15 hours for its 1182 × 2048 × 2048 stack without cropping) apply to that run too.

## Files and scripts

Data and scripts live on the acquisition workstation under `D:\cellpose` and are not part of this repository.

| File | Contents |
| --- | --- |
| `results/fly/segment_fly.py` | Segmentation script: tissue crop, `cpsam_v2` 3D, paste-back, BigTIFF writer. `--test` runs a 64 × 512 × 512 block; name filters select stacks |
| `results/fly/fly22_channel_{2-gfp22,3-rfp22}_obj_{left,right}_cpsam_v2_masks.tif` | **Final output:** four label stacks, 281 × 2048 × 2048 uint16, aligned to the raw stacks |
| `results/fly/*_cpsam_v2_masks.json` | Per-stack source, crop box, settings, object count and time |
| `results/fly/run_rfp.log`, `run_gfp_stalled.log`, `run_gfp_right.log`, `test.log` | Run logs; `run_gfp_right.log` has per-stage timings |
| `results/fly/masks_overview.png`, `raw_mips_z.png`, `rfp_overlay_z140.png` | Figures |
| `results/roi/timing*.json`, `compare*.json`, `run_levels.py`, `compare.py` | EdU pyramid-level timings and accuracy, used for the GPU-sharing numbers |
