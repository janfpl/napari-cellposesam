# Noise2Void denoising vs deconvolution vs both

Dec 14, 2026 · follow-up to the [deconvolution and destriping report](README.md)

## Summary

Question: does Noise2Void (N2V) denoising, Richardson-Lucy (RL) deconvolution, or a combination give the best nucleus SNR, and at what cost to resolution, artifacts and segmentation?

Every variant was scored with the same code, masks and voxels as the main report. The raw, destriped and destriped+RL numbers reproduce the earlier results exactly, so the tables can be compared directly.

| Pipeline | Median SNR (174 nuclei) | Paired change vs raw | Dim nuclei (raw SNR <10) | Axial FWHM (µm) | Pixel noise | Cellpose cells (slab) |
| --- | --- | --- | --- | --- | --- | --- |
| Raw | 15.6 | – | – | 9.66 | 1× | 61 |
| Destripe + RL10 (current pipeline) | 18.7 | +11% | +27% | 7.23 | 0.30× | 60 |
| Destripe + N2V | 21.1 | +19% | +2% | 9.50 | 0.09× | 57 |
| **Destripe + N2V + RL10** | 19.6 | +13% | +27% | **7.08** | **0.08×** | 54 |
| Destripe + N2V + RL20 | 18.6 | +10% | +26% | **6.81** | 0.12× | 52 |

- **N2V and RL improve different things.**
  - N2V removes almost all pixel noise and gives the largest SNR gain on bright nuclei, but it does not change resolution and does nothing for dim nuclei.
  - RL sharpens nuclei in z and lifts dim nuclei out of the surrounding tissue, but it amplifies noise.
- **Destripe → N2V → RL keeps most of both.**
  - It gives SNR 19.6 (vs 18.7 for the current pipeline), about 4× lower pixel noise, sharper z (7.08 vs 7.23 µm) and half the axial halo.
  - With N2V first, 20 RL iterations become usable: axial FWHM 6.81 µm with acceptable halo and noise. Without N2V, 20 iterations failed that gate.
- **Segmentation is the catch.** Stock Cellpose finds 7–9 fewer objects on N2V+RL images and their masks change the most. Without ground truth it is not known which result is right.
- **The full stack has been processed.** Destripe → N2V → RL at 10 and 20 iterations took 50 min on the RTX 3070. Its outputs reproduce the benchmark numbers (table below).

![Median SNR against axial FWHM for every variant](figures/n2v_tradeoff.png)

## Setup

- **N2V implementation:**
  - CAREamics 0.3.5 (PyTorch) was used, not the juglab/n2v package itself.
  - The juglab/n2v README states that the `n2v` package is being phased out and points to CAREamics as its replacement.
  - `n2v` needs TensorFlow ≤ 2.15 and Python ≤ 3.10, and TensorFlow has no GPU support on native Windows.
  - The algorithm is the same: a 3D U-Net trained with blind-spot masking, using the uniform-with-centre-pixel manipulator.
- **Noise model check:** the background high-pass autocorrelation at lag 1 is about 0.03 along z, y and x. The pixel noise is independent, which is what N2V assumes, so StructN2V was not needed.
- **Models:** three models, trained on raw, on destriped (D) data, and on the D+RL10 output.
  - Each used 12 tissue sub-volumes of 64×384×384 voxels, with patches of 32×64×64, batch 16, for 300 epochs (about 26 min per model).
  - Validation loss levels off by about epoch 100, so about 8 min of training would do.
- **Held-out benchmark regions:** no training sub-volume overlaps the benchmark slab or the four SNR blocks; a margin is kept around each.
- **RL:** the same as the main report (8 µm sheet, NA 1.0, n 1.56, TV 0, flat start).

## Benchmarks

1. **Per-nucleus SNR against local tissue background** (174 nuclei in 4 blocks; `snr_tissue.py` definitions).
   - SNR is (nucleus mean − shell median) / shell std. The shell std includes noise, stripes and real tissue texture.
   - SNR_noise uses only the high-pass std, so it measures pixel noise alone.
2. **Sweep metrics on the 100×512×512 test slab** (`sweep.py` definitions):
   - axial and lateral FWHM of the 60 brightest nuclei;
   - axial halo;
   - background noise;
   - stripe, streak and flicker scores;
   - structure change relative to raw;
   - the halo/noise and stripe gates.
3. **Lateral dark ring around bright nuclei:** the depth of any dip in the radial profile.
4. **Cellpose 3D on the test slab:** the same call as the sweep. Results are compared by counts, z/xy ratio, and mask matching against the raw masks.

## Results

### SNR (medians over 174 nuclei)

| Variant | SNR | Paired ratio | Nuclei improved | Raw SNR <10 | 10–20 | ≥20 | SNR_noise | Signal above bg | Shell std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| raw | 15.61 | 1.00 | – | 1.00 | 1.00 | 1.00 | 27 | 797 | 52.5 |
| D | 15.55 | 1.01 | 71% | 1.00 | 1.01 | 1.01 | 28 | 784 | 52.5 |
| N2V(raw) | **22.02** | **1.24** | **93%** | 1.03 | 1.33 | 1.22 | 184 | 769 | 40.7 |
| N2V(D) | 21.07 | 1.19 | 90% | 1.02 | 1.31 | 1.19 | 212 | 774 | 42.5 |
| D+RL10 (current) | 18.70 | 1.11 | 74% | 1.27 | 1.17 | 0.99 | 71 | 984 | 59.9 |
| D+RL20 | 15.96 | 0.99 | 47% | 1.22 | 1.02 | 0.90 | 39 | 994 | 68.7 |
| D+RL40 | 12.24 | 0.79 | 14% | 1.10 | 0.80 | 0.73 | 21 | 999 | 84.6 |
| N2V(raw)+RL10 | 19.60 | 1.15 | 76% | 1.28 | 1.21 | 1.00 | 196 | 976 | 57.8 |
| **N2V(D)+RL10** | 19.61 | 1.13 | 73% | 1.27 | 1.22 | 0.99 | 222 | 979 | 59.4 |
| N2V(D)+RL20 | 18.61 | 1.10 | 66% | 1.26 | 1.17 | 0.96 | 160 | 998 | 61.8 |
| N2V(D)+RL40 | 17.73 | 1.07 | 59% | 1.24 | 1.14 | 0.93 | 116 | 1002 | 64.7 |
| N2V(D)+RL20, 6 µm sheet | 20.02 | 1.17 | 82% | 1.20 | 1.25 | 1.06 | 140 | 910 | 52.1 |
| D+RL10 then N2V | 18.73 | 1.10 | 66% | 1.27 | 1.20 | 0.95 | 165 | 949 | 58.5 |

What this table shows:

- **N2V removes pixel noise almost completely.** Pixel-noise SNR rises 27 → 180–220, a 7× drop in high-pass noise. The full SNR rises only about 20% because the shell std is mostly real tissue texture, which N2V correctly keeps. N2V lowers nuclear signal by about 3%.
- **Dim nuclei are limited by blur, not noise.** For nuclei with raw SNR below 10, N2V adds only 2–3%, while RL adds 27%. RL raises nucleus/tissue contrast (2.66 → 3.1); N2V does not change it.
- **RL alone degrades quickly beyond 10 iterations** (0.79× raw at 40) because it amplifies noise. With N2V first, 20 and 40 iterations still beat raw.
- **Order matters.** Denoising before RL beats denoising after RL. RL correlates the noise across neighbouring voxels, which breaks N2V's independent-noise assumption, so N2V after RL removes less: SNR_noise 165 versus 222.

### Resolution and artifacts (test slab)

| Variant | FWHM z (µm) | FWHM x (µm) | z / x | Axial halo | Noise | Plane flicker | Structure change | Halo/noise gate | Stripe gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| raw | 9.66 | 4.81 | 1.87 | 0 | 0.0077 | 0.0017 | 0 | ✓ | ✓ |
| D | 9.64 | 4.76 | 1.94 | 0 | 0.0077 | 0.0010 | 0.018 | ✓ | ✓ |
| N2V(raw) | 9.66 | 4.77 | 1.87 | 0 | 0.0009 | 0.0020 | 0.048 | ✓ | ✗ flicker |
| N2V(D) | 9.50 | 4.78 | 1.89 | 0 | 0.0007 | 0.0015 | 0.050 | ✓ | ✓ |
| D+RL10 (current) | 7.23 | 4.34 | 1.68 | 0.0124 | 0.0023 | 0.0014 | 0.294 | ✓ | ✓ |
| D+RL20 | 7.16 | 4.49 | 1.56 | 0.0159 | 0.0042 | 0.0016 | 0.353 | ✗ | ✗ |
| **N2V(D)+RL10** | **7.08** | **4.30** | 1.66 | **0.0063** | **0.0006** | 0.0020 | 0.296 | ✓ | ✗ flicker (marginal) |
| **N2V(D)+RL20** | **6.81** | 4.43 | **1.52** | 0.0071 | 0.0009 | 0.0020 | 0.356 | ✓ | ✗ flicker (marginal) |
| N2V(D)+RL40 | 6.84 | 4.52 | 1.50 | 0.0105 | 0.0012 | 0.0018 | 0.394 | ✓ | ✗ |
| N2V(D)+RL20, 6 µm sheet | 8.00 | 4.51 | 1.67 | 0 | 0.0011 | 0.0014 | 0.231 | ✓ | ✓ |
| D+RL10 then N2V | 7.44 | 4.27 | 1.76 | 0.0050 | 0.0010 | 0.0017 | 0.253 | ✓ | ✓ |

What this table shows:

- **N2V does not change resolution on its own.**
- **N2V before RL gives sharper, cleaner deconvolution.** At 10 iterations it gives slightly smaller z-FWHM, half the halo and a quarter of the noise of the current pipeline. It is the only way to reach about 6.8 µm axial FWHM without failing the halo/noise gate.
- **The stripe-gate failures are marginal and come from RL, not N2V.**
  - The stripe gate allows plane flicker up to 1.1× raw (0.0019); N2V(D)+RL10/20 measure 0.0020.
  - A check over 290 tissue planes of the full stack separates the two contributions:
    - N2V barely changes flicker (destriped 1.10% → +N2V 1.19% of background).
    - RL raises it (1.65% with RL10, 1.79% with N2V+RL10).
  - No banding is visible in XZ (figure below).
- **Destripe before N2V.** N2V on raw data keeps more plane flicker, because the model learns the per-plane intensity offsets as signal.
- **The lateral dark ring around bright nuclei is negligible.** It is 0.2–0.5% of peak amplitude at the 75th percentile for every RL variant, and zero without RL. It is visible only with a strong display gamma.

### Segmentation (Cellpose 3D, test slab)

| Variant | Cells | ≥500 voxels | Median z extent (µm) | z / xy | Raw cells matched (IoU ≥ 0.3) | Median IoU vs raw |
| --- | --- | --- | --- | --- | --- | --- |
| raw | 61 | 50 | 12.0 | 1.72 | 61 | 1.00 |
| D | 59 | 50 | 12.0 | 1.72 | 59 | 0.96 |
| N2V(raw) | 56 | 49 | 11.0 | 1.61 | 53 | 0.87 |
| N2V(D) | 57 | 45 | 10.0 | 1.62 | 49 | 0.80 |
| D+RL10 (current) | 60 | 51 | 10.0 | 1.46 | 54 | 0.72 |
| N2V(D)+RL10 | 54 | 43 | 8.0 | **1.29** | 45 | 0.59 |
| N2V(D)+RL20 | 52 | 43 | 9.0 | 1.34 | 44 | 0.61 |
| D+RL10 then N2V | 55 | 45 | 9.0 | 1.43 | 49 | 0.66 |

The earlier sweep found 63 cells for D+RL10 using slab-level destriping. This run uses the full-stack destriped file and finds 60.

What this table shows:

- **N2V+RL gives the most compact masks** (z/xy 1.29, versus 1.72 raw and 1.46 for the current pipeline).
- **But Cellpose finds 7–9 fewer objects**, including 7 fewer of the large (≥500 voxel) ones.
- **The raw objects it misses are mostly small and dim** (median 169 voxels vs about 2500; intensity 1382 vs 2138).
- **This may be a model-input mismatch.** The stock Cellpose model was trained on images with ordinary noise, and N2V output is outside that distribution.
- **Validation is needed before switching.** A small annotated set is needed to tell whether these are false positives removed or real nuclei lost.

![Nucleus-rich crop in each variant](figures/n2v_compare.png)

## Full-stack run

The full 1182 × 2048 × 2048 stack was run through destripe → N2V → RL. One RL pass saved both the 10- and 20-iteration results.

| Step | Time |
| --- | --- |
| Load destriped stack | 7 s |
| N2V prediction (z-chunks of 128 planes + 32 context; model tiles 64×256×256 with 24×64×64 overlap) | 16.6 min |
| Write N2V stack | 1.3 min |
| RL, 10 and 20 iterations in one pass (112 tiles) | 29.7 min |
| Write both RL stacks | 2.6 min |
| **Total** | **50.4 min** (destriping adds 3 min if starting from raw) |

**Output checks:**

- No voxels clipped. Output maxima are 11757 (N2V), 25045 (RL10) and 27684 (RL20).
- On the test slab, the full-stack outputs agree with the benchmark regions to within 0.05% median in bright voxels, with p99 |difference| ≤ 1 count.
- Per-nucleus SNR measured directly on the full-stack files gives the same results as the benchmark regions:

| File | Median SNR | Paired change vs raw | Nuclei improved |
| --- | --- | --- | --- |
| Cam_right_00000_destriped_rl8um10it (current) | 18.71 | +11% | 74% |
| Cam_right_00000_destriped_n2v | 21.07 | +19% | 90% |
| Cam_right_00000_destriped_n2v_rl8um10it | 19.59 | +13% | 73% |
| Cam_right_00000_destriped_n2v_rl8um20it | 18.61 | +10% | 66% |

**Tiling insight:** CAREamics' default-style 32-plane tiles with 8 planes of overlap leave z seams of up to about 3 counts per plane, repeating every 24 planes. Tiles of 64 planes with 24 of overlap remove them: the output then matches larger tiles to within 0.02 counts, at the same speed. All numbers in this report use the seam-free tiling.

![Full-stack outputs across an RL tile corner](figures/full_stack_n2v_check.png)

## Recommendation

- **For intensity measurements, visualisation or spot detection:** use `Cam_right_00000_destriped_n2v_rl8um10it` (destripe → N2V → RL10). It has the best SNR–resolution balance and 4× lower noise than the current pipeline. Use the RL20 file when axial sharpness matters most.
- **For segmentation with the stock Cellpose model:** keep `Cam_right_00000_destriped_rl8um10it` until N2V+RL masks have been checked against a few hundred hand-annotated nuclei. Fine-tuning Cellpose on the N2V+RL data would address the input-distribution mismatch.
- **N2V alone** gives the largest SNR gain on bright nuclei but no resolution benefit and no help for dim nuclei.

## Caveats

- **One test slab and four blocks.** The SNR blocks are the same 174 bright EdU-positive nuclei as the main report; dim nuclei were not scored.
- **SNR measures contrast against variability, not fidelity.** N2V predicts each voxel from its neighbours, so it can remove fine real structure as well as noise. The structure-change metric (5% inside the brightest nuclei) bounds that effect but does not exclude it.
- **The plane-flicker gate is on the edge for N2V+RL.** The difference is 0.2% of background per plane and is not visible.
- **There is no segmentation ground truth.** The Cellpose differences could be gains or losses.

## Files and scripts

All of these are on the acquisition workstation, not in this repository.

| File | Contents |
| --- | --- |
| `edu/Cam_right_00000_destriped_n2v.lux.h5` | Destriped + N2V full stack |
| `edu/Cam_right_00000_destriped_n2v_rl8um10it.lux.h5` | **Recommended (non-segmentation):** destriped + N2V + RL 10 iterations |
| `edu/Cam_right_00000_destriped_n2v_rl8um20it.lux.h5` | Destriped + N2V + RL 20 iterations |
| `results/decon/n2v/n2v_bench.py` | Stages: noise autocorrelation, N2V training, benchmark variants, scoring |
| `results/decon/n2v/n2v_full.py` | Full-stack N2V + RL (`test` and `full` modes) |
| `results/decon/n2v/n2v_cellpose.py`, `lateral_ring.py`, `snr_full_stack.py` | Cellpose, lateral ring and full-stack SNR scoring |
| `results/decon/n2v/bench.json`, `cellpose_summary.json`, `snr_full_stack.json`, `flicker_full_stack.json`, `full_timing.json` | Results |
| `results/decon/n2v/models/n2v_{raw,destriped,rl}` | Trained CAREamics models |
