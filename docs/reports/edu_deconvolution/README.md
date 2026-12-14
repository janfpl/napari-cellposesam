# EdU light-sheet stack: deconvolution and destriping results

Dec 13, 2026

## Summary

The best pipeline is wavelet-FFT destriping followed by 10 iterations of plain Richardson-Lucy (RL) with a theoretical PSF assuming an 8 µm FWHM light sheet. It shortens nuclei along z by about a quarter, raises nucleus contrast against tissue by 11–20%, and processes the whole 1182 × 2048 × 2048 stack in 20 minutes.

| Measure | Raw | Best pipeline | Change |
| --- | --- | --- | --- |
| Axial FWHM of nuclei (median, µm) | 9.66 | 7.17 | −26% |
| Axial / lateral FWHM | 1.87 | 1.58 | −16% |
| Nucleus SNR against local tissue background (median over 174 nuclei) | 15.6 | 18.7 | +20% (paired per-nucleus median +11%; 74% of nuclei improve) |
| Nucleus / tissue contrast ratio | 2.66 | 3.12 | +17% |
| Cellpose 3D: median nucleus z extent (µm) | 12.0 | 9.0 | −25% |
| Cellpose 3D: nucleus z / xy aspect | 1.72 | 1.45 | −16% |
| Cellpose 3D: cells found in the test slab | 61 | 63 | +2 |
| Background stripes, z-streaks, plane flicker | reference | at or below raw | no new artifacts |
| Full-stack processing time | – | 20 min | 3 min destriping (CPU), 16 min RL (GPU) |

The gains are modest. Deconvolution makes nuclei more compact in z and easier to separate from tissue, but it does not reveal many more cells. Leonardo DeStripe, longer RL runs and RL with TV regularisation all scored worse; details follow.

**Follow-up: [Noise2Void denoising vs deconvolution vs both](n2v_denoising.md).** Adding N2V between destriping and RL (destripe → N2V → RL10) improves on this pipeline. On the same benchmarks:

- Median SNR rises to 19.6 (from 18.7).
- Pixel noise drops about 4×.
- Axial FWHM is 7.08 µm (from 7.23), with half the halo.
- 20 RL iterations become usable (axial FWHM 6.81 µm).

That full stack takes 50 min. Stock Cellpose finds 7–9 fewer objects on it, so the current file is still the one recommended for segmentation.

![Raw, destriped, previous RL-TV default and the recommended pipeline on the test slab](figures/recommended_vs_raw.png)

## Data, optics and PSF model

The light sheet, not the objective, sets the axial blur: the smallest bright objects measure about 1 µm FWHM laterally but 8 µm axially.

| Item | Value |
| --- | --- |
| File | `Cam_right_00000.lux.h5` (Luxendo MuVi-SPIM, 11.7 GB) |
| Stack | 1182 × 2048 × 2048 voxels, uint16, plus 2–16× pyramid levels |
| Voxel size (z, y, x) | 1.0008 × 0.325 × 0.325 µm |
| Channel | 561 nm excitation, dual-sided illumination along x |
| Detection | 20×, NA 1.0, immersion n = 1.56 |
| Emission wavelength | 0.60 µm (assumed; not in the metadata) |
| Background offset | 113 counts (0.5th percentile of the test ROI) |

The PSF is a scalar Fourier-optics widefield PSF (NA 1.0, n 1.56, λ 0.60 µm) multiplied by a Gaussian sheet profile along z. The sheet FWHM is the main free parameter.

Tests ran on a 256 × 512 × 512 ROI (origin z 496, y 768, x 304). Quantitative scoring used a 100-plane slab of it (ROI planes 40–140, 100 × 512 × 512). The metrics are:

- **Axial / lateral FWHM:** median over the 23 brightest nuclei peaks. It measures nucleus extent, which combines object size with blur, so it is not a true resolution figure.
- **Halo:** depth of the dark undershoot beside a nucleus along z, as a fraction of its peak.
- **Noise:** background high-pass standard deviation divided by median nucleus amplitude.
- **Stripe metrics**, each measuring roughness of the tissue background with nuclei excluded:
  - xy stripes: roughness across rows within a plane.
  - z-streaks: per-pixel camera pattern repeated through z.
  - Flicker: plane-to-plane intensity variation.

## Deconvolution methods tried

Of ten first-round methods, RL with the theoretical PSF gave the best balance of sharpening, halo and noise. RL-TV became the working default until the sweep showed that fewer iterations do better.

All methods ran on the ROI with a 6 µm sheet and n = 1.56, on the GPU in 256 px xy tiles while another job shared it. Scores are on the 100-plane slab.

| Method | Axial FWHM µm | Lateral FWHM µm | Halo | Noise | z-streak | Time on ROI, s | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Raw | 9.66 | 4.81 | 0.000 | 0.008 | 0.027 | – | reference |
| RL, 20 iterations | 8.27 | 4.54 | 0.010 | 0.007 | 0.041 | 5.7 | clean; best of round 1 |
| RL, 60 iterations | 8.44 | 4.42 | 0.014 | 0.016 | 0.073 | 17.1 | noisier, streaks amplified 2.7× |
| RL-TV, 60 iterations, TV 0.002 | 8.65 | 4.47 | 0.013 | 0.011 | 0.055 | 53.5 | visually best at the time; streaks 2× |
| Blind RL (PSF re-estimated, then RL 60) | 8.59 | 4.43 | 0.013 | 0.019 | 0.077 | 16.8 | no gain over theory PSF |
| Biggs-Andrews accelerated RL, 30 iterations | 7.36 | 3.19 | 0.022 | 0.049 | 0.257 | 10.6 | over-sharpened, very noisy |
| Projected Landweber, 60 iterations | 8.70 | 4.41 | 0.037 | 0.025 | 0.101 | 17.1 | halos and noise |
| Wiener (theory PSF) | 8.59 | 4.40 | 0.031 | 0.021 | 0.084 | 0.3 | halos, noise |
| Tikhonov-Miller (Laplacian) | 8.59 | 4.54 | 0.048 | 0.005 | 0.045 | 0.3 | strongest halos |
| Wiener (measured PSF) | 7.99 | 4.06 | 0.037 | 0.001 | 0.048 | 0.2 | ringing |
| RL 40 (measured PSF) | 4.54 | 2.66 | 0.012 | 0.000 | 0.030 | 11.3 | breaks nuclei into blobs; numbers misleading |

The measured PSF, averaged from the 40 smallest bright spots, is about nucleus-sized. Deconvolving with it shrinks every nucleus to a few voxels, so its small FWHM is an artifact, not resolution.

The sheet width was checked by eye. A 6 µm FWHM matched best, while 10 µm (the initial thickness estimate, taken as full width) left dark halos around nuclei.

## Stripe correction

Wavelet-FFT destriping removes about 19% of the z-streaks and 29% of the in-plane stripes in seconds. Leonardo DeStripe made every stripe measure worse on this data.

The stack has three stripe artifacts:

- **z-streaks:** the camera's per-pixel fixed pattern, repeated in every plane. RL amplifies these.
- **Plane-to-plane flicker:** about 4% intensity variation between planes.
- **In-plane stripes:** weak absorption stripes along the illumination axis.

Three methods were tested from the Leonardo paper's comparison ([bioRxiv 2025.10.26.684661](https://www.biorxiv.org/content/10.1101/2025.10.26.684661v1.full)):

- **Leonardo DeStripe:** leonardo_toolset 1.1.1, GPU.
- **Wavelet-FFT:** Münch et al., run in the log domain.
- **VSNR:** pyvsnr with a Gabor stripe filter.

Each method was run in three orientations: XY planes, XZ slices for the z-streaks, and XZ slices for flicker.

### Effect on the 100-plane slab, before deconvolution

| Input | z-streak | xy stripe | Flicker | Time for the slab |
| --- | --- | --- | --- | --- |
| Raw | 0.0268 | 0.0067 | 0.0017 | – |
| Wavelet-FFT, best settings, 3 passes | **0.0218** | **0.0048** | 0.0012 | 7 s (CPU) |
| VSNR, best settings, 3 passes | 0.0237 | 0.0061 | **0.0010** | 46 s (CPU) |
| Leonardo, XY only, 100 epochs | 0.0270 | 0.0066 | 0.0107 | 19 min (GPU) |
| Leonardo, XY + XZ fixed pattern | 0.0438 | 0.0320 | 0.0107 | 45 min |
| Leonardo, all 3 passes | 0.0499 | 0.0414 | 0.0027 | 70 min |

Best settings from the per-orientation grid search, chosen as the lowest stripe score that alters nuclei by at most 2%:

- **Wavelet-FFT:** sym8, level 3, σ 4 for XY and XZ-vertical; db10, level 3, σ 2 for XZ-horizontal. Nuclei changed by 1.4–2.0%.
- **VSNR:** noise level 5, β 10, 20–50 iterations. Nuclei changed by 0.3–0.9%.

![Destriping variants followed by RL-TV, 50 µm MIPs with XZ/YZ projections](figures/destripe_compare_ortho.png)

![Single XZ slice through each destriping variant](figures/destripe_compare_xz.png)

### Why Leonardo was dropped

- **No stripe reduction:** in XY, no tested setting got below the raw stripe score of 0.005. In XZ it made stripes worse (0.014 → 0.018–0.023).
- **It alters nuclei:** the change was 11% at the 100 epochs used, 3% at 200–300 epochs and 44% at 50 epochs. The other methods stay under 2%.
- **Unstable at short training:** 100 and 300 epochs differ by 2.8× the size of the 300-epoch correction itself. No other hyper-parameter (17 tested) brought the change under 3%.
- **Too slow:** at 300 epochs the XY pass alone would take about 90 h on the full stack, and the XZ passes about 240 h more.
- **It worsens deconvolution:** RL on Leonardo output (all three passes) gives z-streak 0.06–0.19 and xy stripe 0.06–0.17.
- **Failures:** `resample_ratio=2` crashes on 512 px planes.

## Parameter sweep

A short RL run with a wider assumed sheet beats a long, regularised run: 8 µm at 10 iterations shortens nuclei to 7.2 µm axially, against 8.65 µm for the previous 6 µm / TV 0.002 / 60-iteration default.

![Axial FWHM against halo for each sheet width, 10 to 150 RL iterations](figures/sweep_tradeoff.png)

*Source: `sweep/B1_results.json` · RL on the raw 100-plane slab, TV 0, 7 sheet widths × 6 iteration counts.*

The sweep ran RL on the raw slab for 7 sheet widths (3–10 µm FWHM), 6 TV weights (0–0.01) and checkpoints at 10–150 iterations: 252 settings. A setting passed if the halo stayed ≤ 0.015 and background noise ≤ 2× raw. The halo limit was set from the earlier visual check, where 6 µm (halo about 0.013) looked clean and 10 µm (0.025–0.03) showed dark halos.

- **More iterations do not help:** past 10–20 iterations the axial FWHM stops falling while halo, noise and z-streaks keep rising. At 60 iterations z-streaks are 2.2–2.6× raw.
- **TV barely matters at 10 iterations:** TV 0 to 0.001 changes the axial FWHM by under 0.1 µm. TV only pays off in long runs, where it holds noise down at the cost of sharpening.
- **The best settings for each input were then re-run on every destriped input.** Wavelet-FFT input gave the lowest stripe scores at the same sharpening: 8 µm, 10 iterations, TV 0 reached axial FWHM 7.17 µm, halo 0.013, noise 0.002, and z-streak 0.027, matching raw.

![Axial FWHM and halo against iterations, TV 0.002](figures/sweep_iterations.png)

## Full-stack run and processing time

The whole 1182 × 2048 × 2048 stack (5.0 billion voxels) was destriped and deconvolved in 20.2 minutes on one workstation, with deconvolution taking three quarters of the time.

| Step | Time | Hardware |
| --- | --- | --- |
| Load `Data` into RAM (float32, 20 GB) | 8 s | NVMe disk, 256 GB RAM |
| Wavelet-FFT, XY pass (1182 planes) | 48 s | CPU, 44 worker processes |
| Wavelet-FFT, XZ-vertical pass (2048 slices) | 60 s | CPU |
| Wavelet-FFT, XZ-horizontal pass (2048 slices) | 56 s | CPU |
| Write destriped HDF5 with pyramid | 64 s | – |
| RL, 8 µm sheet, 10 iterations, 112 tiles of 192 × 512 × 512 (+32 voxel overlap) | 15.3 min | RTX 3070, 8 GB |
| Write deconvolved HDF5 with pyramid | 38 s | – |
| **Total** | **20.2 min** | |

- **RL speed varied:** tiles ran at about 3 s each at first, then about 8.5 s once GPU memory filled (7.8 of 8 GB). Smaller tiles, or a GPU with more memory, would likely bring RL under 10 minutes.
- **Tiling is seamless:** on the test slab, tiled and untiled RL differed by at most 8 counts on peaks of 21,000. No seams are visible at tile corners in the full stack.
- **Intensities stay in range:** the deconvolved maximum is 26,003 counts, against 12,122 in raw. No voxels were clipped to uint16.
- **Alternatives are far slower:** Leonardo DeStripe at 300 epochs would take about 90 h for the XY pass and 240 h more for the XZ passes. The previous RL-TV default (60 iterations with TV) does about 6–7× the GPU work of the chosen run, roughly 1.5–2 h for the full stack (estimate, not run).
- **Each output file is 11.7 GB**, the same size as the raw file: uint16, uncompressed, with 64³ chunks and the 2–16× pyramid.

![Full stack: raw, destriped and destriped + RL across a tile corner (red dotted lines mark tile edges)](figures/full_stack_check.png)

## Quantified benefits

Deconvolution gives nuclei sharper z boundaries and better contrast against tissue. The gain is largest for the dimmest nuclei, which are the hardest to segment.

### Contrast against tissue background

Each nucleus was scored against a shell of tissue 2–6 µm around it, with other nuclei excluded. Nuclei and tissue were masked once, on raw data, so all versions are scored on the same voxels.

![SNR of each nucleus against local tissue, raw vs destriped + RL](figures/snr_per_nucleus.png)

*Source: `results/decon/snr_tissue_rows.json` · full stack, 4 blocks of 80 × 768 × 768 voxels inside tissue.*

| Component (median over nuclei) | Raw | Destriped | Destriped + RL |
| --- | --- | --- | --- |
| Nucleus signal above tissue (counts) | 797 | 784 | 984 (+23%) |
| Tissue background level (counts) | 465 | 466 | 455 |
| Tissue background std, total (counts) | 52.5 | 52.5 | 59.9 (+14%) |
| Tissue background pixel noise, high-pass std (counts) | 27.7 | 27.2 | 13.5 (−51%) |
| SNR against pixel noise only | 27 | 28 | 71 |

- **The net gain is +11 to +20%:** RL concentrates nucleus signal (+23%) but also sharpens tissue texture, which raises the background spread by 14%.
- **Don't read the pixel-noise SNR as the benefit:** its 2.6× rise comes from 10 RL iterations acting as a smoothing filter. Tissue texture, not pixel noise, limits telling nuclei from tissue.
- **Destriping alone changes nothing inside tissue:** stripes are small there compared with tissue texture. Its benefit is in sparse background and in the XZ views.

### Axial extent on the test slab

| Pipeline | Axial FWHM µm | Lateral FWHM µm | Axial / lateral | Halo |
| --- | --- | --- | --- | --- |
| Raw | 9.66 | 4.81 | 1.87 | 0.000 |
| Wavelet-FFT only | 9.54 | 4.86 | 1.92 | 0.000 |
| Previous default: RL-TV 6 µm, TV 0.002, 60 it | 8.65 | 4.47 | 1.93 | 0.013 |
| Wavelet-FFT, then previous default | 8.50 | 4.60 | 1.73 | 0.013 |
| Raw, then RL 8 µm, 10 it | 7.20 | 4.37 | 1.64 | 0.013 |
| **Wavelet-FFT, then RL 8 µm, 10 it (chosen)** | **7.17** | **4.28** | **1.58** | 0.013 |

Lateral FWHM also shrinks slightly (4.81 → 4.28 µm, −11%), so the axial gain is not bought by blurring in xy.

### Cellpose 3D on the test slab

Cellpose (default model, anisotropy 3.08) was run on the 100-plane slab, raw and on the four best-ranked deconvolved versions.

| Input | Cells | Median z extent µm | Median xy diameter µm | z / xy | Run time, s |
| --- | --- | --- | --- | --- | --- |
| Raw | 61 | 12.0 | 6.3 | 1.72 | 353 |
| Wavelet-FFT, then RL 8 µm, 10 it, TV 0 | 63 | 9.0 | 6.3 | 1.45 | 353 |
| Wavelet-FFT, then RL 8 µm, 10 it, TV 0.0005 | 63 | 9.0 | 6.3 | 1.45 | 354 |
| Wavelet-FFT, then RL 8 µm, 10 it, TV 0.001 | 64 | 9.0 | 6.2 | 1.45 | 354 |
| Raw, then RL 8 µm, 10 it, TV 0.0005 | 62 | 9.0 | 6.3 | 1.44 | 354 |

Segmented nuclei become 25% shorter in z while their xy size is unchanged, so the masks are closer to the true nucleus shape. Cell count rises by only 2–3 out of 61. Cellpose run time is unaffected.

## Caveats and open questions

The numbers rest on one 100-plane test slab and four tissue blocks, and on a few assumed optical parameters.

- **The 8 µm sheet width was chosen by the sweep, not measured.** 10 iterations stops RL early, which acts as regularisation, so this setting should not be read as a measurement of the true sheet thickness.
- **The halo limit of 0.015 is a judgement call** based on how 6 µm and 10 µm results looked. With a looser limit of 0.05, the sweep would have chosen a 10 µm sheet. The chosen output still shows a slight dark undershoot beside the brightest nuclei in XZ.
- **Axial FWHM measures nucleus extent,** which mixes object size with blur. It is not a true resolution figure.
- **SNR covers bright EdU-positive nuclei only.** These were found by threshold at 1.5× the local tissue level, so dim nuclei were not scored.
- **Background clipping:** subtracting 113 counts sets most voxels outside tissue (raw 102–108) to zero, with sparse speckle. Inside tissue this has no effect.
- **Cellpose was compared only on the test slab** (61 cells). The deconvolved stack has not yet been segmented end to end with the production pipeline.
- **Emission wavelength is assumed** to be 0.60 µm; the file metadata has none.
- **Open question:** whether the 25% shorter z extent of nuclei improves downstream counts or volumes. This needs a ground-truth comparison, for example manual annotation of a few hundred nuclei.

## Files and scripts

The analysis ran on the acquisition workstation; data and scripts live there under `D:\cellpose` and are not part of this repository. Scripts ran in a separate venv that reuses the cellpose venv's torch.

| File | Contents |
| --- | --- |
| `edu/Cam_right_00000_destriped_rl8um10it.lux.h5` | **Final output:** destriped and deconvolved stack, Luxendo layout with pyramid; background 113 added back |
| `edu/Cam_right_00000_destriped.lux.h5` | Destriped stack only |
| `edu/Cam_right_00000_destriped_n2v_rl8um10it.lux.h5` and the other `_n2v` files | Destripe → N2V → RL outputs; see [n2v_denoising.md](n2v_denoising.md) |
| `results/decon/full_stack.py` | Full-stack pipeline (`full` mode); `test` mode checks it against the sweep |
| `results/decon/full_stack.log` | Timings of the full run |
| `results/decon/sweep/sweep.py`, `sweep_report.md` | Parameter sweep (stages A–R) and its full report |
| `results/decon/decon.py`, `sheet6_n1.56/` | First-round ten-method comparison and renders |
| `results/decon/first_round_metrics.json` | Sweep metrics applied to the first-round methods |
| `results/decon/destripe_leo.py`, `destripe_baselines.py` | Leonardo, wavelet-FFT and VSNR runs on the slab |
| `results/decon/snr_tissue.py`, `snr_tissue.json`, `snr_tissue_rows.json` | Per-nucleus SNR measurement and results |
