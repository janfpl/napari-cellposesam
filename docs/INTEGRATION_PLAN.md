# Light-sheet analysis suite: integration plan

*Survey of the 13 repositories in this workspace, 2026-12-20. Revised the same day with your answers to the ten blocking questions (§1.1), a survey of segmentation models (§4.4.1) and a KLB vs 7-Zip measurement (§4.15.1). Revised again with your answers to questions 11–15: whole brains, storage, archive scope, Imaris File Converter and the EdU benchmark. The EdU evaluation protocol is a separate file, [EDU_MODEL_EVALUATION_PROTOCOL.md](EDU_MODEL_EVALUATION_PROTOCOL.md). The plan itself changed no code. The protocol's first four helpers were written afterwards, on 2026-12-21, in napari-cellposesam's `scripts/`. This file and the protocol are kept in `napari-cellposesam/docs/`. File references are relative to the folder that holds the repositories.*

**Contents:**
1. Summary and decisions
2. What exists today
3. Target workflow
4. Requirement by requirement: what exists, what's missing, what to build
5. Problems found in the current code
6. Cross-cutting gaps
7. Proposed architecture
8. Feature suggestions beyond the brief
9. Roadmap
10. Open questions

---

## 1. Summary and decisions

**Most of the building blocks already exist, and several are mature.** shifter, napari-luxendo, napari-cellposesam, CellposeAgent and the napari-animation fork each cover a large part of the brief, and some pieces are already validated: the cluster's stitching and lossless tissue masking, shifter's exact streaming pyramids, napari-luxendo's reader, and colabel's threshold statistics. What's missing is mostly the connective tissue between them:

- **No shared core.** `.lux.h5` is parsed in seven places, tissue masks are computed three ways, low-resolution-while-navigating exists three times, and there are two distributed segmentation paths. They use different conventions: "pyramid level" means three different things, and napari-luxendo places data in sample space while everything else uses voxel size only.
- **Nothing carries a sample from one tool to the next.** Each tool writes its own sidecar (`correction_metadata.json`, `job.json`, `params.json`, `run_params.json`, `luxendo_export.json`), and none reads the others'.
- **Tuning in napari doesn't predict the cluster.** The widget segments full resolution with per-ROI normalization; the cluster segments level 2 with fixed whole-volume normalization.

**Functional gaps against the brief**, roughly largest first:

1. A napari-native loop for annotation, training, evaluation and model publication. Today: the Cellpose GUI on exported crops, plus command lines.
2. A model registry the nodes can use. Today: a free-text `--model` path, and node checks that only know `cpsam_v2`.
3. A cell inspector: arrow keys, pan to the cell, ortho reslices with crosshairs, verdicts.
4. A distributed multi-channel measurement stage. The cluster's `cells.csv` holds one channel's mean intensity; co-label, shape, classification and density all depend on this stage.
5. Whole-sample density maps.
6. A second segmentation engine. Only Cellpose runs in napari-cellposesam and on the cluster. µSAM2, one of the two models you're most interested in, has no route to either.
7. A KLB archive that stores the data once. Today the folder bundle also stores a ZIP of the original files.

Standalone `.ims` files are no longer a gap: Imaris File Converter makes them from the companion header (§4.15).

**Agreed shape (Q9):** separate repositories, plus one new core package (I/O, conventions, masks, recipes, measurement, statistics, sample manifest) used by three front ends:

- napari: the existing plugins plus one workflow plugin;
- the cluster: new CellposeAgent job types;
- command lines.

A per-sample manifest records what was done to each sample and where its outputs are.

### 1.1 Decisions from your answers

| # | Question | Your answer | What it changes |
|---|---|---|---|
| 1 | Data scale | Up to 3–4 channels, 300–400 GB per channel | Up to about 1.6 TB per sample. Nothing may load a whole channel: every stage reads blocks or crops, labels get a pyramid, cell tables move to Parquet, and I/O-heavy jobs are placed by link speed (§6.6). I assume one timepoint per sample |
| 2 | Targets | Whole cells or nuclei. Co-labels usually fill the cell, sometimes only the nucleus; case by case | `measure` computes every channel in several compartments (whole mask, core, expanded, ring, shell), and each analysis picks one per channel (§4.10). Whole brains and atlas registration come later (Q11) |
| 3 | Chromatic shifts | Apply at read time; write them out later if needed | Virtual shifts are the default. shifter's corrections are whole-voxel (`_shift_slab_xy(slab, sy: int, sx: int)`, `shifter/shifter/export_engine.py:198`; landmarks are "whole voxels only"), so applying them at read time is exact. Baking becomes an on-demand job |
| 4 | Reader and placement | Build from napari-luxendo and shifter; voxel size is fine | One core reader. World coordinates are index × voxel size everywhere. napari-luxendo's sample-space default is switched off in the suite, which resolves P13 |
| 5 | Models | Most interested in micro-sam 2 and Cellpose-SAM 2 | §4.4.1 lists the options. µSAM2 becomes a second engine, in napari, on the nodes and in the registry. "Cellpose-SAM 2" is `cpsam_v2`, which the cluster already runs |
| 6 | Annotation | One annotator; napari preferred | An Annotation dock in napari with µSAM2 prompts. Annotate 3D sub-volumes that serve both engines. With one annotator, self-agreement replaces inter-annotator agreement as the ceiling (§4.5) |
| 7 | KLB | Identical pixels and metadata; must restore to `.lux.h5` | Drop the duplicate ZIP (P1). Restore through the codec's existing layer path and verify each dataset. I measured KLB against 7-Zip (§4.15.1) |
| 8 | Standalone `.ims` | Convenience only; Imaris File Converter is available | No `.ims` writer gets built. Every output folder gets a valid companion header, which the converter already reads (`shifter/shifter/fix_headers.py` exists for that) |
| 9 | Repositories | My recommendation | Separate repositories; a new core package; a new workflow plugin for the inspector and analysis docks; a small suite package that pins versions. Retire napari-luxendo-image, the cellfinder fork and `segment-distributed` |
| 10 | Network | 10 Gb/s to most nodes, 1 Gb/s to some | Segmentation is compute-bound (one GPU reads under 1 MB/s, `CellposeAgent/code/README.md`), so any node segments. Full-resolution measurement and exports go to the Hive or 10 Gb/s nodes. KLB archiving is CPU-bound, so it runs anywhere. The shared limits are the Hive's two 10 GbE links and how fast the RAID serves many readers at once (Q12, §6.6) |
| — | GPUs | RTX 3070 (8 GB), RTX 5070 (12 GB), RTX 4000 Ada (20 GB) | µSAM2 and Cellpose inference on every node. Fine-tuning on the 20 GB card, with checkpoints, because idle nodes get pre-empted (§4.4.1) |
| 11 | Whole brains | Not for now, but in the future | No atlas registration in the current phases. It becomes a later phase (§8 item 12, phase 8 in §9) |
| 12 | Storage | A 24-drive HDD RAID6, connected to the Hive by mini-SAS; the Hive reaches the switch over two 10 GbE links | The Hive is the file server. Jobs on the Hive read the RAID directly. Every other node shares the Hive's two links: about 2.2 GB/s at most in total. Many readers at once make the disks seek, so I/O-heavy jobs run up to a measured limit (§6.6) |
| 13 | Archive scope | Only raw data needs compressing | KLB archives cover the raw camera stacks only. Expect about 2–3 : 1 (§4.15.1). An original is deleted only after a verified restore (§4.15) |
| 14 | Imaris File Converter from a command line | Probably not | No `ims_convert` job. Conversion stays a manual step, from the companion headers |
| 15 | First benchmark | An EdU stain you will annotate. You want a protocol for evaluating Cellpose-SAM and µSAM2 | [EDU_MODEL_EVALUATION_PROTOCOL.md](EDU_MODEL_EVALUATION_PROTOCOL.md). It also tests full resolution against level 2, on raw data (phase 4a) |
| — | Deconvolution | Low priority; settle its settings once the pipeline works | Left out of the first benchmark and the first pipeline. The EdU ground truth can test it later without new annotation (Q19) |

---

## 2. What exists today

| Repo | What it does | State | Role in the integrated workflow |
|---|---|---|---|
| **shifter** | Chromatic-shift GUI and headless batch. Lazy `.lux.h5` and BigTIFF loaders. Low-res while navigating (zoom, pan, Z; companion levels held in RAM). Ortho preview panel with crosshairs. Six translation registrations plus deformable deeds. Exact streaming integer pyramids (numba). Companion `.ims`/BDV header rewriting. Raw tile → `landmarks.lmvx.json` for the Luxendo Image Processor | Most active repo (119 commits, last 2026-12-19); 18 test files; no CI | Chromatic QC and correction; source of the progressive display, ortho panel, pyramid writer and TIFF loader |
| **napari-luxendo** | The most complete Luxendo reader: main files, mosaics, multiview, time series, Luxendo `.ims` headers, BDV. Sample-space affines, memory-mapped direct reads, Z-scroll preview, on-demand display pyramids for un-pyramided raw data. Export to `.lux.h5`, BigTIFF, OME-TIFF and JPEG with spec-ordered metadata | 38 commits in October 2026; CI; 14 test files | Basis of the canonical reader and writer |
| **napari-luxendo-image** | Minimal reader skeleton (2 commits) | Stale | Retire |
| **luxendo-image** | The `.lux.h5` format spec and an example metadata JSON | Reference | Spec for metadata and provenance |
| **napari-imaris-loader** | Native `.ims` reader (via `imaris-ims-file-reader`), resolution cap, progressive loading, read cache | Legacy npe1 plugin engine; CI | `.ims` reading, to be absorbed into the core reader |
| **napari-cellposesam** | Cellpose-SAM, Cellpose3 and CPDINO in napari; ROI segmentation; tile progress. **Cell groups:** measure, gate, random-forest classes, multi-image training, stepping through uncertain cells, sessions. **colabel-cells:** mask-free nuclear co-labelling with calibrated thresholds, κ and Wilson intervals. `scripts/cellpose_pipeline.py`: make-crops, train, evaluate, segment, to-zarr, make-mask, segment-distributed, segment-spots, cellfinder, quantify | Active (last 2026-12-18); CI | Segmentation lab and per-cell analysis |
| **CellposeAgent** | Idle-GPU cluster over the Hive share. Planner (tissue mask, cost-based block size, fixed normalization), worker, stitching merge, node agent with pre-emption, dashboard (nodes, jobs, submit, history), four-stage deconvolution, live tests | New (2026-12-17/18); running on the Hive and one node | Distributed execution engine |
| **napari-animation** (fork) | Imaris-style scenes: clipping planes, ortho slicer (projection or clip), scroll-throughs. Keyframes saved with source paths. Render presets up to 4K, prefetch, H5 process lanes, Luxendo folder import | Last 2026-10-17; CI; 44 test files | Movies |
| **KLBLuxendo** | KLB C++ source with Java and Matlab wrappers. Pure-Python codec and Tk GUI that bundle Luxendo folders: one KLB per `Data*` level, metadata sidecars, other files zipped, restore to `.lux.h5`, MD5 compare | April 2026; 1 Python test file | Archive |
| **cellfinder** | 2020 fork (v0.3.8) | Stale. The current BrainGlobe cellfinder is already callable from `cellpose_pipeline.py cellfinder` | Reference only |
| **cellfinder_data_analysis** | 2021 atlas-space scripts: Allen 10 µm atlas, region counts, ipsi/contra, AP-axis KDE, distance from injection, brainrender figures; hard-coded paths | Reference | Shows the analyses you've run before |
| **micro-sam** | Unmodified upstream at 1.7.5 (February 2026), based on SAM1. µSAM2 (2.0.x, based on SAM2) was released in November and December 2026, after this fork was made | — | As µSAM2: the second segmentation engine and the 3D annotation tool. The fork needs updating or replacing with the released package |
| **rdmpy** | Unmodified upstream (ring and sheet deconvolution) | — | Optional: alternative deconvolution |

---

## 3. Target workflow

```mermaid
flowchart LR
  R["Raw camera stacks<br/>(raw/ folder)"] --> F["Luxendo fusion<br/>(processed .lux.h5 + .ims header)"] --> I["1 Ingest & QC<br/>register sample, thumbnails,<br/>tissue mask"]
  I --> S{"2 Chromatic check<br/>shift needed?"}
  S -- "no, or virtual shift" --> E
  S -- "bake in" --> SH["shifter export"] --> E
  E["3 Explore in napari<br/>lux / ims / tif, low-res nav"] --> L["4 Segmentation lab<br/>ROIs × models (Cellpose, µSAM2),<br/>annotate, train, evaluate"]
  L --> M["5 Publish model<br/>registry → nodes"]
  M --> C["6 Cluster run<br/>segment → merge →<br/>measure → label pyramid"]
  C --> V["7 Inspect & validate<br/>cell inspector, review stats"]
  V --> A["8 Analyze<br/>co-label, shape, classes, density"]
  A --> P["9 Figures & movies"]
  R --> K["10 Archive, raw data only<br/>KLB; restore verified<br/>before deletion"]
  V -. "corrections become training data" .-> L
```

| Stage | Runs where | Main existing code | Writes to the sample manifest |
|---|---|---|---|
| 1 Ingest & QC | Hive | napari-luxendo reader, `make-mask` | Sample ID, channels, voxel size, pyramid levels, mask and QC image |
| 2 Chromatic check | Hive | `shifter.headless` | Measured shifts, confidence, decision (none, virtual or baked) |
| 3 Explore | Workstation | napari-luxendo, napari-imaris-loader, shifter `progressive.py` | ROI bookmarks |
| 4 Segmentation lab | Workstation, plus the 20 GB node for training | napari-cellposesam widget, `train`, `evaluate`, `make-crops`; µSAM2's napari annotator | Training sets, candidate models, ROI scores |
| 5 Publish model | Hive | (new) | Engine, model name, version, hash |
| 6 Cluster run | Nodes (segmentation on any node; I/O-heavy stages on the Hive or 10 Gb/s nodes) | CellposeAgent `plan`, `worker`, `merge`; a µSAM2 worker (new) | Job IDs, recipe, outputs |
| 7 Inspect & validate | Workstation | Cell groups stepping, colabel review, shifter `mip_panel.py` | Review rounds, precision and recall |
| 8 Analyze | Workstation and nodes | colabel, `quantify`, `classify_cells` | Tables, thresholds, classifier |
| 9 Figures & movies | Workstation or a GPU node | napari-animation | Movie and figure paths |
| 10 Archive (raw data only) | Any node, one raw stack per job (compression is CPU-bound) | KLBLuxendo | Archive paths, verification hashes, verified restore |

---

## 4. Requirement by requirement

Rough sizes: **S** days, **M** one to three weeks, **L** more.

### 4.1 Load `.lux.h5`, `.ims` and `.tif` lazily

- **Exists.**
  - `.lux.h5`: seven readers. shifter `H5Loader`, napari-luxendo, napari-cellposesam `_luxendo.py` (a port of shifter's), napari-animation `luxendo.py`, CellposeAgent `common.Source`, the KLB codec, napari-luxendo-image.
  - `.ims`: napari-imaris-loader (native files); napari-luxendo (Luxendo link headers only); CellposeAgent (`ResolutionLevel N`, true size from attributes).
  - TIFF: shifter `BigTIFFLoader`, lazy through `tifffile` `aszarr`, single level.
- **Gaps.**
  - No one reader opens all three formats.
  - TIFF has no pyramid, so large TIFFs browse slowly.
  - The cluster doesn't accept TIFF: `describe_input` handles h5, ims and zarr only.
  - Several plugins claim the same files, so napari asks which reader to use.
- **Decided (Q4).** Build the core reader from napari-luxendo (the superset) plus shifter's pieces: the TIFF loader, the progressive display and the pyramid writer. Place everything by voxel size × index. Luxendo's `affine_to_sample` is kept as metadata but not applied.
- **Build (L).**
  - A core `open_volume(path)` that returns one `Volume` object for `.lux.h5` (flat, main and mosaic), `.ims`, TIFF/OME-TIFF and OME-Zarr. It carries the levels with their factors, voxel size in µm, channel name and colour, metadata, source path, and any virtual shift (4.3).
  - One napari reader contribution on top of it.
  - napari-luxendo's display-pyramid cache (`_preview_cache.py`) extended to TIFF and to H5 without pyramids.
  - The cluster reads through the same core, so TIFF works there too (or gets converted to OME-Zarr at submission).

### 4.2 Low resolution while panning and zooming

- **Exists.**
  - shifter `progressive.py` covers zoom, pan and Z. It holds companion levels in RAM (up to 512 MiB per channel) and refines asynchronously. It was adapted from napari-imaris-loader's progressive widget.
  - napari-luxendo `_scroll.py` covers the Z and time sliders only; `_center.py` centres coarse levels over full resolution.
- **Gaps.** Three implementations, each tied to its own plugin. Only shifter's covers pan and zoom, and none applies to label layers.
- **Build (M).** One progressive-display controller in the core napari layer, for any multiscale image or label layer. Build it from shifter's controller, napari-luxendo's centring and its preview cache.

### 4.3 Chromatic shift, only when it's needed

- **Exists.**
  - shifter's GUI and headless mode, including fixed shifts for whole batches.
  - Raw tile → landmarks, so the Image Processor corrects during fusion.
  - `correction_metadata.json`.
  - colabel accepts `--offset CH=DZ,DY,DX`.
  - shifter's *Show shifts in the main view* already displays shifts as layer offsets, without resampling.
- **Gaps.**
  - Nothing decides whether a shift is needed.
  - A shifted export keeps the original filenames and copies the embedded metadata verbatim (`shifter/shifter/export_engine.py:801-804`). Once a file leaves its `_shifted` folder, it can't be told from an unshifted one.
  - No downstream tool reads `correction_metadata.json`.
  - Every export rewrites the whole dataset, even for whole-voxel shifts.
- **Decided (Q3):** measure at ingest, apply at read time, write corrected files only on demand.
- **Build (M).**
  1. **Measure at ingest.** Run the headless registration in measure-only mode; its automatic ROI is already a thin 2-voxel slab. Record shifts and confidence in the manifest, with a rule such as "act if any |shift| ≥ 1 voxel at confidence above X".
  2. **Virtual shifts.** Apply the offset when reading: as a layer `translate` in napari, and as an index offset in the cluster's block reads. Every correction shifter writes is whole-voxel (the export shifts by integers, `export_engine.py:198`), so this reproduces a baked export exactly and writes nothing. Segmenting one channel needs no shift at all; measuring other channels against it does. The one exception is the GUI's deformable (deeds) ROI correction, which is sub-voxel and stays a baked export.
  3. **Bake in only when needed.** Use shifter's export as a queue job only when an outside tool needs corrected files (Imaris, for example). Archives keep the unshifted data plus the shift record, which restores to the same result.
  4. **Stamp baked files.** Add shifter to `processingInformation.sources` and record the shift as provenance. Don't record it as a transform in `affine_to_sample`: napari-luxendo applies that chain, so the shift would be applied a second time.

### 4.4 Choose among models and evaluate them in small ROIs

- **Exists.**
  - The widget lists the cellpose 4 built-ins, Cellpose3 models (fetched into a private copy), CPDINO, and one custom-model path.
  - ROI segmentation reads only the rectangle and plane range, and places the results in full-image coordinates.
  - The command-line `evaluate` scores AP@0.5/0.75/0.9, precision, recall and errors per true object. It accepts a second annotator's labels as the reference.
- **Gaps.**
  - One model per run, with no side-by-side comparison and no metrics in napari.
  - Models aren't discoverable: there's one path field.
  - **ROI results don't predict cluster results.** The widget segments level 0 (`napari-cellposesam/napari_cellposesam/_dock_widget.py:63`) with cellpose's per-image percentile normalization: no `normalize` argument is passed (`:228-239`). The cluster defaults to `--level 2` (`CellposeAgent/code/plan.py:88`) with a fixed whole-volume `[low, high]` (`--norm auto`, `:100`). On the EdU test ROI the two happened to be close ([110, 772] vs [116, 796]); in a dim or bright region they won't be.
  - ROIs aren't saved, so the same test regions can't be rerun against the next model.
- **Build (L): a Segmentation lab dock.**
  - Multi-select models from the registry (4.6).
  - **ROI bookmarks** per sample: named and tagged (dense, sparse, dim, bright, edge, artefact), and saved in the manifest.
  - A **models × ROIs run matrix**, locally or as a cluster `benchmark` job. Results appear as layers in a grid, with a metrics table for every ROI that has ground truth (reusing `evaluate`'s matching).
  - A **cluster-parity mode** that runs exactly the job recipe: same level, normalization values, anisotropy, thresholds and minimum size.
  - **Submit this recipe for the whole sample**, from the dock.

#### 4.4.1 Model options (Q5)

"Cellpose-SAM 2" is `cpsam_v2`: the Cellpose-SAM model updated in cellpose 4.2 (June 2026). It uses the same SAM ViT-L backbone as `cpsam`, retrained to produce fewer spurious masks in low-contrast regions, and it's the default your pipeline and cluster already run. No Cellpose model is built on SAM2. "micro-sam 2" is µSAM2 (`micro_sam` 2.0.0 on 18 November 2026, 2.0.2 on 2 December), which is built on SAM2.

| Model | Package (latest) | What it is | 3D | Fine-tune | In your tools today |
|---|---|---|---|---|---|
| **`cpsam_v2`** | cellpose 4.2.1.1 | Cellpose-SAM v2 (ViT-L). The current default | `do_3D` (three orientations), or 2D per plane + stitching | Yes: `train_seg`, your `train` command | Plugin and cluster (default) |
| `cpsam` | cellpose 4.2.1.1 | The original Cellpose-SAM (2025) | As above | Yes | Plugin; cluster by name |
| `cpdino`, `cpdino-vitb` | cellpose 4.2.1.1 | Cellpose on DINOv3 backbones; needs the `dinov3` package (the widget offers to install it) | As above | Yes | Plugin only |
| `cyto3`, `nuclei` and other Cellpose3 models | cellpose 3.1.1.3 (the plugin's private copy) | Smaller, older, fast baselines | As above | Yes | Plugin only |
| **µSAM2 `hvit_t/s/b/l_cells`** | micro_sam 2.0.2 | SAM2 (Hiera encoders, tiny → large) trained for cells and nuclei in light microscopy (and cells in EM), on annotations of more than 23 million cells and nuclei in 2D and 3D, including light-sheet data. Automatic modes: **AIS** (decoder + watershed, fast) and **APG** (prompts generated from the decoder, more accurate, slower). Also interactive point, box and mask prompts that propagate through Z | Native: depth is handled like video time, with tiled processing and Z halos | Yes, including a LoRA/PEFT path. The preprint says training takes "dozens of minutes to hours" on powerful hardware | Not yet (the fork predates it) |
| nnInteractive | nninteractive 2.8.2, napari-nninteractive 2.5.4 | 3D promptable segmentation (points, boxes, scribbles, lasso). Annotation tool, not an automatic model | Native | No | No. **Weights are CC BY-NC-SA 4.0 (non-commercial)**; code is Apache-2.0 |
| cellfinder | cellfinder 1.11.0 (BrainGlobe) | Cell *centres* plus a classifier, no masks | Native | Classifier retraining | `cellpose_pipeline.py cellfinder` |
| colabel detector | napari-cellposesam | Mask-free nuclear centres | Native | No | `colabel` |
| StarDist 3D | stardist 0.9.2 | Star-convex nuclei; no general 3D model, so you'd train from scratch; TensorFlow | Native | Required | No |
| CellSeg3D | napari-cellseg3d 0.2.6 | Self-supervised WNet3D for nuclei in cleared-tissue light-sheet | Native | Self-supervised | No |

**What the µSAM2 preprint reports** ([bioRxiv, November 2026](https://www.biorxiv.org/content/10.64898/2026.11.12.766082v1.full)). These are the authors' benchmarks, not tested on your data:
- Automatic 3D segmentation beat Cellpose-SAM, Cellpose 3, StarDist, FOCUS-3D and µSAM1 on light-microscopy cells and nuclei. They ran Cellpose as 2D plus overlap stitching, which they found better than `do_3D`.
- Runtime per 3D slice on a GPU: AIS about 0.1 s, APG about 1.5 s, Cellpose-SAM about 1.5 s.
- For interactive 3D nuclei, nnInteractive overtook µSAM2 after correction clicks. µSAM2 was better from the first prompt, and better for cells.
- The preprint's results use the large model (`hvit_l`). Quality generally rose with model size, more for automatic than for interactive segmentation.

**First benchmark: EdU (Q15).** The full protocol is in [EDU_MODEL_EVALUATION_PROTOCOL.md](EDU_MODEL_EVALUATION_PROTOCOL.md). In short:
- **Candidates:**
  - `cpsam_v2` in 3D, the cluster's setting;
  - `cpsam_v2` per plane with stitching;
  - the original `cpsam`;
  - µSAM2 `hvit_l_cells` with AIS and with APG, and `hvit_b_cells` and `hvit_t_cells` with AIS;
  - optionally `segment-spots`, the existing path for sparse stains.

  Cellpose3 models are left out, because only the plugin runs them, not the batch commands.
- **Level, scored against the same ground truth:** full resolution or level 2. EdU nuclei are about 6.3 µm across, which is about 10 px at level 2, near the small end for both engines. Level 2 is 8× cheaper.
- **Input:** raw data only. Deconvolution waits until the pipeline works (Q19), and the same ground truth can test it then.
- **Ground truth:**
  - 14 test blocks of 64 × 512 × 512 at full resolution, with at least 300 nuclei, stratified by density.
  - Annotated with a neutral tool (nnInteractive), census points first.
  - A blind repeat of 3 blocks gives your self-agreement.
- **Scoring:**
  - F1 at IoU 0.5 is the primary metric.
  - Also count error per density stratum and recall by contrast, with block-bootstrap intervals and paired comparisons.
  - Acceptance criteria and decision rules are written down before scoring.
- **Fine-tuning** happens only if no configuration passes: `cpsam_v2` with the existing `train` command, µSAM2 with `micro_sam train`.
- **Helpers:** the four the first pass needs are written, in napari-cellposesam's `scripts/`, with tests on synthetic volumes.
  - `eval_blocks.py` places and cuts the blocks and computes the fixed normalization as `plan.py` does.
  - `segment --norm-range` gives Cellpose-SAM fixed normalization.
  - `run_musam2_blocks.py` runs µSAM2 with fixed normalization bounds. It has not yet run on a GPU.
  - `score_blocks.py` is the 3D scorer, because `evaluate` loads only 2D images.

**What adding µSAM2 involves:**
- **Recipe.** An `engine` field (`cellpose` or `microsam2`) plus engine settings: model, AIS or APG, tile, halo, normalization bounds. µSAM2's automatic segmentation accepts precomputed volume normalization bounds (`norm_bounds`; its default is the 2nd–98th percentile over the whole volume), so the "normalize once per sample" parity rule (§7.2) carries over.
- **napari.** The Segmentation lab runs both engines; µSAM2's own annotator provides prompts.
- **Cluster.** A µSAM2 worker in the agent's `SCRIPTS` table. Blocks merge through the existing halo stitching, which doesn't care which model made the labels.
- **Environment.** µSAM2 pins `sam2==1.1.0` and needs `napari>=0.7.1,<0.11`, PyQt6, `torch>=2.5`, `transformers` and `trackastra`. It also installs `segment-anything-py`, which provides the same `segment_anything` module as the `segment_anything` package cellpose depends on. Test both in one environment first; if they clash, the agent runs µSAM2 jobs in a second environment.
- **Weights.** µSAM2 downloads them from `owncloud.gwdg.de` on first use. Stage them on the share and sync them to each node's cache (`MICROSAM_CACHEDIR`), with hash checks, through the same registry as the Cellpose models.
- **GPUs.**
  - Inference: measure peak memory per model and block size on the 8 GB RTX 3070 first, since that's the floor.
  - Fine-tuning: run on the 20 GB RTX 4000 Ada.
  - Training jobs must checkpoint every epoch, because an idle node is pre-empted when its user returns.

### 4.5 Annotate and tune models

- **Exists.**
  - The SOP's loop: `make-crops`, annotation in the Cellpose GUI, `train`, `evaluate`.
  - `make-crops` already cuts XY, XZ and YZ crops with anisotropy upsampling, and records each one in `crops_manifest.csv`.
  - `train` wraps cellpose `train_seg`, logs the loss, writes a provenance JSON and warns under 100 ROIs.
- **Gaps.**
  - Annotation happens in a separate GUI on exported 2D crops, not in napari on the large volume.
  - There's no way to pick a crop from the view, and no in-napari loop for correcting a model's prediction.
  - Training runs only from the command line.
  - `cellpose_pipeline.py` sits in `scripts/`, outside the installed package, so neither the plugin nor the cluster can import it.
- **Decided (Q6):** one annotator, working in napari.
- **Build (L): an Annotation dock.**
  - **Annotate 3D blocks, not 2D crops.** Take a block at the cursor at the production level, for example 32–64 planes × 256 × 256, and annotate every cell in it. When the level itself is under test, as for EdU, annotate at full resolution instead, so every level can be scored against the same blocks. One block serves both engines:
    - Cellpose trains on 2D planes, so the dock cuts XY, XZ and YZ planes from the block, resampled in Z as `make-crops` does now.
    - µSAM2 trains on the 3D block directly.
    - Evaluation matches objects in 3D, the way production segments. `evaluate` calls cellpose's `average_precision`, which works on 3D labels, so mainly the input side needs extending.
  - **Pre-fill training blocks** with the best current model's prediction. Correct it with µSAM2 prompts (a point or box, propagated through Z) and napari's label tools (paint, erase, fill, new label).
  - **Test blocks get no pre-fill,** because a model's output pulls the ground truth towards that model. Annotate them with nnInteractive if its non-commercial weights licence is acceptable (Q16). It is neither engine, so the ground truth favours neither. The EdU protocol (§5) adds a census-points pass before the masks.
  - **Choose blocks by ROI tag** (dense, sparse, dim, bright, edge, artefact) so the test set covers the hard cases. Test blocks are locked out of training.
  - **Save** the image and the labels into a versioned training set, with a manifest: sample, level, coordinates, annotator, date.
  - **With one annotator there's no second opinion to score against.** Instead, re-annotate a few test blocks blind (3 of 14 in the EdU protocol), at least two weeks later. Your agreement with yourself is the realistic ceiling for any model; the Cellpose-SAM paper uses inter-annotator agreement the same way.
  - **Train** as a cluster `train` job on the 20 GB node, with checkpoints. Then evaluate on the locked test set automatically and write the scores into the model card.
  - Corrections made in the inspector (4.9) can be sent to the training set as new blocks.

### 4.6 Save models so the nodes can load them

- **Exists.**
  - `plan.py --model` accepts a name or a path, and converts paths to the shared UNC path. The worker loads `CellposeModel(pretrained_model=…)`.
  - `setup_node.ps1` copies `cpsam_v2` to each node.
- **Gaps.**
  - No registry, versions, hashes or model card.
  - `CellposeAgent/code/nodecheck.py:60-69` checks only `cpsam_v2`.
  - The dashboard has no model field: a custom model goes into the free-text *extra plan.py options* box (`CellposeAgent/code/dashboard.py:368`).
  - Cellpose is pinned at `4.2.1.1` on the nodes and `4.*` in the plugin.
- **Build (M).**
  - **Registry.** `models\<engine>\<name>\<version>\` on the Hive share, with a `model.json` holding: the engine (Cellpose or µSAM2) and base model; the training-set manifest and its hash; training settings; package and torch versions; scores on the locked test set; the intended stain, level and voxel size; peak GPU memory per block size; the SHA-256 of every weights file (µSAM2 has an encoder and a decoder file); and a status (candidate, approved or retired). The built-in `cpsam_v2` and the µSAM2 release models are registered too, so the nodes never download from the internet.
  - **Sync.** Agents copy approved models to the local cellpose models folder or the µSAM2 cache, verify the hashes and report them in node status. `nodecheck` checks every approved model, and refuses one that doesn't fit the node's GPU memory.
  - **Jobs.** `job.json` records the model name, version and hash. The worker refuses weights whose hash doesn't match.
  - A model drop-down in the dashboard and in napari.

### 4.7 Send jobs from the Hive to all nodes

- **Exists.** Dashboard submission (file or folder scan; segmentation, deconvolution or both; level, priority, node list). Idle detection with pre-emption. Stage chaining through `type` and `after` in `job.json`. Per-node history, live tests.
- **Gaps.** Segmentation is single-channel, and everything after `merge.py` is manual. Recipes can't come from napari. Only the cellpose and deconvolution workers exist.
- **Build (M, then per job type).**
  - New job types in the agent's `SCRIPTS` table: a µSAM2 `segment` worker, `measure`, `labels_pyramid`, `density`, `colabel_detect`, `train`, `benchmark`, `shift_check`, `shift_export`, `klb_archive`, `klb_restore`. No `ims_convert` job, because Imaris File Converter probably can't run unattended (Q14).
  - DAG templates, such as segment → merge → measure → labels_pyramid → density.
  - **Placement by link speed (Q10).** Each node reports its link speed (10 or 1 Gb/s), and each job type declares an I/O class. Segmentation reads under 1 MB/s per GPU, so it goes anywhere. Full-resolution measurement and shift exports go only to the Hive, which reads the RAID directly, or to 10 Gb/s nodes, with no more running at once than the measured limit. Archive jobs are CPU-bound and run on any node, one raw stack per job. §6.6 has the numbers.

### 4.8 Mask the tissue to reduce work

- **Exists.**
  - `plan.py`: log-Otsu on a coarse level, closing, hole filling, 20 µm dilation. On the EdU nerve it skipped no cells and cut GPU time 4×; `tests/compare_jobs.py` repeats that check.
  - `make-mask`: Otsu, triangle, Li or a fixed value; speck removal; QC PNG; a block-skip report.
  - colabel: Otsu of the coarsest level.
- **Gaps.**
  - Three masks that can disagree. The density map would add a fourth use, as the denominator.
  - `CellposeAgent/code/plan.py:26-29` keeps **only the largest connected component**. In a sample in several pieces (separate sections, a cut organ), every piece but the biggest is never segmented.
  - The mask isn't saved with the job, so it can't be reviewed, edited or reused.
  - No QC image at submission, and no way to review or edit the mask in napari.
- **Build (S–M).**
  - One core mask that removes specks rather than keeping only the largest component.
  - Saved per sample at a coarse level, with its transform and a QC PNG.
  - A napari mask review before submitting: overlay, threshold slider, paint to add or remove.
  - The same mask used for block skipping, colabel and density.

### 4.9 Inspect labelled cells

- **Exists.**
  - Cell groups' *Next uncertain cell* centres the camera on a cell. But `_layer_array` (`napari-cellposesam/napari_cellposesam/_cell_groups.py:68-70`) reads the whole label layer into memory, and `np.argwhere` scans it on every click (`:1060`). That's fine for an ROI, not for a whole-sample mask.
  - colabel `view` shows numbered points, and the 1/0 scores are typed into a CSV outside napari.
  - shifter's `mip_panel.py` builds an L-shaped XY/XZ/YZ panel with crosshairs, from a preview sub-volume.
- **Gap.** No inspector that works from a cell table at whole-sample scale, with linked ortho views and keyboard verdicts.
- **Build (M): a Cell inspector dock.** The specification is in §7.3.

### 4.10 Co-labelling, with a threshold applied to the whole sample

- **Exists.**
  - colabel-cells: mask-free and nuclear (a sphere measured against a background shell). `null`, `gmm` and `otsu` rules; blinded calibration with cross-validated κ; an independent validation round; Wilson intervals; bleed-through and depth-drift warnings; `combine` across animals.
  - `quantify`: mean and max per channel inside masks, as raw values, on one PC.
- **Gaps.** colabel can't take cellpose masks or external centroids: it detects its own centres. There's no mask-based co-label with colabel's statistics, and no interactive threshold. colabel detection runs on one PC.
- **Compartments (Q2).** Co-labels usually fill the cell but are sometimes nuclear, and the segmented objects are sometimes whole cells and sometimes nuclei. So `measure` records every channel in several compartments per cell, in one pass:

  | Compartment | Region | Use it when |
  |---|---|---|
  | `mask` | The segmented object | The co-label fills the object you segmented |
  | `core` | The mask eroded by about 1 µm, or colabel's inner sphere | A nuclear co-label, or to avoid signal bleeding in from neighbours at the edges |
  | `expanded` | The mask grown by *d* µm without overlapping neighbours (like skimage's `expand_labels`) | A whole-cell co-label, but you segmented nuclei |
  | `ring` | `expanded` minus `mask` | A cytoplasmic co-label, measured without the nucleus |
  | `shell` | A thin band beyond the ring | Local background for every compartment |

  Each analysis picks one compartment and one threshold per channel. That choice is saved as a profile per stain combination, reused across a batch imaged the same way, and recorded in the manifest. When a co-label channel is also segmented, an overlap mode counts a cell as positive if a co-label object covers at least X% of it.
- **Build (M).** Measure every cell once, with a local background (the `measure` job, 4.12). Thresholds then become a table operation, which makes them instant:
  - A **Co-label dock**: each channel's whole-sample histogram, a threshold slider, the cells in view coloured +/− live, and % co-label with Wilson intervals updating as you move the slider.
  - **Calibrate** from inspector verdicts, with colabel's `calibrate` and `agreement` run on the review table.
  - Output the same `summary.json` as colabel, so `combine` works across both.

### 4.11 Density across the whole sample (MIP, tissue mask, heat map)

- **Exists.**
  - `CellposeAgent/code/tests/overview.py`: a MIP with cell outlines. It loads the full volume and labels, so it's test scale only.
  - `make-mask`'s QC PNG: MIPs with the mask outlined.
  - brainrender `PointsDensity` in the 2021 scripts, in atlas space.
- **Gap.** No whole-sample density product.
- **Build (S–M).** A `density` job that works from the cell table and the mask, not the voxels:
  - Bin the centroids (optionally per class) on a coarse grid of 25–100 µm, divide by the tissue volume in each bin, and smooth.
  - Outputs: a density volume (OME-Zarr, which opens as a napari layer); a figure of the coarse-level MIP with the mask outline and the density heat map, with a colour bar in cells/mm³; per-sample totals.

### 4.12 Centroids, shape and size

- **Exists.**
  - `cells.csv` from `merge.py`: centroid in px and µm, volume, voxels, mean intensity of the segmented channel, number of pieces.
  - `quantify`: equivalent diameter, bounding box, a touches-border flag, per-channel mean and max.
  - `classify_cells.measure`: axis lengths, solidity, extent; in memory.
- **Gaps.** Shape descriptors don't scale beyond one in-memory image, nothing corrects for anisotropy, and there are no distances to neighbours or to the tissue surface.
- **Build (M): the `measure` job.**
  - Per block and per label, accumulate values that merge across blocks: voxel count, Σx, Σxxᵀ (giving principal axis lengths, elongation, flatness and orientation in µm), and per channel and compartment (4.10) Σ, Σ², max and the shell background.
  - Measure at the segmentation level by default. At level 2 that's one eighth of the full-resolution data, so the four channels of a 1.6 TB sample come to about 200 GB. Full resolution is an option per stain: labels are upsampled per block, and the job then reads up to 1.6 TB and runs only on the Hive or 10 Gb/s nodes (§6.6).
  - Write the table as Parquet. With millions of cells and around 100 columns, CSV becomes slow to load and filter; `cells.csv` stays as an export.
  - Optionally, a second pass on small per-cell crops for surface area, sphericity and solidity.
  - Nearest-neighbour distance, and distance to the tissue surface from the mask.
  - Explore the table in napari-clusters-plotter, which is already wired into Cell groups.

### 4.13 Classify groups of cells across samples

- **Exists.** The Cell groups random-forest classifier: multi-image training with leave-one-image-out accuracy, apply to a folder, clustering. It's the same code as the `classify-cells` command.
- **Gaps.**
  - It measures images in memory on load, so it can't run on cluster tables.
  - Intensity features aren't normalized across samples.
  - Classifiers aren't tied to a project or to the samples they were trained on.
- **Build (M).**
  - Train on `measure` tables, with no image load, using examples from inspector verdicts or region polygons.
  - Per-sample normalization of intensity features, against the sample's background or tissue median.
  - Apply across a project, with per-class counts, % and density per sample.
  - A drift check that warns when a sample's features fall outside the training range.

### 4.14 Movies: ortho pans, and 3D renderings of images or cells

- **Exists.** The napari-animation fork: clipping planes, ortho slicer, scroll-throughs, keyframes with source paths, render presets, prefetch, H5 process lanes, its own Luxendo importer.
- **Gaps.**
  - A separate reader.
  - Segmentations at scale: merged labels are a single level with no multiscale metadata (`CellposeAgent/code/merge.py:208`), so rendering a whole-sample mask in 3D isn't practical.
  - No presets tied to samples, and no unattended rendering.
- **Build (M).**
  - Read through the core.
  - A label pyramid (nearest or mode downsampling) with OME-Zarr `image-label` metadata.
  - Cells as Points coloured by class or feature, or as meshes for selected cells.
  - Presets: ortho pan through the sample; orbit with clipping; cells by class.
  - A headless render job for a GPU node.

### 4.15 Long-term storage: KLB, and `.ims` through Imaris File Converter

- **Decided (Q7, Q8, Q13, Q14).**
  - Only raw data gets archived: the camera stacks in each sample's `raw/` folder, before fusion. Fused files, shifted copies and segmentations are not archived.
  - An archive must restore to `.lux.h5` files with identical pixels and identical metadata. Byte-identical files aren't required.
  - Standalone `.ims` files are a convenience, made by hand with Imaris File Converter, which probably can't run unattended.
- **Exists.**
  - KLB in C++: block-parallel, with ROI reads (`klb_ROI`), using the standard bzip2 library. A Python wrapper lives elsewhere (`pyklb`). The header lists Blosc codes, but only bzip2 and zlib are implemented.
  - The pure-Python codec and Tk GUI: folder bundles, restore, MD5 compare.
  - **A restore without the ZIP already exists.** When a bundle's manifest names no exact archive, `decompress_klb_bundle_to_lux_folder` rebuilds each file from the KLB layers: every `Data*` dataset with its recorded chunk shape, plus the `metadata` text (`KLBLuxendo/python_gui/klb_codec.py:1001-1138`). In my test (§4.15.1), the rebuilt files had identical pixels in every dataset and identical metadata.
  - Companion `.ims` headers: shifter `rebuild_ims_header` and `fix_headers`, napari-luxendo `write_ims_header`. Imaris File Converter reads them, which is why `fix_headers` exists.
- **Gaps.**
  - **The duplicate ZIP (P1).** In my tissue test, the current bundle (KLB plus the ZIP) came to 112% of the original file. Without the ZIP it's 50%.
  - The rebuild doesn't reapply the HDF5 compression filter recorded for each dataset, and it doesn't capture HDF5 attributes or other objects. That's harmless if Luxendo's files are uncompressed and keep everything in `metadata`, as the format spec suggests. Check on real files.
  - Verification compares file MD5s, which can't match for a rebuilt file.
  - **Pyramid levels count as pixels too.** Some raw stacks carry them: the EdU stack in the deconvolution report has 2–16× levels, while the fly22 stacks have none. Store them when present, unless a test on a real raw file shows that shifter's floor-of-mean algorithm (`shifter/shifter/h5_utils.py:515-541`) reproduces Luxendo's levels exactly. Nothing shows that today. *(This corrects the first version of this plan, which assumed it did.)* The levels add about 14% before compression.
  - **Speed.** The Python codec compressed 30–41 MB/s on 4 cores, about 8–10 MB/s per core, so each terabyte of raw data takes about 28–35 core-hours. The C++ library calls the same bzip2 library, so going native mainly removes overhead. The bigger gain is spreading the raw stacks across nodes.
  - No lazy KLB reader, and no link to the cluster or the manifest.
- **Build (M).**
  - Drop the ZIP of the `.lux.h5` files. Keep the small ZIP of everything else (companion headers, XML, logs).
  - Verify per dataset: pixel hash, shape, dtype and chunks, plus the metadata text. Record the hashes in the manifest.
  - `klb_archive` and `klb_restore` queue jobs, one raw stack per job, so a sample's raw data compresses on many nodes at once. An 8-core node compresses about 65 MB/s, which even a 1 Gb/s link can feed.
  - **Delete an original only after a full restore of its archive has been verified,** and record that in the manifest. Raw data is the only copy of the acquisition. RAID6 survives two failed drives, but not a deletion, corruption or a controller failure, so archives belong on a second device too (Q28).
  - A lazy KLB reader on the block offsets, so archives open in napari without a restore.
  - Every output that leaves the pipeline (restores, shifted exports) gets a companion `.ims` header, so you can convert it by hand in Imaris File Converter.
  - **Acceptance:** a restored `.lux.h5` opens in Luxendo's software, in napari through the core reader, and in Imaris File Converter through its header.

#### 4.15.1 KLB vs 7-Zip, measured

**Test data.** A public cleared mouse brain imaged on a SmartSPIM light-sheet (Allen Institute for Neural Dynamics, CC-BY 4.0): 1.8 × 1.8 × 2 µm voxels, about 396 GB per channel at full resolution, close to your scale. I used one cell-label channel (639 nm). Each sample was written as a Luxendo-style `.lux.h5`: uncompressed `Data` in 64³ chunks, plus `Data_2_2_2`, `Data_4_4_4` and `metadata`. Files were 457–584 MiB.
- **Tissue:** a 256 × 1024 × 1024 block from inside the brain.
- **Whole brain:** 128 random 128³ blocks from anywhere in the volume. 48% of these voxels are exactly 0, because this dataset was zero-filled outside the tissue during fusion.
- **Raw edge tile:** 64 raw camera planes (1600 × 2000) from a tile at the edge of the brain, before fusion. 93% of the voxels are camera background, about 100 ± 8 counts.

**Method.** KLB used the KLBLuxendo codec unchanged (bzip2, 96 × 96 × 8 blocks), then restored without the ZIP and checked. 7-Zip 23.01 ran with 4 threads. Speeds are MB/s of the original file on a 4-core cloud machine. Your nodes will be faster or slower, but the ratio between methods should hold, because the algorithms are the same.

Compression ratio (compressed size as % of the original):

| Method | Tissue | Whole brain (48% zeros) | Raw edge tile (camera background) | Compress, MB/s | Decompress, MB/s |
|---|---|---|---|---|---|
| **KLB** (bzip2, KLBLuxendo codec) | **1.99 : 1** (50.2%) | **3.95 : 1** (25.3%) | **3.02 : 1** (33.1%) | **30–41** | 50–64 |
| **7-Zip default** (LZMA2, Normal) | 1.96 : 1 (50.9%) | 4.06 : 1 (24.6%) | 3.00 : 1 (33.3%) | 2.2–3.0 | 133–234 |
| 7-Zip Ultra (LZMA2 `-mx9`) | 1.97 : 1 (50.9%) | 4.13 : 1 (24.2%) | not run | 1.6–2.0 | 84–141 |
| 7-Zip with the 16-bit Delta filter | 1.87 : 1 (53.5%) | not run | not run | 2.2 | 111 |
| 7-Zip using BZip2 | 2.01 : 1 (49.8%) | 4.10 : 1 (24.4%) | 3.04 : 1 (32.9%) | 3.0–3.5 | 33–51 |
| ZIP deflate (the bundle's duplicate copy today) | 1.61 : 1 (62.0%) | 3.22 : 1 (31.0%) | 2.40 : 1 (41.6%) | 10.5–14 (1 thread) | — |

**What it means:**
- **Size is a tie.** KLB and 7-Zip's default are within 3% of each other on every sample. KLB is slightly smaller in tissue and camera background; 7-Zip is slightly smaller where the volume is zero-filled. Both are general-purpose byte compressors that don't model 16-bit image noise, so 7-Zip's Ultra setting gains little and the Delta filter made things worse.
- **Expect about 2 : 1 in tissue.** Whole files do better the more empty space they hold. The raw tile, 93% camera background, reached 3 : 1. The whole-brain sample, 48% zero-filled, reached 4 : 1.
- **KLB compresses 11–15× faster.** For a 1.6 TB sample on 4 cores, that's about 11–15 hours with KLB against 6–8 days with 7-Zip's default. Both scale with cores.
- **7-Zip decompresses about 3× faster.** That matters less, because restores are rare.
- **KLB can be read in place.** Any block can be read without unpacking the rest, so a lazy reader can browse archives in napari. A 7-Zip archive must be extracted first, all 400 GB of a channel file. 7-Zip does restore byte-identical files, but you don't need that.
- **Recommendation: KLB, without the ZIP.** The space is the same, it compresses an order of magnitude faster, and it can be read without unpacking. Dropping the ZIP alone takes the bundle from 112% to 50% of the original in tissue, from 56% to 25% in the whole-brain sample, and from 75% to 33% in the raw tile.
- **For your raw data (Q13),** the raw-tile and tissue columns apply: about 3 : 1 for stacks that are mostly camera background, and about 2 : 1 for stacks full of tissue.
- **A real test of your own.** Compress one of your raw `.lux.h5` stacks with the KLB GUI and with 7-Zip at default settings, and compare sizes. Your camera background and empty-space fraction decide where between 2 : 1 and 4 : 1 you land.

---

## 5. Problems found in the current code

Worth fixing early, because integration would spread them.

| # | Problem | Where | Effect |
|---|---|---|---|
| P1 | KLB folder bundles store the image data twice: KLB layers plus a ZIP of the original files | `KLBLuxendo/python_gui/klb_codec.py:713`, `:1488-1500`; also in `compress_hdf5_all_layers_to_klb_bundle` | In tissue the bundle is larger than the original: 112% in my test (§4.15.1). **Decided (Q7): drop the ZIP** |
| P2 | The cluster's tissue mask keeps only the largest connected component | `CellposeAgent/code/plan.py:26-29` | Other tissue pieces are never segmented |
| P3 | The tissue mask isn't saved with the job | `CellposeAgent/code/plan.py` | It can't be reviewed, edited or reused for density |
| P4 | The widget segments full resolution with per-ROI normalization; the cluster segments level 2 with fixed normalization | `napari-cellposesam/napari_cellposesam/_dock_widget.py:63`, `:228-239`; `CellposeAgent/code/plan.py:88`, `:100` | ROI tuning doesn't predict production |
| P5 | `segment-distributed` needs `zarr<3`; the cluster needs `zarr>=3.1` | `napari-cellposesam/scripts/cellpose_pipeline.py:35`; `CellposeAgent/code/requirements.txt` | The two can't share one environment |
| P6 | Shifted exports keep the filenames and copy the metadata verbatim | `shifter/shifter/export_engine.py:801-804` | Shifted and unshifted files look identical |
| P7 | Cell stepping reads the whole label layer and scans it on every click | `napari-cellposesam/napari_cellposesam/_cell_groups.py:68-70`, `:1060` | Doesn't scale to whole-sample masks |
| P8 | `overview.py` loads the full image and labels | `CellposeAgent/code/tests/overview.py:19-20` | Test scale only |
| P9 | `cells.csv` has one channel's mean intensity; labels are one level with no multiscale metadata | `CellposeAgent/code/merge.py:191`, `:208` | No co-label or shape from cluster output; slow display |
| P10 | The node check knows only `cpsam_v2`; the dashboard has no model field | `CellposeAgent/code/nodecheck.py:60-69`; `dashboard.py:368` | Custom models are manual and unchecked |
| P11 | The pipeline script is outside the package, and `classify_cells.py` is kept identical in two places by hand | `napari-cellposesam/scripts/` | Can't be imported; the copies can drift |
| P12 | napari-imaris-loader uses the legacy npe1 plugin engine | `napari-imaris-loader/setup.cfg:35`, `:43` | Check that it still loads on the napari version you standardize on |
| P13 | napari-luxendo places layers in sample space (`affine_to_sample`) by default; shifter, napari-cellposesam and the cluster use voxel size only | `napari-luxendo/README.md`, Options | Masks and images can misalign when mixed. **Decided (Q4): voxel size everywhere**; switch the default |
| P14 | "Level" is a factor in `plan.py --level`, an index in napari multiscale data, and a dataset name in colabel (`Data_2_2_1`). Luxendo names levels `Data_W_H_D`, x factor first, and shifter, napari-luxendo and napari-cellposesam read them so. CellposeAgent's `describe_input` reads the same names as z, y, x. The two agree on the cubic levels Luxendo writes. For an anisotropic level such as `Data_2_2_1`, CellposeAgent would double the z voxel size instead of x, and `plan.py --level 2` would pick that level before `Data_2_2_2`, because it is larger | Several; `CellposeAgent/code/common.py:164-169` | Easy to segment or measure at the wrong level, or with the wrong voxel size |
| P15 | Merge numbers cells consecutively in z, y, x order, after the filters | `CellposeAgent/code/merge.py` | A review keyed only by cell ID breaks after a re-merge |
| P16 | `DASHBOARD_PLAN.md` says the code isn't in the repository; it is now | `CellposeAgent/DASHBOARD_PLAN.md` | Stale plan |

---

## 6. Cross-cutting gaps

### 6.1 Duplicated capabilities

| Capability | Implementations today | Proposed single owner |
|---|---|---|
| `.lux.h5` reading | shifter `h5_utils`/`data_loader`; napari-luxendo `_lux`/`_reader`/`_main`/`_headers`; napari-cellposesam `_luxendo` (port of shifter's); napari-animation `luxendo`; CellposeAgent `common`/`lux2zarr`; KLB codec; napari-luxendo-image | Core I/O, built from napari-luxendo and shifter's `H5Loader` |
| Pyramid writing | shifter `StreamingPyramidWriter`; napari-luxendo `_pyramids` (the same algorithm, copied); CellposeAgent `decon.pyramid_blocks` | Core (shifter's) |
| Low-res navigation | shifter `progressive`; napari-luxendo `_scroll`, `_center` and preview cache; napari-imaris-loader progressive widget | Core napari layer |
| Tissue mask | `plan.tissue_mask`; `cellpose_pipeline` `tissue_mask` and `make-mask`; `colabel.tissue_mask` | Core |
| Distributed segmentation | CellposeAgent queue; `segment-distributed` (dask) | CellposeAgent; retire `segment-distributed` |
| `.ims` link headers | shifter `rebuild_ims_header`; napari-luxendo `write_ims_header` | Core I/O |
| Per-cell measurement | `merge.py` (one channel); `quantify` (blockwise, one PC); `classify_cells.measure` (in memory); colabel (spheres) | Core measurement and the `measure` job |

### 6.2 Environments

There are six setups today:

- shifter: conda, Python 3.12, numba, optional CuPy;
- napari-luxendo: Python 3.11, or installed into the shifter environment;
- cellpose-sam: Python 3.12, CUDA torch;
- the nodes: CUDA 12.8 torch, `cellpose==4.2.1.1`, `zarr>=3.1`;
- napari-animation: Python 3.11 or newer, napari 0.8 or newer;
- the KLB GUI: Python 3.13, Tk.

They conflict on zarr (P5) and on the cellpose pin, and the Imaris loader uses npe1 (P12). µSAM2 adds its own constraints: `sam2==1.1.0`, `napari>=0.7.1,<0.11`, PyQt6, `torch>=2.5`, and `segment-anything-py`, which overlaps with cellpose's `segment_anything` (§4.4.1).

**Proposal:** two environments built from one lock file, plus one installer:

- **workstation:** napari, every GUI tool, Cellpose and µSAM2, CUDA 12.8 torch (needed for the RTX 5070);
- **node:** the headless subset. If Cellpose and µSAM2 can't share one environment, a node gets two, and each job type names its environment.

For the EdU benchmark (phase 4a), keep µSAM2 in its own environment. Testing whether the two engines can share an environment belongs to phase 4b.

Retiring `segment-distributed` removes the zarr conflict.

### 6.3 Conventions to write down

- Axis order `z, y, x`, in µm.
- **Placement:** voxel size × index, for every layer and output (decided, Q4). Luxendo's `affine_to_sample` is kept as metadata only.
- **Virtual shifts:** stored per channel as whole voxels in the manifest, and applied by the reader (4.3).
- **Levels:** one name for a level everywhere, carrying its per-axis factors, including anisotropic levels such as `Data_2_2_1` (P14).
- Coarse levels drawn centred over full resolution, for images and labels alike (napari-luxendo `_center.py`).
- Labels made at level 2 overlay full-resolution images by scale *and* the half-voxel offset.
- Shift sign: shifter's (a positive shift moves content to a higher index).
- **Cell identity:** reviews and training examples keyed by sample, job, version and cell ID, plus the centroid, so they survive a re-merge (P15).

### 6.4 Provenance: a sample manifest

One `sample.json` per sample, in a project catalog on the Hive (`projects\<project>\samples\<id>\`). It points at the data rather than moving it, and records:

- identity: sample ID, project, acquisition folder, date, tissue, stains;
- channels: name, file, wavelength, stain, colour, voxel size, levels;
- chromatic shift: measured values, confidence, decision, where it's applied;
- tissue mask: path, parameters, QC image;
- ROI bookmarks and training sets;
- jobs: recipe, model name, version and hash, job folder, status, outputs;
- tables: cells, measurements, classes; review rounds and their statistics;
- analyses: co-label summaries, density, figures, movies;
- archive: KLB and `.ims` paths, verification hashes, date.

Every stage reads the manifest and appends a record of what it did: tool, version or commit, parameters, inputs, outputs. The pipeline script's `run_params.json` already does this for one tool. A project index (CSV or SQLite) built from the manifests gives cross-sample tables and a "what's left to do" view.

### 6.5 Testing across repos

Synthetic data exists in four places: shifter's `generate_test_data.py`, CellposeAgent's `synthetic.lux.h5` (about 400 nuclei at known positions), colabel's synthetic volume with known answers, and the KLB test.

- Combine them into one shared fixture package.
- Add one end-to-end test: synthetic sample → ingest → shift check → segment (fake worker) → merge → measure → co-label → density → archive → restore → verify.
- Add CI to shifter and CellposeAgent, which have none.

### 6.6 Data scale, storage and network budget (Q1, Q10, Q12)

A sample is up to 4 channels × 400 GB = 1.6 TB at full resolution (level 0). Level 2 (2× per axis) is an eighth of that.

**Where the data sits (Q12).** The samples are on a 24-drive HDD RAID6, attached to the Hive by mini-SAS. The Hive reaches the switch over two 10 GbE links. So:
- **The Hive is the file server.**
  - Jobs on the Hive read the RAID over mini-SAS and use no network.
  - That makes the Hive the best place for the I/O-heavy stages when its own CPU and GPU are free.
- **Every other node reads through the Hive's two links:**
  - about 2.2 GB/s at most in total;
  - only if traffic is spread over both links (NIC teaming or SMB Multichannel);
  - and each node is also limited by its own link.
- **Many readers at once make the disks seek.** A 24-drive array streams long sequential reads fast. Many nodes reading different chunks force the heads to jump, so throughput can drop well below the network limit. I haven't measured your array, so these are expectations, not numbers.
- **Measure it once, before phase 5.**
  - Where: on the Hive itself, from one 10 Gb/s node, and from 4 and from 8 nodes at once.
  - How: large sequential reads, and chunk-sized reads (64³ voxels, about 0.5 MB).
  - It takes an afternoon. The result sets how many I/O-heavy jobs the scheduler runs at once.

The times below are transfer time alone for one node, at line rate: about 1.1 GB/s on 10 Gb/s and 110 MB/s on 1 Gb/s. SMB usually gets less, and parallel jobs share the Hive's links and disks.

| Stage | Reads | On one 10 Gb/s node | On one 1 Gb/s node | Where to run it |
|---|---|---|---|---|
| Segment one channel at level 2 | 50 GB, minus masked blocks | Compute-bound: under 1 MB/s per GPU | Same | Any node |
| Measure 4 channels at level 2 | 200 GB | ≈ 3 min | ≈ 30 min | Any node; prefer 10 Gb/s |
| Measure 4 channels at level 0 | 1.6 TB | ≈ 25 min | ≈ 4 h | The Hive, or 10 Gb/s nodes |
| KLB archive of a sample's raw data (Q13) | All raw stacks (total size: Q27); about a third to a half of that is written | CPU-bound: about 8–10 MB/s per core with the current codec (§4.15.1) | Same: an 8-core node compresses about 65 MB/s, which fits in 1 Gb/s | Any node, one raw stack per job |
| Shift export, if ever needed | 1.6 TB in, 1.6 TB out | ≈ 25–50 min | ≈ 4–8 h | The Hive, or 10 Gb/s nodes |

Other consequences:
- **Labels.** A level-2 label image of a 400 GB channel has about 25 billion voxels: about 100 GB as uncompressed `uint32` (the TIFF export), much less as compressed zarr. That's why labels need a pyramid, and why the inspector reads only crops.
- **Cell tables.** Expect millions of cells per sample, so tables go to Parquet. The inspector and the co-label dock show only the cells near the current view.
- **The 1 Gb/s nodes are fine for segmentation.** Their link carries about 100 times what a GPU consumes while segmenting, so they're limited only for the I/O-heavy stages above.
- **For I/O-heavy stages, the shared disks and links set the limit, not the number of nodes.** The scheduler caps how many run at once at the measured limit. Adding nodes past that doesn't make them faster.

---

## 7. Proposed architecture

### 7.1 Packages

```
core (new, pure Python, no Qt)
  io/           open_volume() for lux / ims / tif / ome-tif / zarr, with virtual shifts;
                writers for lux.h5, OME-Zarr, TIFF/OME-TIFF, .ims companion header, KLB;
                streaming pyramids
  conventions/  axes, levels, voxel-size placement, centring, shift sign
  mask/         tissue mask and QC image
  recipe/       segmentation recipe: engine (cellpose | microsam2), model ref and hash, level,
                normalization bounds, anisotropy, thresholds or AIS/APG settings, min size,
                block, halo
  measure/      blockwise per-label accumulators per compartment and their merge; feature schema
  stats/        threshold rules, calibration, kappa, Wilson intervals, precision/recall
                from reviews (moved out of colabel.py)
  density/      centroid binning, normalized by tissue volume
  manifest/     sample manifest schema, provenance records, project index

napari side
  napari-luxendo      single reader and export plugin for all formats, on core io
  napari-cellposesam  Segmentation lab and Annotation, running Cellpose and µSAM2 (stays a fork)
  micro_sam 2.x       µSAM2 annotator and models (the released package, not the old fork)
  workflow plugin     sample browser, Cell inspector, Co-label, Density, Submit (new)
  napari-animation    movies, reading through core
  shifter             chromatic correction app, reading through core

cluster (CellposeAgent)
  existing: segment (Cellpose), deconvolution stages, merge
  new job types: segment (µSAM2), measure, labels_pyramid, density, colabel_detect, train,
                 benchmark, shift_check, shift_export, klb_archive, klb_restore
  model registry and node sync; placement by link speed and GPU memory
```

**Repositories (decided, Q9).**
- Keep the repositories separate, with the core as a pinned dependency. napari-cellposesam and napari-animation are forks that should keep merging their upstreams.
- Put the new docks in a new workflow plugin rather than in napari-cellposesam, which keeps that fork closer to upstream.
- A small "suite" package pins compatible versions of everything and drives the installer.
- The core and the workflow plugin need two new repositories. Their names are yours to choose.
- Retire napari-luxendo-image, the cellfinder fork and `segment-distributed`. The luxendo-image format spec moves into the core's documentation.

### 7.2 Segmentation recipe and parity

The recipe is the unit that moves between napari and the cluster:

- one JSON file, written by the Segmentation lab and stored in the manifest;
- embedded in `job.json`;
- executed by both the napari preview and the cluster worker for its engine (`worker.py` for Cellpose, the new µSAM2 worker), through the same function.

Normalization values are computed once per sample from the coarse level, as `plan.py` does now, and stored in the recipe. An ROI preview then uses the same numbers as the cluster.

Acceptance test: an ROI run in parity mode reproduces the cluster's labels for that region, apart from block-edge effects.

### 7.3 Cell inspector specification

- **Inputs.**
  - Any cell table with centroids: `cells.csv` from merge, colabel's `cells.csv`, `quantify` tables, `measure` tables.
  - The sample's channels, and optionally its labels.
  - It reads only crops, at the right pyramid level, and prefetches the next few cells' crops in the background.
- **Navigation.**
  - ← and → step to the previous and next cell in the current order; ↑ and ↓ step Z through the cell; `G` goes to an ID.
  - A filter box, for example `class == "EdU+Sox9+" and volume_um3 > 100`.
  - Orders: ID, seeded random (for blinded review), least certain first, any feature, or a nearest-neighbour walk that keeps jumps short.
- **On each cell.**
  - The viewer jumps to the cell's Z, centres on it and zooms to a few diameters, with a crosshair at the centroid and the cell's label outlined.
  - An ortho panel shows XY, XZ and YZ reslices through the centroid for each channel, with crosshairs, in shifter's L layout (`mip_panel.py`). It uses slices or a thin-slab MIP rather than whole-volume MIPs.
  - Implementation options: shifter's single composite image (simple and fast for crops), or a second embedded canvas as in napari's multiple-viewer example.
- **Verdicts.**
  - Number keys for configurable categories: true cell, false positive, merged, split, partial, unsure.
  - Per-channel +/− toggles, for co-label calibration; a note field; undo.
  - Saved at once to a review table with reviewer, time, job version, cell ID and centroid. Reviews are resumable.
- **Blinded mode** hides predictions, probabilities and, optionally, channel names.
- **Statistics.**
  - From a random review round: precision with a Wilson interval, and a corrected count with an interval.
  - Per-channel κ against the automatic calls (colabel's `agreement`).
  - Recall needs a different sample. A **random-box mode** shows random boxes inside the tissue mask, where you mark the cells the segmentation missed.
- **Reuse:** shifter's L-panel and crosshair code, the progressive display, colabel's review, calibrate and agreement, and Cell groups' point examples (so verdicts become classifier training examples).

---

## 8. Feature suggestions beyond the brief

1. **Ingest watcher on the Hive.** When a processed folder appears, register the sample, check its metadata and pyramids, make thumbnails, run the shift check and the tissue mask, and notify you.
2. **Virtual shifts** (4.3), which avoid rewriting terabytes for whole-voxel corrections.
3. **ROI bookmarks shared across tools.** The same regions serve model comparison, inspector rounds, animation keyframes and ROI exports.
4. **Model leaderboard** per stain and tissue, from the models × ROIs matrix.
5. **Recipe diff.** The dashboard warns when a job's recipe differs from the approved one for that stain.
6. **"Open in napari" from the dashboard**, for any job or sample. merge already writes `_open_in_napari.py` for the TIFF export.
7. **Count-validation report** per sample: precision and recall with intervals from inspector rounds, attached to the results.
8. **Cell gallery.** A grid of cell thumbnails sorted by a feature or class shows systematic errors faster than one cell at a time.
9. **Storage planner at submission.** Show how much each stage will write and check it against free space. Deconvolution intermediates take 8 bytes per voxel; uncompressed label TIFFs take 4 bytes per voxel of the segmented level.
10. **Browsable archives.** A lazy KLB reader, so archived samples open in napari without a restore.
11. **Notifications** for finished or failed jobs and offline nodes. This is already in Phase 4 of the dashboard plan.
12. **Atlas registration** for whole brains (BrainGlobe brainreg), in a later phase (Q11). Density and counts could then be reported per region, as in your 2021 analyses. Cell tables that keep centroids in voxels, with the level and voxel size recorded (§6.3), can be moved into atlas space later without segmenting again.
13. **Engine-agnostic model cards.** Every registry entry, whether Cellpose or µSAM2, carries the same scores on the same locked test blocks, its runtime per block on each GPU type, and its peak GPU memory. Choosing a model becomes a table lookup.
14. **Self-agreement tracking.** Your blind re-annotation score sits on the leaderboard as the ceiling, so you can see when a model is as good as the annotations allow.

---

## 9. Roadmap

```mermaid
flowchart LR
  P0["0 Decisions + quick fixes"] --> P1["1 Core + one environment"]
  P1 --> P2["2 Viewing shell + ingest"]
  P1 --> P3["3 Cell inspector v1"]
  P1 --> P7["7 Archive, raw data"]
  P2 --> P4["4 Segmentation lab, µSAM2 + registry"]
  P3 --> P5["5 Measurement + analysis"]
  P4 --> P5
  P5 --> P6["6 Movies"]
  P5 --> P8["8 Whole brains, later"]
```

| Phase | Deliverables | Built on | Done when | Size |
|---|---|---|---|---|
| **0 Decisions and quick fixes** | The blocking questions are answered (§1.1). Written conventions; the two new repositories. Fixes for P1 (drop the duplicate ZIP), P2 and P3 (mask components, saving the mask), P6 (stamp shifted files), P11 (pipeline script into the package), P13 (voxel placement by default) and P16 | — | The conventions are agreed, and the fixes are merged with tests | S |
| **1 Core and one environment** | Core I/O, pyramids, masks and conventions; recipe and manifest schemas. Consumers ported one at a time: cellposesam `_luxendo`, animation `luxendo`, CellposeAgent `common`, the KLB codec, shifter last. Workstation and node environments with an installer; `segment-distributed` retired; the Imaris loader on npe2 or absorbed; shared fixtures and an end-to-end smoke test | napari-luxendo, shifter, CellposeAgent, napari-imaris-loader | The same sample opens with the same shape, voxel size, levels and placement in every tool, and all existing tests pass | L |
| **2 Viewing shell and ingest** | One reader for lux, ims and tif, with progressive navigation and a display-pyramid cache. An ingest job: register, QC, shift check, mask and QC image, manifest. Mask review in napari; virtual shifts | shifter `progressive.py`, napari-luxendo preview cache, `shifter.headless` | A new processed folder becomes a registered sample with no manual steps, and opens in napari with its shifts applied | M |
| **3 Cell inspector v1** | The §7.3 inspector on existing cluster outputs; review tables; precision and recall statistics; colabel's review moved into it | shifter `mip_panel.py`, colabel statistics | Stepping through the cells of a whole-sample job stays responsive (target to agree, such as under 0.5 s per step), and reviews reload | M |
| **4 Segmentation lab, µSAM2 and registry** | **4a, first benchmark (EdU):** follow [the protocol](EDU_MODEL_EVALUATION_PROTOCOL.md). Its four helpers are written; annotate 3D test blocks with a neutral tool, and score the candidates at full resolution and at level 2, with your self-agreement as the ceiling. **4b, engine:** µSAM2 in the recipe, the napari lab and a cluster worker, with its environment and staged weights. **4c, loop:** registry, node sync and memory checks, dashboard drop-down; models × ROIs matrix; parity mode; submit from napari; Annotation dock; checkpointed training on the 20 GB node; automatic evaluation; publishing | napari-cellposesam; `train`, `evaluate`, `make-crops`; micro_sam 2.x; CellposeAgent | 4a: a model card for EdU, giving model, level, input and settings, with scores and cost per GPU type. 4c: annotate → train → evaluate → publish → a job uses the model on every node, and a parity-mode ROI matches the cluster | L |
| **5 Measurement and analysis** | `measure` job; label pyramids; TIFF input on the cluster. Co-label dock; shape explorer and gallery; table-based classifier across samples; `density` job and figures; project summaries | `quantify`, `merge.py`, colabel, `classify_cells` | On colabel's synthetic volume, mask-based co-label and density match the known answers; real-sample numbers rebuild from the manifest alone | L |
| **6 Movies** | Animation on the core reader; cells as a label pyramid, points or meshes; presets; a headless render job | napari-animation | A preset renders a sample's ortho pan and a cells-by-class orbit unattended | M |
| **7 Archive** | Raw data only (Q13). KLB without the duplicate ZIP; per-dataset verification; originals deleted only after a verified restore; archive and restore jobs spread over the nodes, one raw stack each; lazy KLB reader; companion `.ims` headers on every output, for converting by hand in Imaris File Converter | KLBLuxendo, shifter `fix_headers` | Archive → restore gives identical pixels and metadata, the restored `.lux.h5` opens in Luxendo's software and in napari, and its header converts in Imaris File Converter | M |
| **8 Whole brains (later, Q11)** | Atlas registration of a downsampled channel (BrainGlobe brainreg); cell centroids moved into atlas space; counts and densities per region, and the region-level figures of your 2021 analyses | cellfinder_data_analysis, the cellfinder fork | Per-region counts for a whole-brain sample match a manual check in a few regions | M |

Phases 3 and 7 can start as soon as phase 1's I/O is in place. Phase 3 works on the cluster's existing `cells.csv` and `seg.zarr`. Dropping the KLB ZIP (P1) is a small change that cuts archive size by more than half on its own.

Phase 4a, the EdU benchmark, can start now, before the core exists. It needs the released µSAM2 package, the existing cellpose tools, nnInteractive for annotation, and the protocol's four helpers, which are now written.

Before phase 5, measure how fast the RAID serves several nodes at once (§6.6), so the scheduler's limit for I/O-heavy jobs is a measured number.

---

## 10. Open questions

Your answers to questions 1–15 are recorded in §1.1. The open questions keep their numbers, and new ones start at 27.

**Needed before the phase they affect:**

16. **Licences.** Are non-commercial licences acceptable in your lab? nnInteractive's weights are CC BY-NC-SA 4.0, and the EdU protocol uses it to annotate the test blocks. If not, the µSAM2 annotator is the fallback. (Phase 4a)
17. **Time series.** I've assumed one timepoint per sample. Is that always true?

**New, from your latest answers:**

27. **Raw data volume.** About how much raw data does one sample produce, across all channels, tiles and cameras? It sets the archive's time and space budget. (Phase 7)
28. **Where archives go.** Do they stay on the same RAID, or go to a second device too? Must an archive be readable without these tools? KLB has Fiji, Matlab and C++ readers. (Phase 7)
29. **The job share.** Is CellposeAgent's `\\NAS\share` on the Hive's RAID, or on a separate NAS? Label outputs, about 100 GB per channel at level 2, are written there. (Phase 5)
30. **The EdU data.** Is the stack you'll annotate `Cam_right_00000.lux.h5` from the deconvolution report? Is there a second EdU sample, to check that results carry over? (Phase 4a)
31. **Acceptance criteria.** The protocol proposes these defaults:
    - F1 of at least 0.90 at IoU 0.5;
    - count error within ±5% overall;
    - count error within ±10% in each density stratum.

    Do they fit what your EdU analyses need? (Phase 4a)

**Later:**

18. Is level 2 the production segmentation level for every stain, or does it vary? The EdU protocol tests it for EdU, whose nuclei are only about 10 px across at level 2.
19. **Deconvolution: deferred** until the pipeline works (your answer). Then: should CellposeAgent's destriping and Richardson–Lucy become a standard step before segmentation, and does rdmpy have a role? The EdU ground truth can show whether it helps, without new annotation.
20. Co-label thresholds: set per sample, or calibrated once and reused across a batch imaged the same way?
21. What verdicts do you want to record in the inspector? Do reported counts need blinded random sampling with confidence intervals?
22. Density: per tissue volume or per region? What bin size? A 2D projection or a 3D volume? Per class?
23. Classification across samples: were the samples imaged with the same settings, or do intensity features need normalizing?
24. Movies: which kinds do you make most often, and should rendering run unattended?
25. Who else uses these tools: just you, or the lab? Windows only, or macOS too? This affects the installer, dashboard permissions and documentation.
26. Should the manifest and project catalog live on the Hive share, and is a small SQLite index acceptable there?
