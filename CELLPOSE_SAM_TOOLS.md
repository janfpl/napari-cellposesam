# Cellpose-SAM tools: napari-cellposesam changes and segmentation pipeline

This package holds two changes to the napari-cellposesam plugin and two scripts for segmenting and quantifying whole datasets with Cellpose-SAM. It explains what changed and why, how to put the changes into a fork of the plugin, and how to install everything on a new Mac or Windows 11 machine.

## Contents

| Path | What it is | Where it goes in your fork |
| --- | --- | --- |
| `napari_cellposesam/_dock_widget.py` | The plugin's widget with both changes, based on upstream commit `12743aa` | Replaces the same file |
| `napari_cellposesam/_progress.py` | New module: tile counting and the progress bar | New file, same folder |
| `patches/napari-cellposesam_bf16-and-progress_vs-12743aa.diff` | The same two changes as a diff, for review or `git apply` | Not needed in the repo |
| `scripts/cellpose_pipeline.py` | Command-line pipeline: crops, training, evaluation, batch segmentation, quantification | `scripts/` |
| `scripts/napari_cellpose_progress_patch.py` | Applies both plugin changes to a plugin installed from PyPI (no fork needed) | `scripts/` |
| `scripts/classify_cells.py` | Sorts segmented cells into cell types with a random-forest classifier trained on example cells marked in napari | `scripts/` |
| `CELLPOSE_SAM_SOP.md` | Step-by-step SOP: segmentation, fine-tuning, QC, quantification and cell-type classification | Repo root, or `docs/` |
| `CELLPOSE_SAM_TOOLS.md` | This guide | Repo root, or `docs/` |

## Upstream sources

| Project | Repository | Version these changes are based on | License |
| --- | --- | --- | --- |
| napari-cellposesam (napari plugin) | <https://github.com/DBI-INFRA/napari-cellposesam> | `main` at commit `12743aa` (Dec 2026, six commits after the v0.3.2 release) | BSD-3-Clause |
| Cellpose (Cellpose-SAM model and library) | <https://github.com/MouseLand/cellpose> | 4.2.1.1 (used unchanged) | BSD-3-Clause |

Keep the upstream `LICENSE` file and copyright notices in your fork. Both licenses allow modified versions as long as the license text stays with them.

## Changes

### 1. bfloat16 only on NVIDIA GPUs (`_dock_widget.py`)

**Problem:** the widget loaded Cellpose-SAM in bfloat16 (half precision) on every GPU. On Apple GPUs (MPS) with older PyTorch builds or macOS versions, this crashes when the model loads, with `TypeError: BFloat16 is not supported on MPS`.

**Fix:** bfloat16 is used only when the device is CUDA. Apple GPUs and CPUs run at float32, which uses about 1.2 GB for the model instead of about 0.6 GB. Results are the same; float32 is slightly more precise.

```diff
-            # bf16 is ~8x slower than fp32 on CPUs without native bf16 support
+            # bf16 only on CUDA: it is ~8x slower than fp32 on CPUs without native bf16
+            # support, and Apple GPUs (MPS) reject it with older PyTorch or macOS
+            # ("BFloat16 is not supported on MPS")
             if 'use_bfloat16' in inspect.signature(models.CellposeModel).parameters:
-                model_kwargs['use_bfloat16'] = device.type != 'cpu'
+                model_kwargs['use_bfloat16'] = device.type == 'cuda'
```

### 2. Progress bar in the widget (`_dock_widget.py`, new `_progress.py`)

**Problem:** the widget showed only a spinner, so a long run on a large image looked the same as a stuck one.

**What it shows now**, below "run segmentation":

- While the network runs: a bar (`8 / 12 tiles (66%)`) and a status line, for example `network: 8/12 tiles · 0.42 s/tile · ~35 s left · 18 s elapsed`.
  - Seconds per tile is measured after the first batch, so GPU warm-up doesn't skew the time remaining.
  - 3D stacks show `pass 1/3` to `pass 3/3`, one per direction the network processes.
- While masks are built from the network output: a moving bar and a timer (`computing masks from flows… 12 s`). This step has no fixed amount of work to count.

**How it works:** during a run, `_progress.TileProgress` temporarily wraps three cellpose functions: `run_net` (one call per image or 3D pass, used to compute the tile total), `_forward` (one call per batch of tiles, used to count progress) and `CellposeModel._compute_masks` (the mask step). The original functions are restored when the run ends. `model.eval` runs in a helper thread while the widget's existing worker reports status every 0.5 s. The helper thread sets `torch.no_grad()`, because that setting doesn't carry over between threads. Four small edits in `_dock_widget.py` connect this to the widget:

1. Calling `CP.eval` through `run_with_progress`.
2. Adding the progress bar under the spinner row.
3. Updating the bar when the worker yields `(text, done, total)`.
4. Hiding the bar when the run ends.

The tile count reproduces cellpose 4's `run_net` tiling: 256-px tiles with 10% overlap, padding, and the rescale from `diameter`. If a future cellpose changes `run_net`, the bar falls back to a count without a total instead of failing.

### 3. `scripts/cellpose_pipeline.py` (new)

A command-line pipeline for whole datasets. Run `python cellpose_pipeline.py <command> -h` for every option.

| Command | Purpose |
| --- | --- |
| `make-crops` | Cut random YX, YZ and XZ training crops from 2D or 3D images and split off a test set; Z is upsampled by `--anisotropy` |
| `train` | Fine-tune Cellpose-SAM on GUI annotations (`_seg.npy`) or `_masks` label images, always starting from a built-in model |
| `evaluate` | Average precision at several IoU thresholds, plus precision and recall, for models (or a second annotator's labels) on held-out data |
| `segment` | Batch-segment a file or folder: resumable, logs every file, writes `<name>_masks.tif` and `run_params.json` |
| `to-zarr` | Convert TIFF or HDF5 (including BigDataViewer-style `.h5`) to chunked zarr, in chunks so the volume never has to fit in memory |
| `segment-distributed` | Blockwise segmentation of larger-than-memory 3D volumes, using cellpose's distributed module |
| `quantify` | Per-object size, centroid, bounding box and intensity in physical units, block by block, plus a per-image summary |

Safeguards and fixes built into the script:

- **bfloat16 only on CUDA**, as in change 1.
- **Model names are checked.** Cellpose silently falls back to its default model when a name is misspelled; the script stops with an error instead.
- **Progress for `segment`:** the same tile bar, seconds per tile and time remaining as the widget, plus a timer for the mask step. Add `--no-progress` when logging to a file.
- **Memory check before each 2D image:** it prints the tile count and an estimate of the memory needed, and warns if that exceeds about 60% of RAM. Cellpose keeps every tile of a 2D image in memory at once, so a whole slide-scanner image (for example 40,000 × 60,000 px) needs well over 100 GB.
- **zarr 3 guard:** cellpose 4.2.1's distributed module uses the zarr 2 API, so the script stops with `pip install "zarr<3"` instead of a TypeError.
- **Single-block guard:** cellpose's block-merging step crashes when only one block needs processing, so the script asks you to use `segment` or a smaller `--blocksize`.
- **Records:** every step writes its parameters and software versions (cellpose, torch, Python, GPU) as JSON next to its output.

### 4. `scripts/napari_cellpose_progress_patch.py` (new)

Applies changes 1 and 2 to a plugin installed from PyPI, for machines that don't use your fork:

```bash
python napari_cellpose_progress_patch.py           # patch the installed plugin (keeps a backup)
python napari_cellpose_progress_patch.py --undo    # restore the backup
python napari_cellpose_progress_patch.py --target path/to/napari_cellposesam   # patch a source folder
```

It matches exact lines of code, changes nothing if the plugin no longer matches, and is safe to run twice. Upgrading the plugin from PyPI overwrites the patch, so run it again after an upgrade. It works on napari-cellposesam 0.3.2 and on upstream `main` at `12743aa`.

## Put the changes into your fork

1. On GitHub, open <https://github.com/DBI-INFRA/napari-cellposesam> and click **Fork**.
2. Clone your fork and make a branch:

   ```bash
   git clone https://github.com/<your-username>/napari-cellposesam.git
   cd napari-cellposesam
   git checkout -b cellpose-sam-tools
   ```

3. Add the changes. Use either option, not both:
   - **Copy:** copy `napari_cellposesam/_dock_widget.py` and `napari_cellposesam/_progress.py` over the files of the same name, and copy `scripts/`, `CELLPOSE_SAM_SOP.md` and `CELLPOSE_SAM_TOOLS.md` into the repo root. This is exact only if your fork's `main` is still at upstream commit `12743aa` (check with `git log -1 --oneline`).
   - **Apply the diff** (better if upstream has moved on): `git apply --3way path/to/patches/napari-cellposesam_bf16-and-progress_vs-12743aa.diff`, then copy `scripts/`, `CELLPOSE_SAM_SOP.md` and `CELLPOSE_SAM_TOOLS.md`. If the diff no longer applies, run `python scripts/napari_cellpose_progress_patch.py --target napari_cellposesam` instead. It finds the same spots by content and adds short marker comments.
4. Commit and push:

   ```bash
   git add napari_cellposesam scripts CELLPOSE_SAM_SOP.md CELLPOSE_SAM_TOOLS.md
   git commit -m "Use bfloat16 only on CUDA; add tile progress bar; add Cellpose-SAM pipeline scripts"
   git push -u origin cellpose-sam-tools
   ```

5. Merge the branch into your fork's `main` on GitHub, or install from the branch (below).
6. To pick up later upstream fixes:

   ```bash
   git remote add upstream https://github.com/DBI-INFRA/napari-cellposesam.git
   git fetch upstream
   git merge upstream/main
   ```

The plugin's version number comes from git tags (`setuptools_scm`). Install your fork with git, as in the steps below. A downloaded ZIP of the repo has no git history, so it fails to install with a "unable to detect version" error.

## Install on a new machine

Use a fresh conda environment from **Miniforge** on both systems. Replace `<your-username>` with your GitHub name. Add `@cellpose-sam-tools` to the end of the git URL if the changes are still on that branch.

### macOS (Apple silicon: M1–M4)

Requirements: an Apple-silicon Mac on macOS 14 or newer (current PyTorch Mac builds need macOS 14+). 16 GB of RAM or more is recommended.

```bash
# 1. Native Apple-silicon conda (installs to ~/miniforge3; leaves any other conda alone)
curl -L -O https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-MacOSX-arm64.sh
bash Miniforge3-MacOSX-arm64.sh -b -p ~/miniforge3
source ~/miniforge3/etc/profile.d/conda.sh

# 2. Environment
conda create -y -n cellpose-sam python=3.12 git
conda activate cellpose-sam
python -c "import platform; print(platform.machine())"      # must print arm64

# 3. napari + your fork of the plugin (brings cellpose 4 and PyTorch with Apple-GPU support)
python -m pip install "napari[all]" "git+https://github.com/<your-username>/napari-cellposesam.git" h5py hdf5plugin scikit-learn pandas

# 4. Check
python -c "import torch, numpy; print(torch.__version__, numpy.__version__, 'Apple GPU:', torch.backends.mps.is_available())"
```

Step 4 should print a current torch, NumPy 2.x and `Apple GPU: True`, with no warning text.

**Don't use an Intel (x86_64) Anaconda on an Apple-silicon Mac.** Older Anaconda installs in `~/opt/anaconda3` are often Intel builds running through Rosetta. In such an environment pip can only install PyTorch 2.2.2, the last Intel-Mac release, which is built for NumPy 1.x. That combination fails with `A module that was compiled using NumPy 1.x cannot be run in NumPy 2.x` and `Numpy is not available`. If step 2 prints `x86_64`, you are in such an environment. Intel Macs themselves aren't supported by this setup, for the same reason.

### Windows 11

Requirements: Windows 11, 64-bit. An NVIDIA GPU with 8 GB+ of video memory is strongly recommended; without one, everything runs on the CPU, which is fine for small crops but slow for whole images.

1. Download and run **Miniforge3-Windows-x86_64.exe** from <https://github.com/conda-forge/miniforge/releases/latest> ("Just Me", default options).
2. From the Start menu, open **Miniforge Prompt** and run:

   ```bat
   conda create -y -n cellpose-sam python=3.12 git
   conda activate cellpose-sam
   ```

3. **NVIDIA GPU only:** install PyTorch with CUDA first. PyTorch's builds on PyPI for Windows are CPU-only. Use the command the selector at <https://pytorch.org/get-started/locally/> gives for Windows, Pip and the newest CUDA. For PyTorch 2.15 that's:

   ```bat
   python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132
   ```

   This needs a recent NVIDIA driver. Skip this step on machines without an NVIDIA GPU.

4. Install napari and your fork:

   ```bat
   python -m pip install "napari[all]" "git+https://github.com/<your-username>/napari-cellposesam.git" h5py hdf5plugin scikit-learn pandas
   ```

5. Check:

   ```bat
   python -c "import torch, numpy; print(torch.__version__, numpy.__version__, 'CUDA:', torch.cuda.is_available())"
   ```

   With an NVIDIA GPU this must print `CUDA: True` and a torch version ending in `+cu132` (or the CUDA version you chose). `False` means step 3 was skipped, or the driver is too old for that CUDA build; update the driver or pick an older CUDA build on pytorch.org.

### Both systems: first run

```bash
conda activate cellpose-sam           # macOS: run "source ~/miniforge3/etc/profile.d/conda.sh" first in a new Terminal
napari -w napari-cellposesam
```

- The first segmentation downloads the Cellpose-SAM weights (about 1.2 GB) to `~/.cellpose/models` (Windows: `%USERPROFILE%\.cellpose\models`). The status line shows "downloading…" until that finishes.
- `Could not import CPDINO` in the terminal is harmless. CPDINO is an optional second model family.
- On a machine that uses the plugin from PyPI rather than your fork, run `python scripts/napari_cellpose_progress_patch.py` once after installing.

## Using the pipeline script

macOS (bash/zsh):

```bash
python scripts/cellpose_pipeline.py segment --model cpsam_v2 --out ~/cellpose_test -v \
    --input "/Users/<you>/Desktop/images/sample.tif"
python scripts/cellpose_pipeline.py quantify --masks ~/cellpose_test --images "/Users/<you>/Desktop/images" \
    --voxel-size 0.65 0.65 --out ~/cellpose_quant
```

Windows (Miniforge Prompt): use `^` instead of `\` to continue a line, quote paths that contain spaces, and use `%USERPROFILE%` where macOS uses `~`:

```bat
python scripts\cellpose_pipeline.py segment --model cpsam_v2 --out "%USERPROFILE%\cellpose_test" -v ^
    --input "C:\Users\<you>\Desktop\images\sample.tif"
```

The full procedure is in [`CELLPOSE_SAM_SOP.md`](CELLPOSE_SAM_SOP.md). It covers the baseline check, annotation, fine-tuning, evaluation, batch and distributed segmentation, QC, quantification and cell-type classification. `python scripts/cellpose_pipeline.py -h` lists every command.

## Known issues and fixes

| Symptom | Cause | Fix |
| --- | --- | --- |
| `TypeError: BFloat16 is not supported on MPS` | Upstream widget uses bfloat16 on Apple GPUs | Fixed by change 1 (fork or patch script) |
| `compiled using NumPy 1.x cannot be run in NumPy 2.x`, `Numpy is not available`, spinner never stops | Intel (x86_64) Python on an Apple-silicon Mac → PyTorch 2.2.2 | Reinstall with arm64 Miniforge (see macOS above). Downgrading NumPy breaks other packages |
| Spinner or progress bar runs for a very long time on a slide-scanner image | Whole-slide image is too large to hold in memory | Crop regions of a few thousand pixels per side; the pipeline script's memory check reports this up front |
| `OME series contains index out of range` when opening a slide-scanner `.ome.tif` | The file's OME metadata lists more planes than it contains | Harmless: tifffile ignores the bad metadata and reads the image |
| `TypeError: open() takes from 0 to 1 positional arguments` in `segment-distributed` | zarr 3 installed | `pip install "zarr<3"` in that environment (the script checks this) |
| `segment-distributed` crashes with only one block | cellpose's block merging needs at least two blocks | Use `segment`, or a smaller `--blocksize` |
| `CUDA: False` on Windows with an NVIDIA GPU | CPU-only PyTorch from PyPI, or driver too old | Reinstall PyTorch from the CUDA index (Windows step 3); update the NVIDIA driver |
| Installing the fork from a downloaded ZIP fails with a version error | The plugin's version comes from git tags | Install with `git+https://…` as shown |

## What was tested

- **Widget, both changes, on upstream `12743aa` and on 0.3.2:** run headless with napari 0.10.0 and cellpose 4.2.1.1 on a 520 × 700 RGB image. The bar counted 0 → 8 → 12 tiles with seconds per tile and time remaining, switched to the mask timer, cleared at the end, and the masks layer was created. The test machine had no display or GPU, so it ran on the CPU without the napari canvas.
- **The diff:** applies cleanly to upstream `12743aa` and reproduces the files in `napari_cellposesam/`.
- **Patch script:** tested on upstream `12743aa`, a fresh 0.3.2, and a 0.3.2 that already had both changes (it reports that and changes nothing).
- **Pipeline script:** every command was run on synthetic 2D and 3D data with cellpose 4.2.1.1. Quantification matches scikit-image `regionprops`. Training was tested through cellpose's real training loop with a small stand-in network; the full Cellpose-SAM network needs more memory than the test machine had.
- **On real hardware:** Cellpose-SAM segmentation with the plugin and the pipeline script ran on an Apple-silicon MacBook Air in an arm64 Miniforge environment.
- **Not tested yet:**
  - The progress bar on an Apple GPU.
  - Anything on an NVIDIA GPU or on Windows. All file handling uses portable path code, and the memory check is skipped where the OS doesn't report RAM.
  - The upstream test suite, which needs the real model weights and a display.
