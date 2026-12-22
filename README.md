# napari-cellposesam <img src="docs/_static/favicon.ico" width="50" title="cellpose" alt="cellpose" align="right" vspace = "50">

[![Documentation Status](https://img.shields.io/readthedocs/napari-cellposesam/latest)](https://napari-cellposesam.readthedocs.io/en/latest/)
[![tests](https://github.com/DBI-INFRA/napari-cellposesam/actions/workflows/test_and_deploy.yml/badge.svg)](https://github.com/DBI-INFRA/napari-cellposesam/actions)
[![PyPI version](https://img.shields.io/pypi/v/napari-cellposesam)](https://pypi.org/project/napari-cellposesam/)
[![Python version](https://img.shields.io/pypi/pyversions/napari-cellposesam)](https://pypi.org/project/napari-cellposesam/)
[![License](https://img.shields.io/pypi/l/napari-cellposesam.svg?color=green)](https://github.com/DBI-INFRA/napari-cellposesam/raw/main/LICENSE)
[![website](https://img.shields.io/website?url=https%3A%2F%2Fwww.cellpose.org)](https://www.cellpose.org)

A [napari] plugin for cell segmentation with [cellpose], including Cellpose-SAM (cellpose 4).

This is a fork of [MouseLand/cellpose-napari](https://github.com/MouseLand/cellpose-napari), the original plugin by Carsen Stringer. It adds:

- support for Cellpose-SAM (`cpsam`) and Cellpose3 models in the same
  environment and UI
- z/channel axis selection for 3D and 4D images
- compatibility with new napari versions

## What this fork adds

This fork ([janfpl/napari-cellposesam](https://github.com/janfpl/napari-cellposesam)) builds on [DBI-INFRA/napari-cellposesam](https://github.com/DBI-INFRA/napari-cellposesam) at commit `12743aa`. It adds:

- **Apple silicon fix:** bfloat16 is used only on CUDA GPUs. On Apple GPUs (MPS) it stopped segmentation with an error.
- **Progress bar:** segmentation shows tiles done, time per tile and time remaining.
- **Scrollable widget:** the dock widget scrolls instead of squashing its rows on small screens.
- **Cell groups section:** a collapsible section at the bottom of the widget for sorting segmented cells into groups.
  - Measure every cell's size, shape and colour.
  - Define groups by drawing polygons on the image, gating in [napari-clusters-plotter](https://github.com/BiAPoL/napari-clusters-plotter), or marking single cells with points.
  - Train a random-forest classifier, see which features separate the groups, and review the least certain cells.
  - Keep adding training data image by image, and classify whole folders.
  - Save and reopen whole napari sessions.
- **Luxendo `.lux.h5` import:** open Luxendo light-sheet volumes (one HDF5 file per channel) lazily, as multiscale layers when the files carry resolution pyramids, scaled in µm from their metadata, and segment them at full resolution. See [Opening Luxendo `.lux.h5` volumes](#opening-luxendo-luxh5-volumes).
- **Segment an ROI:** test settings on a rectangle and a range of planes of a large stack, without cropping it first. Only that region is read and segmented, and the results line up with the full image. See [Segmenting an ROI](#segmenting-an-roi).
- **Co-labelling at scale (`colabel-cells`):** counts which EdU+ (or any reference-channel) nuclei co-label with nuclear markers such as Sox9 and Olig2 across terabyte light-sheet volumes, without segmentation masks. See [Co-labelling of nuclear markers](#co-labelling-of-nuclear-markers-colabel-cells).
- **Scripts** in [`scripts/`](scripts) for whole datasets on the command line:
  - `cellpose_pipeline.py`: training, evaluation, tiled 2D and 3D segmentation, zarr conversion and quantification;
  - `classify_cells.py`: the same classifier as the Cell groups section;
  - `eval_blocks.py`, `score_blocks.py` and `run_musam2_blocks.py`: compare 3D models (Cellpose-SAM, µSAM2) on annotated test blocks, following the [EdU protocol](docs/EDU_MODEL_EVALUATION_PROTOCOL.md).

Install this fork:

```
pip install "napari[all]" "git+https://github.com/janfpl/napari-cellposesam.git"
```

[CELLPOSE_SAM_SOP.md](CELLPOSE_SAM_SOP.md) is a step-by-step protocol, from annotation and training to segmentation, classification and quantification. [CELLPOSE_SAM_TOOLS.md](CELLPOSE_SAM_TOOLS.md) lists every change and gives installation steps for macOS and Windows 11. [docs/INTEGRATION_PLAN.md](docs/INTEGRATION_PLAN.md) is the plan for joining the light-sheet tools into one workflow.

The cellpose code was written by Carsen Stringer and Marius Pachitariu. To learn about Cellpose, read the [**paper**](https://t.co/kBMXmPp3Yn?amp=1) or watch this [**talk**](https://t.co/JChCsTD0SK?amp=1).

For problems with this plugin, open an [issue](https://github.com/DBI-INFRA/napari-cellposesam/issues). For problems with cellpose itself, open an [issue](https://github.com/MouseLand/cellpose/issues) on the cellpose repo.

If you use this plugin, please cite the [cellpose paper](https://www.nature.com/articles/s41592-020-01018-x), the Cellpose3 paper if you use the Cellpose3 models, and the Cellpose-SAM paper if you use the `cpsam` models (see the [cellpose repo](https://github.com/MouseLand/cellpose) for the references):

```bibtex
@article{stringer2021cellpose,
  title={Cellpose: a generalist algorithm for cellular segmentation},
  author={Stringer, Carsen and Wang, Tim and Michaelos, Michalis and Pachitariu, Marius},
  journal={Nature Methods},
  volume={18},
  number={1},
  pages={100--106},
  year={2021},
  publisher={Nature Publishing Group}
}
```

![napari-cellposesam segmenting the 2D sample image](https://raw.githubusercontent.com/DBI-INFRA/napari-cellposesam/main/docs/_static/gui.png)

## Installation

### Installer

The installer sets up napari and napari-cellposesam with the PyTorch build for your computer, and adds a desktop shortcut that opens napari with the plugin. You do not need Python or conda.

- **Windows:** download `napari-cellposesam-setup.exe` from the newest [release](https://github.com/DBI-INFRA/napari-cellposesam/releases) and run it.
- **macOS and Linux:** open a terminal and run:

  ```
  curl -LsSf https://raw.githubusercontent.com/DBI-INFRA/napari-cellposesam/main/installer/install.sh | sh
  ```

The installer offers to download the Cellpose-SAM model (about 1.2 GB) while it installs. The model goes to `~/.cellpose/models`, where any cellpose install finds it, so uninstalling keeps it.

[installer/README.md](installer/README.md) has the other ways to install, and how to update and uninstall.

### pip

Requires Python 3.11 or newer. We recommend a fresh environment, e.g. with conda:

```
conda create -n napari-cellposesam python=3.12
conda activate napari-cellposesam
```

Install napari and the plugin with pip:

```
pip install "napari[all]" napari-cellposesam
```

Or install the plugin from the napari plugin manager (Plugins > Install/Uninstall Plugins).

To install the latest development version from GitHub:

```
pip install git+https://github.com/DBI-INFRA/napari-cellposesam
```

If you have issues installing cellpose, see the [cellpose installation docs](https://cellpose.readthedocs.io/en/latest/installation.html).

### Cellpose3 models

The plugin installs cellpose 4, which provides the Cellpose-SAM and CPDINO models. The Cellpose3 models (`cyto3`, `nuclei`, etc.) are in the same model list. They need cellpose 3, which the plugin offers to download the first time you run one. It downloads cellpose 3.1.1.3 into a private folder without touching the installed cellpose, and installs [numba](https://numba.pydata.org) if it is missing. The plugin then picks the right cellpose version for each model, including custom models.

The private copy is in `~/.cellpose/napari-cellposesam/cellpose-3.1.1.3-format1/_cellpose3` (`~` is your user folder, also on Windows). To keep it elsewhere, set the environment variable `NAPARI_CELLPOSESAM_CACHE` to a folder that then takes the place of `~/.cellpose/napari-cellposesam`. To reset it, delete `~/.cellpose/napari-cellposesam` (or the folder `NAPARI_CELLPOSESAM_CACHE` names): the plugin offers to download cellpose 3 again the next time you run a Cellpose3 model.

To run the same download ahead of time, so that napari never prompts:

```
python -m napari_cellposesam fetch-cellpose3
```

The download goes to the home folder of whoever runs the command. For an environment shared by several users, set `NAPARI_CELLPOSESAM_CACHE` to a shared folder, both when running the command and for everyone who uses the environment. Users only need read access to it.

Both need internet access and pip in the environment. If the environment has no pip, as in some uv-created ones, the plugin asks you to install it first.

Don't install `cellpose-napari` next to this plugin. It lists the Cellpose3
models, but with cellpose 4 installed it ignores the selected model and runs
Cellpose-SAM, thus breaking it.

### GPU

cellpose runs on CPU, NVIDIA GPUs (CUDA) and Apple silicon (MPS). The plugin uses a GPU automatically if torch can see one, for both the cellpose 4 and the Cellpose3 models.

- **Apple silicon:** nothing to do, the torch from PyPI supports MPS.
- **NVIDIA on Linux:** the torch from PyPI is a CUDA build, so it usually works as installed.
- **NVIDIA on Windows:** the torch from PyPI is CPU-only. In a fresh environment, install torch and torchvision from the PyTorch index first, with the CUDA version the [PyTorch selector](https://pytorch.org/get-started/locally/) gives for your driver, then napari and the plugin, e.g.:

  ```
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
  pip install "napari[all]" napari-cellposesam
  ```

  If the plugin is already installed, reinstall torch and torchvision together instead:

  ```
  pip install --force-reinstall --no-deps torch torchvision --index-url https://download.pytorch.org/whl/cu126
  ```

Check that torch sees the GPU:

```
python -c "import torch; print('cuda', torch.cuda.is_available(), 'mps', torch.backends.mps.is_available())"
```

### Optional: CPDINO models

The CPDINO models need [DINOv3](https://github.com/facebookresearch/dinov3), which is not on PyPI and so is not installed automatically. The plugin offers to install it when you run segmentation with a CPDINO model, or install it yourself:

```
pip install git+https://github.com/facebookresearch/dinov3
```

Without it, cellpose logs a `Could not import CPDINO` warning on startup. This is harmless if you don't use those models.

### Upgrading

```
pip install --upgrade napari-cellposesam cellpose
```

If you installed a CUDA build of torch, upgrade torch the same way you installed it, or pip may replace it with the CPU-only build.

Coming from 0.1.x with a separate cellpose 3 environment (`cellpose<4`): from 0.2.0 that environment is no longer needed, since one environment runs both the Cellpose3 and the cellpose 4 models. Upgrading it with the command above moves it to cellpose 4, and the plugin downloads cellpose 3 the first time you run a Cellpose3 model.

## Usage

Open napari with the plugin docked:

```
napari -w napari-cellposesam
```

Sample data is available under File > Open Sample > napari-cellposesam.

### Opening Luxendo `.lux.h5` volumes

Luxendo acquisitions store one channel per flat HDF5 file: the full-resolution volume in `Data`, optional resolution pyramid levels in `Data_W_H_D` (downsampled W× in X, H× in Y, D× in Z), and a JSON `metadata` dataset with the voxel size and channel description. The reader follows the Luxendo support in [shifter](https://github.com/janfpl/shifter).

- Click **open .lux.h5 file(s)…** or **open .lux.h5 folder…** at the top of the cellpose widget, or drag the files or folder onto napari (pick *napari-cellposesam* if napari asks which reader to use), or run `napari path/to/folder --plugin napari-cellposesam`.
- Each file becomes one image layer, named after the file and its channel description. Several channels open in additive colours.
- Data is read lazily from disk. When the file has pyramid levels the layer is multiscale, so large volumes browse smoothly.
- The layer is scaled in µm from `voxel_size_um` and its axes are labelled `z, y, x`. The widget picks the Z axis from the labels, and 3D segmentation takes its anisotropy (Z spacing over XY spacing) from the scale.
- Segmentation always runs on the full-resolution `Data`, which is read into memory when you press *run segmentation*. For very large volumes, segment an ROI (below) to test settings, then use `segment-distributed` in [`scripts/`](scripts) for the whole volume.
- In a folder, `main*` header files and Imaris / BigDataViewer sidecars (`*.ims`, `*_bdv.h5`, `*_bdv.xml`) are skipped. Any `.h5` file with a top-level `Data` dataset is accepted.
- Saved sessions reopen each channel from its `.lux.h5` file.

### Segmenting an ROI

3D segmentation of a whole light-sheet stack can need hundreds of GB of memory: cellpose upsamples Z by the anisotropy and keeps several float32 copies of the volume. To try settings on part of it:

1. Tick **segment only inside an ROI** at the bottom of the widget.
2. Click **draw ROI rectangle**, then drag a rectangle over the region on the image. The rectangle is a shapes layer named `ROI`; with several rectangles, the selected ones (or else the last one drawn) set the ROI.
3. Set **first plane** and **last plane**, or move to a plane and click **first plane = current plane** / **last plane = current plane**. Both planes are included.
4. Click **run segmentation**.

Only the ROI is read from disk, so this works on lazily loaded `.lux.h5` and zarr layers. The results (`<image>_roi_cp_masks_000` and the rest) are placed over the ROI in the full image, and a hidden `<image>_roi` layer holds the ROI's image so the Cell groups section can measure the cells.

### Co-labelling of nuclear markers (`colabel-cells`)

`colabel-cells` answers questions such as "what fraction of EdU+ nuclei are Sox9+, Olig2+ or both?" for whole light-sheet volumes. It is object-based co-labelling (cell counts and percentages), not pixel colocalization coefficients such as Pearson's or Manders'. Those coefficients measure signal overlap, not which cells carry a marker. When every marker is nuclear, a sphere at the centre of each nucleus measures it as well as a mask does, at a fraction of the cost. So `colabel-cells` detects nucleus centres instead of segmenting.

```
colabel-cells run --ref EdU=ch0.lux.h5 --marker Sox9=ch1.lux.h5 --marker Olig2=ch2.lux.h5 \
    --out results/animal1 --nucleus-diameter-um 8 --workers 16
colabel-cells review    --out results/animal1 --n 150                    # blinded calibration round
colabel-cells view      --out results/animal1 --review                   # score review.csv: 1 / 0 per channel
colabel-cells calibrate --out results/animal1
colabel-cells classify  --out results/animal1                            # now with calibrated thresholds
colabel-cells review    --out results/animal1 --name validation --n 150  # independent round
colabel-cells view      --out results/animal1 --review --name validation
colabel-cells agreement --out results/animal1 --name validation          # kappa to report
colabel-cells combine results/*/ --out results/all.csv                   # one row per animal
```

- **Detection.** The volume is processed in blocks, in parallel and resumable, reading `.lux.h5` files directly at any pyramid level (`--level`). Blocks outside the tissue are skipped, using the coarsest pyramid level to find them. Nucleus centres are found with a blob filter tuned to `--nucleus-diameter-um`. A Hessian test (`--min-blobness`) rejects edges such as the tissue surface.
- **Measurement.** Each channel is measured in a sphere at 0.6 × the nuclear radius. Its local background is the 25th percentile of a shell at 1.5–2.5 × the radius, so neighbouring nuclei don't count. The contrast (sphere over background) cancels depth attenuation.
- **Thresholds without controls.**
  - Random tissue positions give an empirical null for each channel. A nucleus is provisionally positive when its contrast is k standard deviations above that background (k = 4 by default), with the background estimated from its lower side so dense markers don't inflate it, *and* at least `--min-fold` (default 1.5×) above it.
  - A mixture fit and Otsu are reported as cross-checks, with warnings when they disagree.
  - The automatic thresholds are provisional: negative nuclei often carry faint nonspecific signal, and nothing in the data alone says where "positive" starts. `calibrate` sets the thresholds from your blinded calls instead (with a cross-validated κ), and `agreement` on a second, independent blinded round gives the agreement to report.
- **Outputs.**
  - `cells.csv`: one row per candidate, with µm coordinates, per-channel intensity and contrast, and calls.
  - `summary.json`: counts and % of EdU+ per class with 95% Wilson intervals, thresholds and warnings. The warnings cover possible bleed-through (marker signal rising with EdU in marker-negative cells) and depth drift (% positive changing with depth).
  - `scores.png`: histograms with every threshold rule drawn.
- **Before running.** Register the channels with [shifter](https://github.com/janfpl/shifter) first: at nucleus scale, a few microns of chromatic offset turns positive cells negative.
- **Speed.** About 5 MB/s of reference channel per CPU core, with all channels measured: roughly 50 core-hours per terabyte of reference channel before empty blocks are skipped, and a quarter of that at `--level Data_2_2_1`. The measurement sphere should stay at least a voxel wide along each axis, which the tool checks.

Detailed usage is described in the [documentation](https://napari-cellposesam.readthedocs.io/).

## Contributing

Contributions are welcome. For development, clone the repo and install it in editable mode with the test dependencies:

```
pip install -e ".[testing]"
pytest
```

## License

Distributed under the terms of the [BSD-3] license, "napari-cellposesam" is free and open source software.

## Dependencies

napari-cellposesam relies on:
- [napari](https://napari.org)
- [magicgui](https://napari.org/magicgui/)
- [cellpose], which in turn uses [torch](https://pytorch.org/), [numpy](https://numpy.org/), [scipy](https://scipy.org/), [opencv](https://opencv.org/) and others
- [h5py](https://www.h5py.org) and [dask](https://www.dask.org), to read Luxendo `.lux.h5` volumes lazily
- [numba](https://numba.pydata.org), which the plugin installs the first time you run a Cellpose3 model

[napari]: https://github.com/napari/napari
[cellpose]: https://github.com/MouseLand/cellpose
[BSD-3]: http://opensource.org/licenses/BSD-3-Clause
