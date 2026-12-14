# Canopy height and volume from a single top-down photograph

Code for the paper *Canopy Height and Volume Estimation for Precision Herbicide Application: An Evaluation
of Monocular Depth Pipelines from a Single Top-Down Photograph* (Sankaramaddi, Lee, Kim and Hong).

Each pipeline takes one top-down RGB photograph, taken at a known camera height, and returns canopy height
and volume. It has four stages: a vegetation mask, a monocular depth network, a ground anchor and a volume
operator. Pipelines are scored against a phone-LiDAR height-field reference and against manual measurements.

**Data:** photographs, LiDAR meshes, manual measurements and per-target estimates are on Zenodo:
https://doi.org/10.5281/zenodo.24024692. This repository holds only code. No data, results or model weights
are included.

## Layout

| Folder | Contents |
|---|---|
| `src/` | Pipeline modules: masks (`segmenters.py`, `segment_object.py`), depth back-ends (`depth_backends.py`, `metric3d_full.py`), ground anchors (`ground_plane.py`, `support_surface_anchor.py`), volume operators (`canopy_volume.py`, `geometry_ops.py`), the LiDAR height-field reference (`mesh_reference_volume.py`, `mesh_canopy_reference.py`) and the conformal label-step rule (`conformal.py`). |
| `volume_estimator/` | A small packaged version of the per-pixel pipeline (mask, depth, scale, volume). |
| `experiments/` | Analysis scripts. Each reads the data and `src/`, and writes JSON or CSV to `results/`. |
| `figures/make_paper_wr_figures.py` | Figures of the paper. |
| `third_party/mmcv_stub` | A minimal stand-in for `mmcv`, so Metric3D v2 loads without a CUDA build of mmcv. |

## Pipelines in the paper

Masks are used on plants; on objects all eight pipelines use the same object mask. "Matched" is the operator of
the LiDAR reference applied to the image.

| Paper label | Mask | Depth network, input | Ground anchor | Volume operator | Further calibration |
|---|---|---|---|---|---|
| P1 | HSV | Metric3D v2 ViT-Small, full frame | background median | per-pixel | – |
| P2 | ExG−ExR | Metric3D v2 ViT-Small, full frame | background median | matched | – |
| P3 | HSV | Metric3D v2 ViT-Small, full frame | background median | matched | – |
| P4 | ExG−ExR | Metric3D v2 ViT-Large, crop 6× | floor ring | matched | – |
| P5 | ExG−ExR | ZoeDepth, crop 3× | floor ring | matched | – |
| P6 | ExG−ExR | Depth Anything V2 outdoor, full frame | floor ring | matched | – |
| P7 | ExG−ExR | Metric3D v2 ViT-Small, full frame | floor ring | matched | relief calibration |
| P8 | ExG−ExR | MoGe-2 ViT-L, full frame | plane fitted in the photograph | matched | – |

The scripts that produce the numbers in the paper:

| Script | Output |
|---|---|
| `experiments/paper_0926_data.py` | per-target estimates of P1 to P7 (objects and plants) |
| `experiments/paper_p8_data.py` | per-target estimates of P8 |
| `experiments/newpipe_score.py`, `experiments/newpipe_select.py` | the 20 newer-model versions and the selection rule |
| `experiments/newpipe_gen_score.py` | the single-image 3D generators |
| `experiments/innov_reference_sampling.py`, `experiments/innov_dense_reference_rescore.py` | vertex and dense LiDAR references |
| `experiments/anchor_scale_audit.py` | sensitivity to camera height |
| `experiments/innov_conformal_label_step.py` | the conformal label-step decision |

## Installation

Tested with Python 3.13 on Linux.

```bash
python -m venv venv
./venv/bin/pip install -r requirements.txt
export PYTHONPATH=src:volume_estimator:experiments
```

Model weights are downloaded by each back-end from its own source the first time it runs: Metric3D v2
(torch.hub `yvanyin/metric3d`), Depth Anything V2, MoGe-2, UniDepth V2, Depth Pro and Depth Anything 3. The
3D generators (SAM 3D Objects, Hunyuan3D 2.1, TRELLIS.2) need their own repositories and gated weights. See
their pages.

## Running

Download the Zenodo data package. Run every script from the repository root, because data and output paths are
relative to it:

```bash
./venv/bin/python experiments/paper_0926_data.py
```

Photographs were taken from 100 cm with the main camera of an iPhone 16 Pro Max and resampled to 1920 px on the
long edge. The focal length at that size is 1384.2 px.

## Licence

MIT (see `LICENSE`). The depth networks and generators used here keep their own licences.

## Citation

Please cite the paper (details to be added on publication) and the Zenodo data set.
