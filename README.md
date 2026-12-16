# Sp-Lite: Lightweight 4D Human Reconstruction from 2D Video

<p align="center">
  <img src="assets/demo.gif" alt="Textured 3D human reconstructed frame by frame from a 2D video" width="280">
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/adityadalal4/Sp-Lite---Lightweight-4D-Splatting/blob/main/Untitled4.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a>
  <img src="https://img.shields.io/badge/python-3.8%2B-blue" alt="Python 3.8+">
  <img src="https://img.shields.io/badge/PyTorch-1.13-ee4c2c" alt="PyTorch 1.13">
  <img src="https://img.shields.io/badge/YOLO-segmentation-00b894" alt="YOLO segmentation">
  <img src="https://img.shields.io/badge/GPU-%3C15%20GB-6c5ce7" alt="Under 15 GB GPU">
</p>

<p align="center">
  <a href="https://adityadalal4.github.io/demo/human-motion.html"><b>▶ Try the interactive 3D demo</b></a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#getting-started">Getting started</a> ·
  <a href="#limitations">Limitations</a>
</p>

**Sp-Lite turns an ordinary video of a person into a moving, textured 3D model: a "4D" human (3D + time).**
It finds the main person in each frame, reconstructs a full-body 3D mesh for every frame, colors each mesh
from the original pixels, and plays the sequence back as an animation you can rotate in a browser.

The goal is a pipeline that is **light enough to run in Google Colab on a single GPU**, while staying
competitive with much heavier state-of-the-art models.

## Highlights

- **Video in, animated 3D out.** Works from any video or GIF of a single person; no multi-camera rig, depth sensor or motion capture.
- **Consistent subject tracking.** YOLO segmentation with multi-object tracking locks onto one person, even when other people are in the frame.
- **Full-body textured meshes.** ECON produces clothed 3D body meshes; a custom projection step paints them with colors from the video, including the back of the body that the camera never sees.
- **Browser playback.** The whole sequence is exported as a single interactive HTML file that anyone can open.
- **Lightweight.** Runs in under 15 GB of GPU memory and stays within ±10% of SAM-3D on our target metrics. We evaluated shape consistency and semantic similarity to the input with CLIP-based metrics.

## Results

<p align="center">
  <img src="assets/frames.png" alt="Five frames of the reconstructed 3D human across the sequence" width="800">
  <br><sub>Frames 1, 11, 21, 31 and 41 of a 41-frame reconstruction, each a full textured 3D mesh.</sub>
</p>

| | Sp-Lite |
| --- | --- |
| Input | A single monocular video or GIF |
| Output | One textured 3D mesh per frame, plus interactive HTML playback |
| GPU memory | Under 15 GB (fits a Colab GPU) |
| Quality vs. SAM-3D | Within ±10% on our target metrics |
| Evaluation | CLIP-based shape-consistency and semantic-similarity metrics |

## How it works

```
 video ──► frames ──► YOLO segmentation ──► person cutouts ──► ECON ──► per-frame 3D meshes
                       + tracking                                              │
                                                                               ▼
       interactive HTML ◄── decimate + animate (Plotly) ◄── vertex coloring from pixels
```

| Step | What it does | Key details |
| --- | --- | --- |
| **1. Frame extraction** | Splits the video into numbered PNG frames. | Optional `every=N` to keep every Nth frame. |
| **2. Main-person segmentation** | Detects people with `yolo26x-seg` and tracks them across frames (`model.track`, `persist=True`). | Picks the main person by **mask area × closeness to the image center**, then keeps that track ID. Masks are cleaned with morphological closing and connected-component filtering (drops blobs under 2% of the mask or outside the person's box). Optional exponential temporal smoothing. Writes `masks/`, `cutouts/` and green `overlay/` previews. |
| **3. 3D reconstruction** | Runs [ECON](https://github.com/YuliangXiu/ECON) on each cutout to get a clothed full-body mesh. | ECON is run in its own conda env (PyTorch 1.13 + CUDA 11.6, PyTorch3D, PyTorch Lightning 1.9.5). MediaPipe is stubbed out so ECON runs without it. |
| **4. Vertex coloring** | Projects every mesh vertex onto the matching cutout and samples its color. | Aligns the mesh to the person's silhouette by scaling its height to the mask's bounding box. Vertices that land outside the person snap to the nearest valid pixel (distance transform on an eroded mask). **Unseen back surfaces** are filled from the front, band by band: the top 22% of the body uses the darkest 5% of front colors (hair), and the next band uses the middle 50% by brightness (torso). Saves OBJ files with per-vertex RGB. |
| **5. 4D playback** | Animates all frames as one 3D sequence. | Meshes are simplified to 100k faces with `fast-simplification`, and colors are carried over by nearest-vertex lookup (KD-tree). Exported as a Plotly animation with play/pause and a frame slider. |

## Getting started

The pipeline lives in one notebook, [`Untitled4.ipynb`](Untitled4.ipynb), designed for **Google Colab with a GPU runtime**.

### Prerequisites

1. A Google account with Google Drive mounted in Colab.
2. [ECON](https://github.com/YuliangXiu/ECON) cloned to `/content/drive/MyDrive/ECON`.
3. ECON's model weights and body models (SMPL-X etc.). These need free registration; follow ECON's [installation guide](https://github.com/YuliangXiu/ECON/blob/master/docs/installation.md).

### Run the notebook

Run the cells in order. Run the segmentation from inside `/content/drive/MyDrive/ECON`, so that ECON finds the cutouts in `./seg/cutouts`.

1. **Segment the person** (cell 2):
   ```python
   video_to_frames("my_video.mp4", out_dir="frames", every=1)
   segment_main_human(frames_dir="frames", out_dir="seg")
   ```
   Check `seg/overlay/` to make sure the right person was tracked.
2. **Set up ECON** (cells 3–5): installs Mambaforge/condacolab and creates the `econ` environment. This takes several minutes, and Colab restarts the runtime once during `condacolab.install()`.
3. **Reconstruct** (cell 6): call `v()` to patch ECON and run inference on all cutouts. Meshes are saved to `ECON/results/econ/obj/`.
4. **Color and animate** (cells 7–9): colors the meshes, builds the animation and saves it as `ECON/results/colored/m.html`. Open it in any browser.

### Outputs

```
ECON/
├── seg/
│   ├── masks/      # binary person masks
│   ├── cutouts/    # frames with the background removed (ECON input)
│   └── overlay/    # mask previews for checking tracking
└── results/
    ├── econ/obj/   # per-frame ECON meshes
    ├── colored2/   # per-frame meshes with vertex colors (*_color.obj)
    └── colored/m.html  # interactive 4D playback
```

## Tips

- **Speed:** use `every=2` or higher in `video_to_frames` for long clips; ECON is the slowest step.
- **Flickering masks:** try `segment_main_human(..., smooth=0.5)` to blend masks over time.
- **Wrong back colors:** if the person faces away from the camera, set `FRONT_SIGN = -1` in the coloring cell.
- **Large HTML files:** lower `faces` in `play_3d(files, faces=...)` to shrink the exported animation.

## Limitations

- **One person at a time.** The tracker deliberately follows a single main subject.
- **Frames are reconstructed independently.** There is no temporal smoothing between meshes yet, so fast motion or occlusions can cause flicker.
- **Back-of-body colors are estimated.** The camera only sees one side of the person. The hidden side is filled from front colors with simple height bands (hair and torso), which works best when the person mostly faces the camera.
- **Silhouette-based alignment.** Mesh-to-image alignment scales the mesh to the mask's bounding box, so loose clothing or partial crops can shift colors.

## Acknowledgements

Built on [ECON](https://github.com/YuliangXiu/ECON) (Xiu et al., CVPR 2023) for clothed human reconstruction,
[Ultralytics YOLO](https://github.com/ultralytics/ultralytics) for segmentation and tracking,
[fast-simplification](https://github.com/pyvista/fast-simplification) for mesh decimation, and [Plotly](https://plotly.com/python/) for visualization.
ECON and the SMPL-X body model have their own licenses, which restrict use to non-commercial purposes; please review them before use.

## Citation

If you use Sp-Lite in your work, please cite this repository:

```bibtex
@misc{dalal2026splite,
  author       = {Aditya Dalal},
  title        = {Sp-Lite: Lightweight 4D Human Reconstruction from 2D Video},
  year         = {2026},
  howpublished = {\url{https://github.com/adityadalal4/Sp-Lite---Lightweight-4D-Splatting}}
}
```

## Author

**Aditya Dalal**, MSE Robotics, University of Pennsylvania · [Portfolio](https://adityadalal4.github.io)
