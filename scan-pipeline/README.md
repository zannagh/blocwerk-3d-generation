# scan-pipeline

Offline processing of a BlocwerkCompanion capture package (`blocwerk-scan/1`: 4K HEVC video,
per-frame ARKit pose and intrinsics, LiDAR depth, IMU) into:

- marker-free camera poses for every frame (`poses.json`),
- (next change) a dense wall surface with hold relief and a height-aware orthophoto per wall facet,
- per-stage stats and benchmarks (`.done/<stage>.json`, `runlog.jsonl`).

Scan data, wall models and every image of the wall are private and never go into this repository.

## Run

```sh
uv venv --python 3.12 venv
VIRTUAL_ENV=venv uv pip install -e .
venv/bin/scan-process <package-dir> --out <dir> [--gpu-pc] [--wall-model model.json] [--ground-truth <attic-model-dir>]
```

| Option | Meaning |
|---|---|
| `--gpu-pc` | Run COLMAP (SfM and patch-match MVS) on the GPU PC over `ssh pc`. Without it SfM runs on the local CPU (slow: about 8 s per keyframe for features and 0.2 s per pair for matching, measured on an M4) and the dense stage is skipped (patch match needs CUDA); the surface is then LiDAR only. |
| `--wall-model` | The wall's geometry model (`model.json` from the web app). Its facets define the orthophotos. Without it there are no orthophotos. |
| `--ground-truth` | Evaluation only: a marker-solved wall model directory (`model.json` with markers, `splat.json`, `files/*.spz`). Adds marker reprojection, revisit misregistration and surface/hold metrics to `stats.json`. Never used to compute poses, surface or orthophotos. |
| `--from <stage>` / `--only <stage>` | Rerun from a stage / just one stage. Every finished stage leaves `<out>/.done/<stage>.json`; a plain rerun skips those. |
| `--keep-remote` | Keep the job's files on the PC. |

`ffmpeg` must be on PATH. Locally COLMAP 4.2 must be on PATH (`brew install colmap`). On the PC the
official portable COLMAP 4.2.1 CUDA build is expected in `C:\BlocwerkScans\tools\colmap` (nothing
is installed); jobs live in `C:\BlocwerkScans\<scan>-<stage>` and are removed after the stage.
All ssh/scp calls share one ControlMaster connection (`~/.ssh/scanpipe-%C`); set
`SCAN_PC_IDENTITY_AGENT` to the SSH agent socket when the key lives in an agent, and `SCAN_PC_HOST`
when the host alias is not `pc`.

## Stages

| Stage | Where | What |
|---|---|---|
| `keyframes` | local | Scores every frame: gyro and pose-track motion blur in px (per-frame exposure), and a sharpness ratio (Laplacian energy at 960 px over 480 px). Keeps the best frame per 0.25 s under 4 px blur, then drops frames until the camera moved 4 cm or turned 3 degrees. Extracts them as full-resolution JPEGs. |
| `sfm` | PC or local | COLMAP SIFT, pairs chosen from the ARKit poses (look-at points within 0.9 m and view directions within 55 degrees, plus sequential neighbours; ARKit drift is far below that radius, so loop closures across passes are found), matching with guided verification, global mapper. One shared `RADIAL` camera with focal and k1/k2 refined. |
| `poses` | local | Robust similarity of the SfM camera centres onto ARKit's (gravity and origin); scale from LiDAR depth against the SfM depth of triangulated points; outlier keyframes dropped; every other frame from ARKit's relative motion to its neighbouring keyframes, blended by time. |
| `eval-poses` | local | `--ground-truth` only: ArUco detection in the keyframes, the model placed by one rigid (and one similarity) fit minimising corner reprojection, per-frame reprojection error; revisit misregistration on the main facet. |

## Output format (stable)

- `poses.json`: `{"schema": "blocwerk-poses/1", "scanId", "convention", "distortion": {"model": "radial", "k1", "k2"}, "stats", "frames": [{"frame", "t", "pose" (16, column-major camera-to-world, ARKit camera axes, ARKit world at LiDAR scale), "intrinsics": {"fx", "fy", "cx", "cy"}, "source": "sfm" | "interpolated"}]}`.
- `runlog.jsonl`: one line per finished stage: iteration (date + git hash), stage, seconds, where it ran, inputs, peak memory.
