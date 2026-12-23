# scan-pipeline

Offline processing of a BlocwerkCompanion capture package (`blocwerk-scan/1`: 4K HEVC video,
per-frame ARKit pose and intrinsics, LiDAR depth, IMU) into:

- marker-free camera poses for every frame (`poses.json`),
- a dense wall surface with hold relief (`surface/mesh.ply`, `surface/mesh.glb`),
- a height-aware orthophoto per wall facet plus an unrolled overview and per-facet height maps (`ortho/`),
- three perspective wall views as a phone would take them, with their camera poses (`panels/`),
- `stats.json` with every number and the runtime per stage, and small review renders (`renders/`).

Scan data, wall models and every image of the wall are private and never go into this repository.

## Run

```sh
uv venv --python 3.12 venv
VIRTUAL_ENV=venv uv pip install -e .
venv/bin/scan-process <package-dir> --out <dir> [--gpu-host] [--wall-model model.json] [--ground-truth <wall-model-dir>] [--photos <file or folder> ...]
```

| Option | Meaning |
|---|---|
| `--gpu-host` | Run COLMAP (SfM and patch-match MVS) on the GPU host over `ssh gpu-host`. Without it SfM runs on the local CPU (slow: about 3 s per keyframe for features) and the dense stage is skipped (patch match needs CUDA); the surface is then LiDAR only. |
| `--colmap-image` | Run COLMAP (SfM, patch-match MVS and the `surface` stage's Poisson mesher) in this CUDA Docker image on this machine, for Linux or a Linux distro on Windows (`docker.exe` of Docker Desktop is used when the distro has no `docker`; `SCAN_DOCKER` names another client). Needs the NVIDIA runtime. The image is not pulled: `docker pull colmap/colmap:<tag>` first (checked: the options used exist in `20261109.9263`, COLMAP 4.3.0.dev0). Each job's files go into its own volume. |
| `--wall-model` | The wall's geometry model (`model.json` from the web app). Its facets define the orthophotos. Without it the `facets` stage finds the wall's surfaces in the scan. |
| `--place-by-markers` | With `--wall-model`: the `place` stage places that model in this scan by its marker sheets (size adjusted). The angles then come from the phone's up. A doubtful fit stops the run. |
| `--place-by-holds` | With `--wall-model`, instead of `--place-by-markers`: the `place` stage places that model by the wall's known holds (`blocwerk-known-holds/1`: `{"generation", "items": [{"id", "facet", "aMm", "bMm", "widthMm", "heightMm"}]}`, the centre in facet millimetres). It starts from the facets' ICP placement (refused when the ICP finds too little, or its size is over 1 % off the model's: the server's cameras do not yet allow a placement with a size, and the reason names the measured size; `start.REFUSE_SIZE_OFF_MODEL = False` turns this into a report, `size_off_model`, and without an opposing pair also `size_unconfirmed`, while a size that collapsed or blew up, beyond 50 % off, stays refused; when no two facets that face each other were both found, the size is taken only from a fit with fitness at least 0.50 and inlier RMSE at most 1.5 cm, and `place/placement.json` says `numbers.size_unpinned: true`; a model made from a scan, `world.scaleSource: lidar`, keeps its size 1.0 by a rigid ICP, refused when that ICP finds too little; the size-free ICP is then only a check, and one that stops early or collapses adds the warning `size-check-failed` and leaves the size report out), finds the holds in the surface's relief per facet (1 cm grid of the mean height over the facet plane, minus a 9 cm grey opening; one peak per hold, touching holds split by nearest peak), takes the slide along the main wall most holds agree on, pairs holds, and refits rotation and shift on holds (along their facet) and planes (point to plane) together; the size stays the ICP's (`hold_fit.fit(scale=True)` frees it: on scan 3 that pulled the size 0.2 % off and doubled the error). Optional `offsetsMm` (`{facet: [a, b]}`) is the wall's calibration, learnt once from a scan placed by markers (`placing/hold_calibration.py`) and added to the stored positions. Refused with fewer than 12 holds known or found again (8 on the main wall) or an unclear slide: nothing to place by. The quality limits are warnings in the placement's `report` (`placing/accuracy.py`): under 10 % of the main wall's holds found again (`few-holds-found`; a reset wall matches about 2 % by chance), matched holds in one line (`holds-in-one-line`), left-out holds on the main wall over 8 mm (median) / 15 mm (90 %) in plane (`left-out-high`), the main wall over 1° / 20 mm off the scanned surface (`main-plane-off`), and the size warnings above. The report's accuracy A is the root-sum-square of the left-out 90 % mark and the size term (the holds' own size against the kept one, when unpinned at least the ICP's size against the model's and at least 0.25 %, over half the main wall's width), rounded to 0.5 mm; grade good up to 15 mm, fair up to 20 mm, poor above or with any warning but `left-out-high` and `size-unpinned` (limits: `BLOCWERK_GRADE_GOOD_MM`, `BLOCWERK_GRADE_FAIR_MM`); tips for a poor grade; and the size the placement fitted against the stored main wall. |
| `--reference` | The `facets/` folder of this wall's first scan. The `place` stage places this scan on it by its surface (size adjusted), so hold positions of both scans share one frame. A doubtful match stops the run. Not with `--wall-model`. |
| `--ground-truth` | Evaluation only: a marker-solved wall model directory (`model.json` with markers, `splat.json`, `files/*.spz`). Adds marker reprojection, revisit misregistration and surface/hold metrics to `stats.json`. Never used to compute poses, surface or orthophotos. |
| `--photos` | Optional still photos of the wall (HEIC, JPEG, PNG; files or folders), e.g. wide-angle shots from where people stand. Registered into the scan, used as the colour and exposure reference of the panels, and each adds a level "photo view" panel. HEIC needs `pillow-heif` or macOS `sips`. |
| `--from <stage>` / `--only <stage>` | Rerun from a stage / just one stage. Every finished stage leaves `<out>/.done/<stage>.json`; a plain rerun skips those. |
| `--keep-remote` | Keep the job's files on the GPU host or in its Docker volume. |

On Linux, Open3D needs the system libraries `libgl1`, `libegl1` and `libgomp1` (their Debian and Ubuntu names):
`sudo apt-get install ffmpeg libgl1 libegl1 libgomp1`. Without them the import of Open3D fails.

`ffmpeg` must be on PATH. Locally COLMAP 4.2 must be on PATH (`brew install colmap`). On the GPU host the
official portable COLMAP 4.2.1 CUDA build is expected in `C:\scan-work\tools\colmap` (`SCAN_GPU_ROOT` names another root; nothing
is installed); jobs live in `C:\scan-work\<scan>-<stage>` and are removed after the stage.
All ssh/scp calls share one ControlMaster connection (`~/.ssh/scanpipe-%C`); set
`SCAN_GPU_IDENTITY_AGENT` to the SSH agent socket when the key lives in an agent, and `SCAN_GPU_HOST`
when the host alias is not `gpu-host`.

## Tests

```sh
VIRTUAL_ENV=venv uv pip install -e ".[test]"
venv/bin/python -m pytest
```

The tests need no GPU, COLMAP, Docker or scan data (the video test is skipped without `ffmpeg`).
CI runs them on every pull request and on pushes to `experiments` and `main`
(`.github/workflows/scan-pipeline-tests.yml`).

## Stages

| Stage | Where | What |
|---|---|---|
| `keyframes` | local | Scores every frame: gyro and pose-track motion blur in px (per-frame exposure), and a sharpness ratio (Laplacian energy at 960 px over 480 px). Keeps the best frame per 0.25 s under 4 px blur, then drops frames until the camera moved 4 cm or turned 3 degrees. Extracts them as full-resolution JPEGs. |
| `sfm` | GPU host or local | COLMAP SIFT, pairs chosen from the ARKit poses (look-at points within 0.9 m and view directions within 55 degrees, plus sequential neighbours; ARKit drift is far below that radius, so loop closures across passes are found), matching with guided verification, global mapper. One shared `RADIAL` camera with focal and k1/k2 refined. |
| `poses` | local | Robust similarity of the SfM camera centres onto ARKit's (gravity and origin); scale from LiDAR depth against the SfM depth of triangulated points; outlier keyframes dropped; every other frame from ARKit's relative motion to its neighbouring keyframes, blended by time. |
| `eval-poses` | local | `--ground-truth` only: ArUco detection in the keyframes, the model placed by one rigid (and one similarity) fit minimising corner reprojection, per-frame reprojection error; revisit misregistration on the main facet. |
| `dense` | GPU host | Up to 700 sharp, spread-out keyframes; COLMAP undistortion at 2400 px, patch match with geometric consistency, fusion. |
| `surface` | local | LiDAR TSDF (1 cm) with the refined poses; MVS points (2.5 mm grid, outliers removed) plus LiDAR samples where MVS has nothing within 2 cm; screened Poisson; trimmed where it leaves the data. |
| `eval-surface` | local | `--ground-truth` only: per facet completeness, median/p90 distance, hold cells reproduced against the splat; LiDAR-only vs combined. |
| `facets` | local | Only without `--wall-model`. Finds the flat surfaces in the surface mesh (RANSAC planes, hold layers joined to the plane behind them), leaves out floor, mats, volumes, room and what hardly any keyframe looks at or has no relief, keeps what joins the biggest surface along an edge, and cuts each outline at the folds with its neighbours. A surface without hold relief of its own that joins the wall (a room wall or the ceiling beside it, or a part of the main plane beyond its holds) is where the wall ends: left out, and an outline that folds into it by 15° or more is cut there. A kickboard (nearly vertical, over 1 m wide, at most 60 cm high and not higher above the floor, its top at the bottom of a kept surface it joins) is named "Kickboard", and its plane is fitted without its lowest 5 cm, where a mat leaning on it reads too far forward. Each outline edge says what ends it (`quality.scan.edges`): a fold into another wall surface, a plain surface (room wall, ceiling, floor), a depth jump (filmed past the edge, and the surface is not there), or the end of the scan (no keyframe looked past it: `sure: false`, and a warning says the wall may go on there). "Up" is ARKit's; x runs along the main surface, the origin is its bottom-left corner, millimetres are LiDAR's. |
| `place` | local | Only with `--reference`, `--place-by-markers` or `--place-by-holds`. Places the first scan's surfaces, or the marker model, in this scan, with its size. It refuses when there is nothing sound to place by: a failed or degenerate ICP, a size over 1 % off the model's (by holds), too few holds found again, sheets missing or disagreeing (by markers, also a size off by more than 2 %), the wall upside down or facing away from the cameras. By holds, quality limits are warnings and lower the grade instead (see `--place-by-holds`). A refusal writes `place/refused.json` and stops the run. The later stages then use the placed model (by markers: `place/model.json` with the phone's angles; by reference: the first scan's model) where `place` put it, with its size; a new placement reruns them. |
| `ortho` | local | Facets from `place` or the `facets` stage, whose placements are exact (size included), or from `--wall-model`, placed by ICP on the surface (no markers). With a size change, orthophotos and heights are in scan millimetres over the facet's full extent; panel poses, viewer cameras and the web mesh are given in wall-model units. Per facet at 0.5 mm/px: surface height per output pixel by ray casting, occlusion against each view's depth render, effective resolution per view (distance, incidence, motion blur, defocus), cell labels with smoothing, exposure gains, multi-band blending. Before texturing, mesh parts that the LiDAR frames look straight through are removed (`lidar_check`). A ray that first meets a sheet standing free in front of the wall (a mat edge, a rope) or the back of one shows the wall behind it; gaps in the mesh are bridged from their rim (`surface_layers`; these pixels stay 0 in the height map). LiDAR depth overrules the mesh's occlusion where the two differ by more than 15 cm. The main facet is also rendered on the flat plane to measure seams before/after. |
| `cloud` | local | Only with a dense cloud (`dense/fused.ply`) and a placement (`ortho/facets-world.json`); a placement that mirrors, shears or stretches the model unevenly is refused before the cloud is read. The cloud cleaned as for `surface` (2.5 mm grid, statistical outliers removed, normals facing the cameras), moved into the wall model's frame with the inverse of `ortho/facets-world.json`, written as `cloud/point-cloud.ply` for the server to keep with the scan; rewritten when the dense cloud, the placement or the poses change. |
| `panels` | local | Three virtual phone photos of the textured surface (1x camera, 69 degree horizontal field of view, 4032x3024, no distortion, no roll, eye height 1.55 m): `panel-0-0` the whole wall from about 4.5 m, `panel--1-0` / `panel-1-0` the left and right ends from 3 m. Colours come from the keyframes, chosen and blended as for the orthophotos. Upright things narrower than 30 cm that stand free in front of the wall (a hanging rope) are looked past; horizontal or wider ones stay. After a `photos` stage the panels take colour from the photos (luma curve, colour gains, smooth exposure field; photo pixels where the keyframes are blown out or never saw the surface; `.keyframes.jpg` keeps the keyframe colours), and each photo adds a panel in the next column to the right (`panel-2-0`, `panel-3-0`, ...): a level camera at the photo's position and lens (`photoView: true` in `panels.json`). |
| `photos` | local | `--photos` only: per photo, SIFT retrieval against every n-th keyframe, matches to the best keyframes lifted to 3D on the mesh, PnP and a robust refinement of pose, focal length and k1/k2 (no markers). PnP is tried at the EXIF focal length and at 35 mm equivalents from 12 to 129 mm; the most inliers win (the EXIF one counts 10 % more; starts within 2 % or 3 inliers of the most, whichever is more, are a tie, which goes to the EXIF one, so a search start needs about 12 % more inliers than the EXIF one to win; else to the middle of the longest run of neighbouring tied starts), so a photo without EXIF (a re-encoded JPEG) or with the wrong one (a crop) still gets its lens: a wrong start moves the camera along its axis instead. `photos/<name>.jpg` keeps make, model, lens and exposure tags (orientation 1); a photo without a focal length tag is written as before. Photos are brought to the exposure of the one with most inliers (luma curve and colour gains). The surface is rendered from each photo's camera at its size and lens, raw and with photo colour, next to the photo. With `--ground-truth`, the photo's markers are checked against the scan's and the model's. |
| `photo-lens` | local | refits each photo's lens and pose against the textured mesh; kept only if, on matches the trial fit did not use, the median drops by 10 %, the 90th percentile grows 5 % at most and no wall face gets clearly worse, with enough matches spread over the frame and no correction at its bound; the stored camera is then fitted on all matches. `photos/photos.json` keeps the registered camera as `camera_registered` and lists faces still over 5 px. |
| `report` | local | `stats.json`, `renders/` (max 1600 px), and the web mesh of the wall (`web/`). |
| `viewer` | local | `--photos` and `--wall-model`: `viewer/` for the app: per photo (the first given is panel col 0) the camera in wall-model millimetres (`camera.faces`: every wall face the photo shows, with its outline in photo pixels and the median mesh-to-photo error from `photo-lens`, `null` if not measured or under 10 patches; faces that are over 5 px or `null` are listed however small) and 1x/2x/4x WebP tiles of the scan rendered from it, plus the web mesh cut into `.bwm` pieces; `viewer/viewer.json` is written last and in one step; a photo's tiles are reused only while photo, camera, scan and wall model are unchanged and all files are there. `photos/<name>.dist` holds the distance from the photo's camera to the scan's surface every 8 px (`viewer_distance`), with which the app finds the wall face a place in the photo is on. The stage's summary says per photo and wall face why parts have no tile (`coverage`: no keyframe, not sharper than the photo, differs from it, edges), and how much of the photo shows no face at all. The stage runs again after a failed run, a new web mesh, or when a listed file is gone or empty. |

## Cleaning hold detections with the 3D surface

`scan-holds <out dir> <model.json> <detections.json> --facet <id> --out <file> [--colour]` takes the app detector's boxes for
one facet and uses the height map to

- place each perspective-panel box where its viewing ray meets the surface (a flat projection shifts a raised hold
  differently in every panel, so its duplicates do not meet),
- drop boxes over missing or far-off surface and boxes on flat wood (markers, knots, bolt holes),
- turn a lone screw on an otherwise undetected hold into that hold, and drop screws inside a detected hold,
- merge one hold's boxes across panels, and
- give every remaining hold an outline in facet millimetres.

`detections.json` is a list of `{"id", "a", "b", "half", "conf", "panel", "x", "y"}` (mm on the facet plane; `x`, `y` the
box centre in the panel image, 0..1, and `panel` a name from `panels.json` for perspective panels). The output is
`{"version": 1, "facet", "holds": [{"id", "a", "b", "half", "conf", "panel", "grown", "outlineMm"}]}`.

`--min-views N` keeps a hold only when N different images show it (`panel` names the image). It replaces the merge.
Give each image its own panel name, for example the wall image at two sizes plus the perspective panels. Off by default.

`--min-support S` is the finer version: it adds up each group's best confidence per image and keeps the hold when the
sum reaches S (two sure images, or three unsure ones). `--weight NAME=FACTOR` counts one image more or less, for example
a vote taken from many video frames. Use one of `--min-views` and `--min-support`.

`--image-outlines FILE` takes outlines traced in the image, `{id: {"outlineMm": [[a, b], ...], "sure": true}}`, and fuses
them with the 3D shape: the image outline is kept within 16 mm of the 3D shape and off its neighbours, and smoothed.
With `"sure": false` (the tracer only guessed) the 3D shape is used. Where nothing can be fused (outline elsewhere, on
a neighbour, or no 3D shape) the hold keeps its 3D outline; one without takes the image outline only when sure and on
the hold. Ids are compared as text, repeated ids are refused, and the counts are printed. Off by default. On two scans of one wall this was
about as accurate as the image outline alone, not better.

`--patches FILE --scan-id ID` also writes a compact 3D patch per hold (a 2.5 mm height grid inside its outline plus
20 mm, and a summary: protrusion, volume, size, mean normal, slopes, data coverage).

## Job mode (`scan-job`)

The pipeline as one scan job of the Blocwerk server (the server's side: blocwerk `docs/scan-processing.md`).

```sh
scan-job run   --bundle <job bundle dir> --scan <scan dir> --work <job dir> --colmap-image colmap/colmap:20261109.9263
scan-job adopt --bundle <job bundle dir> --work <job dir> --from <earlier out dir> --stages keyframes sfm poses dense surface [--trust]
scan-job pack  --bundle <job bundle dir> --work <job dir>
```

- `--bundle`: the unpacked job bundle, `job.json` (`blocwerk-scan-job/1`: ids, the model's id and SHA-256, the photos
  with their panels, `options.placement` and the wall's `holds`) and the wall's `model.json`. `options.placement` is
  `markers`, `holds` or `auto` (markers when `options.wallMarkers` is true and the model has sheets, else holds); a
  job.json without it keeps `placeByMarkers` (true: markers). `holds` is `{"generation", "items", "offsetsMm"}` as for
  `--place-by-holds`; the run writes it to `<work>/known-holds.json`, and placing by holds without any is refused. `--scan`: the scan's files as uploaded
  (`manifest.json` and what it names, the photos included). `--work`: the job's own folder, kept between tries.
- A create job (`"mode": "create"`; without `mode` a job is an update) is the scan of a wall that has no model yet:
  its `job.json` has no `model` and no `holds` (either one refuses the job), and its bundle no `model.json`. It runs
  `facets` as well: the surfaces found in the scan become the wall's model, and `place` takes them as they are
  (`place/model.json` is `facets/model.json`, `place/placement.json` has method `scan` and the found placement).
  Its `result.json` names that model by its SHA-256 only (`model: {"sha256"}`: it has no id yet) and adds
  `placement: {"method": "scan", "grade": "reference"}`.
- The run checks first that the model's hash, the scan id and the photos are the job's, and before the first COLMAP
  stage that runs, that Docker answers and the image is there. It runs every stage except `eval-*`, `facets` and `panels`, with `--wall-model` and the job's
  photos; the viewer puts each photo on the panel the job gives it.
- A stopped job goes on at its first unfinished stage. COLMAP's Docker volumes are kept until the job succeeds, and
  `dense` redoes only missing or broken depth maps (unless `sfm` ran again in this try). An image COLMAP finds no source images
  for has no maps and does not stop the fusion; more than 2 % of such images do.
- `<work>/status.json` says what the run does: `running` with `stage`, `index`, `count`; then `succeeded` (with the
  zip's file count and size) or `failed` with `reason` and `retryable`, and the stages taken from an earlier run
  (`adopted`). Not retryable: a refused placement, an `sfm` or `poses` failure that is not a broken tool or machine (too
  few camera positions), a create job's `facets` failure (no wall, or two, in the scan), a manifest, model or scan that is not the job's, an output not placed on the job's model or
  over the server's limits. Retryable: everything else, a missing Docker engine or image (the runner's to fix) and a
  stop by SIGTERM included.
- `<work>/result.zip`: `result.json` (`blocwerk-scan-result/1`: ids, model, `pipelineVersion`, every file with its
  size and SHA-256, and for an update placed by holds or markers `placement`: method, `accuracyMm`, grade, warnings,
  tips and `sizeVsModel`) first, then `poses.json`, `ortho/facet-*.jpg` and `facets-world.json`, `photos/photos.json` and
  `<name>.jpg` and `<name>.dist` per job photo, `place/model.json` and `placement.json`, `web/`, `viewer.json` and the files it names,
  and `cloud/point-cloud.ply`. What goes in is listed in one place, `scanpipe/job/format.py`. The zip is refused when
  the output was not placed on the job's model or exceeds the server's limits (2 GiB, 6 GiB unpacked, 20 000 entries).
- `adopt` copies the stages up to `surface` of an earlier run of the same scan (its `poses.json` must name the job's
  scan) with done markers, so the job starts at `place`. A stage counts only when the earlier run marked it finished;
  `--trust` takes unmarked ones (a run made by hand, checked) when their files are there and not empty.
  `<out>/adopted.json` lists what was taken. `pack` builds the zip from the output as it is (for a result uploaded by
  hand). `--placed-with <file>` names the model file `place` used when it was not the bundle's, for example an exported
  model row (`Id`, `WallId`, `Json`, ...): accepted when it is the file `place` used and its document (the `Json`
  field) equals the bundle's model byte for byte.

## Runner (`scan-runner`)

Takes `process-scan` jobs from one or more Blocwerk instances and runs them on this machine with `scan-job`, one at a
time across all of them. It runs on Linux, stdlib only.

```sh
scan-runner --instance https://blocwerk.example=~/.config/scan-runner/prod.key \
            --instance https://staging.blocwerk.example=~/.config/scan-runner/exp.key \
            --work-root ~/scan-jobs --colmap-image colmap/colmap:20261109.9263 \
            [--busy-lock <file>] [--min-free-gb 60] [--keep-days 3] [--once]
```

- Each `--instance URL=KEYFILE` is an instance and the file with this runner's `bwr_` key there. Keys are read from
  their files and sent only in the Authorization header, never printed; a redirect is not followed (it would carry the
  key elsewhere).
- The instances are asked for a job in turn (round robin: after a job from one, the next one is asked first). One
  that is down waits on its own back-off (up to 5 min) without holding up the others; one that refuses its key is no
  longer asked, and when all have, the runner ends with exit code 3.
- Before each claim: at least `--min-free-gb` free under the work root, Docker answers, the image is there, and no other
  live process holds the busy lock. Hello names the capabilities `process-scan` and `process-scan-create` (the second says the runner also takes create-mode jobs, which the server offers only to runners that name both); a claim of another kind, or one that
  meets a lock taken in the meantime, is handed back at once (as a shutdown: no attempt used).
- One busy lock for all instances: held while any job runs, so the machine runs one scan at a time and its idle
  power-off waits. It names host, boot, pid and the process's start time; a lock from another boot, of a dead process,
  or whose pid now belongs to a process started at another time (a pid reused after a reboot, the runner's own
  included) is taken over. The lock appears whole in one step, and of two runners taking over a stale lock one wins.
- Per instance and scan a work folder `<work-root>/<instance>/scan-<scan id>`: the bundle (`job.json`, `model.json`
  only) and every scan file are downloaded into it, each resumed with `Range` after a cut and kept only when size and
  SHA-256 match; files there already are not fetched again.
- `scan-job run` as a child process; the heartbeat (every 30 s, at most a third of the lease) reports the transfer, then
  the pipeline's stage from `status.json` ("ortho", stage 7 of 12).
- The result zip goes up with `PUT .../result`; busy servers are retried with back-off, a refused zip (413, 415, 422)
  fails the job without retry. A transfer that gives up after its tries fails the job as `unreachable`.
- An answer that is not the server's own JSON, for example a proxy's maintenance page with status 200, counts as a lost
  network: it is tried again, and the result is delivered only once the server itself says so.
- A failed pipeline fails the job with the reason and `retryable` from `status.json`; anything else that breaks a job
  fails just that job (not retried when the server's data cannot be used) and the runner goes on. A job the server
  takes away (404, 410) stops the pipeline and reports nothing. SIGTERM or Ctrl-C stops the pipeline (and its COLMAP
  containers) and hands the job back (`shutdown`, the number of finished stages as the checkpoint), also when the
  pipeline got the same signal; the pipeline gets at most 45 s to stop, inside systemd's default `TimeoutStopSec` of 90 s. A GPU host switched
  off mid-run: the lease runs out, the runner claims the job again after the restart and `scan-job` goes on from its
  last finished stage.
- The work folder is removed once the result is delivered, when the job is over for good (410 "over") and when it
  failed in a way no other try would fix; a job back in the queue keeps it. The scan's Docker volumes go with the folder.
- What stays that way (another runner may finish the job) is removed once nothing in it changed for `--keep-days` (3)
  **and** its instance says that no job of the scan is waiting or running (`POST /api/runners/scans/waiting`): looked
  at at the start and then every hour, while this machine runs no job. An instance that cannot be asked (down, too
  old for the question, refuses the key, no longer given with `--instance`) means that nothing of it is removed. So
  before you take an instance away, look into `<work-root>/<instance>` yourself.
- A removal cut short, or one that Docker did not answer, goes on at the next look: the folder is then called
  `removing-scan-<scan id>`.

To keep it running, start it from a service manager, for example a systemd service with `Restart=on-failure`: the
runner itself never goes to the background and does not come back after a crash or a reboot. A server that is down or a
lost network does not end it. Exit code 0 means it was told to stop (or is done with `--once`), 3 that every instance refused its key, 2 that its
options or key files are wrong; a restart does not help with 2 and 3 (`RestartPreventExitStatus=2 3`).

## Output format (stable)

- `poses.json`: `{"schema": "blocwerk-poses/1", "scanId", "convention", "distortion": {"model": "radial", "k1", "k2"}, "stats", "frames": [{"frame", "t", "pose" (16, column-major camera-to-world, ARKit camera axes, ARKit world at LiDAR scale), "intrinsics": {"fx", "fy", "cx", "cy"}, "source": "sfm" | "interpolated"}]}`.
- `surface/mesh.ply`, `surface/mesh.glb`: the combined surface in the same world (metres, +y up); `surface/lidar.ply`: LiDAR-only TSDF.
- `facets/model.json`: the found surfaces as a wall model (the app's version 1 document in `Json`, no markers, `world.frameSource` "features", convex `outlineMm` per facet); `facets/placement.json`: model metres to scan world; `facets/cloud.npz` (the thinned wall that later scans are matched to) and `facets/surfaces.npz` (the kept surfaces, for `place`).
- `place/placement.json`: model metres to this scan's world (a similarity: size included), the method (`markers`, `holds` or `reference scan`), the numbers behind the decision and, by markers or holds, the `report` that `result.json` carries as `placement`; `place/refused.json` instead when refused. With markers or holds also `place/model.json`: the wall model with the phone's up and angles.
- `ortho/facet-<id>.jpg`: facet orthophoto; pixel (x, y) is facet coordinate a = a0 + (x + 0.5) g, b = b1 - (y + 0.5) g; `ortho/facets-world.json`: the model-to-world transform used.
- `ortho/height-<id>.png` + `ortho/height.json`: surface height over the facet plane per orthophoto pixel (16-bit, `(h_mm + 50) * 10`, 0 = no data; positive is out of the wall).
- `cloud/point-cloud.ply`: the scan's cleaned dense cloud in the wall model's frame (model metres; a placement's size is undone), binary little-endian PLY with `x y z nx ny nz red green blue`, unit normals facing the room. Kept by the server with the scan for good.
- `panels/panel-<col>-<row>.jpg` + `.facet.png` (model facet index per pixel, 255 = none) and `panels/panels.json`: `{"version": 1, "frame", "panels": {"panel-<col>-<row>": {"col", "row", "width", "height", "params": [f, cx, cy, 0, 0], "R" (9, row-major), "t" (3)}}}` with `x_cam = R X + t`, X in wall-model millimetres, OpenCV camera axes.
- `photos/photos.json`: per photo the camera in the scan world (`R`, `t` with `x_cam = R X + t` in metres, OpenCV axes; `f`, `cx`, `cy`, `k1`, `k2`, size), registration and marker stats (`f_start`: `exif` or `search`; `f_start_tied_f35`: every 35 mm start that tied with the most inliers, only the chosen one when it led clearly; `f_exif_px`: `null` when the photo has no EXIF focal length), and the exposure harmonisation; `photos/<name>-compare*.jpg`: photo next to the render from its camera.
- `web/mesh.gltf.json` + `web/mesh-texture.jpg`: the wall's facets as one web mesh (about 780k triangles, buffer embedded as base64, one texture atlas of the facets' height-aware orthophotos; under 25 MB; loads with three.js r128 GLTFLoader); main facet's frame (metres, x along, y up the facet, z out). Facets without an orthophoto are left out. Floor and mats stay unless `--remove-floor` is given: it removes large level surface in front of a low kickboard that reaches over 45 cm from every wall surface; it can also take a volume level with the mat or sloping into it, and level ledges over 45 cm deep.
- `--patches`: `{"schema": "blocwerk-hold-patch/1", "scanId", "frame": {"facet", "originMm", "u", "v", "out", "up"}, "marginMm", "holds": [...]}`. `u`, `v`, `out` are the facet's axes in wall-model axes; `up` is the direction against gravity as (a, b, out), or null when unknown. Per hold (null where nothing was seen): `id`, `outlineMm`, `coverage` (share of the outline with data), `sizeMm` (long and short side), `axisDeg` (long side against a), `areaCm2`, `protrusionMm` (98th percentile over the surface around it) and `volumeCm3` (seen part only), `baseMm` (that surface over the facet plane), `meanNormal` (a, b, out), `slopes` (share of the seen grid cells by steepness class `steepDeg` and by the facet direction they face, sector k at k x 45 degrees from +a towards +b; `flat` is the rest), and `grid`: cell (row, col) is facet a = a0 + col x stepMm, b = b1 - row x stepMm; heights are mm over the facet plane, in `unitMm`, `noData` where nothing was seen; encoded row by row as int16 little endian differences to the value before (mod 2^16), zlib, base64. Seen from the front only: no undercuts.
- `stats.json`: `{"scanId", "stages": {<stage>: {"seconds", "host", "stats"}}, "runtime_s", "hosts"}`.
