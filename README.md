# blocwerk-3d-generation

The 3D scan pipeline and scan runner for [Blocwerk](https://github.com/zannagh/blocwerk), the climbing wall app.

It turns a capture package recorded by the Blocwerk companion app (4K video, per-frame ARKit poses, LiDAR depth, IMU)
into camera poses, a dense wall surface with hold relief, orthophotos and perspective views of each wall facet, and it
places a wall model in a scan.

- `scan-pipeline/` holds the Python package (`scanpipe`), its tests and its own [README](scan-pipeline/README.md) with
  the install steps, every stage and every option.
- `scan-runner` (part of that package) polls one or more Blocwerk instances for scan jobs, runs `scan-job` for each and
  uploads the result. Capabilities and the job protocol are described in the pipeline README under *Runner*.

Scan data, wall models and photos of walls are private and never belong in this repository.

## Tests

```sh
cd scan-pipeline
uv venv --python 3.12 venv
VIRTUAL_ENV=venv uv pip install -e ".[test]"
venv/bin/python -m pytest -q
```

The tests need no GPU, COLMAP, Docker or scan data. The video test needs `ffmpeg`. On Linux, Open3D needs a few system
libraries, on Debian and Ubuntu: `sudo apt-get install ffmpeg libgl1 libegl1 libgomp1`.

## License

Licensed under the [GNU AGPL v3](LICENSE), like the Blocwerk server and the companion app.
