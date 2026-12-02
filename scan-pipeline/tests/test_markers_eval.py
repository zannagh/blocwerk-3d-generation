"""Marker evaluation stays on the wall when one marker id is seen in two places."""

import numpy as np

from scanpipe.evaluation.markers import evaluate, projection


def quad(cx, cy, side=0.1):
    h = side / 2
    return np.array([[cx - h, cy + h, 0], [cx + h, cy + h, 0], [cx + h, cy - h, 0], [cx - h, cy - h, 0]])


def test_duplicate_id_is_left_out():
    markers = {i: quad(0.6 * (i % 4), 0.6 * (i // 4)) for i in range(8)}
    twin = quad(0.6 * 3 + 1.0, 0.6 + 0.8)  # a second physical marker carrying id 3
    K = np.array([[1000.0, 0, 960], [0, 1000.0, 540], [0, 0, 1]])
    frames, Ks, poses, dets = [], [], [], {}
    for f, (x, y) in enumerate([(x, y) for x in np.linspace(0, 2.4, 6) for y in np.linspace(0, 1.2, 4)]):
        c2w = np.eye(4)
        c2w[:3, 3] = [x, y, 2.0]  # ARKit camera looking along -z at the wall plane z = 0
        P = projection(K, c2w)
        ids, quads = [], []
        for i, corners in markers.items():
            if i == 3 and f % 2:
                corners = twin
            uv = (P @ np.c_[corners, np.ones(4)].T).T
            uv = uv[:, :2] / uv[:, 2:]
            if ((uv > 0) & (uv < [1920, 1080])).all():
                ids.append(i)
                quads.append(uv)
        frames.append(f)
        Ks.append(K)
        poses.append(c2w)
        dets[f] = (ids, quads)
    result = evaluate(dets, markers, frames, np.array(Ks), np.array(poses), similarity=False)
    assert result["conflicting_markers"] == [3]
    assert result["frame_median_px_p50_p90"][1] < 0.5
    assert result["triangulated_corner_mm_p50_p90"][1] < 1.0
