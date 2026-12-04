"""Evaluation stage for poses: marker reprojection and revisit misregistration (ground truth only)."""

import json

import numpy as np

from .. import facets as facet_model
from . import markers, revisit


def run(ctx) -> dict:
    out = ctx.dir("eval")
    images = ctx.out / "keyframes" / "images"
    result = markers.run(ctx.package, images, ctx.out / "poses.json", ctx.gt_model(), out)
    c2w, K = markers.load_pose_set(ctx.out / "poses.json")
    with open(ctx.out / "keyframes" / "keyframes.json", encoding="utf-8") as handle:
        frames = [r["frame"] for r in json.load(handle)["keyframes"]]
    with open(ctx.out / "poses.json", encoding="utf-8") as handle:
        dist = json.load(handle).get("distortion", {})
    k1, k2 = dist.get("k1", 0.0), dist.get("k2", 0.0)
    all_facets = facet_model.load_facets(ctx.gt_model())
    main = all_facets[0]
    rev = {}
    for name, poses, Ks, key in (("pipeline", c2w, K, "pipeline_rigid"),
                                 ("arkit", ctx.package.c2w, ctx.package.K, "arkit_similarity")):
        if "model_to_world" not in result[key]:
            rev[name] = {"pairs": 0, "note": "no marker placement"}
            continue
        M = np.array(result[key]["model_to_world"])
        facet = facet_model.transform([main], M)[0]
        rev[name] = revisit.run(facet, images, frames, ctx.package.t, Ks, poses, out / f"revisit-{name}.json",
                                k1=k1, k2=k2)
    summary = {k: {kk: v.get(kk) for kk in ("frame_median_px_p50_p90", "corner_px_p50_p90",
                                         "triangulated_corner_mm_p50_p90", "model_scale")}
               for k, v in result.items()}
    return {"markers": summary, "revisit": rev}
