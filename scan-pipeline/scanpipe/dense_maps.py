"""The depth and normal maps patch match leaves in a job: which are missing, empty or cut off.

A fusion over maps that are not all there gives a thinner cloud without a word, so `dense` checks them first;
`--resume-dense` drops the empty and cut-off ones and lets patch match redo just those.
"""

import statistics

MAPS = ("depth_maps", "normal_maps")
SHORT = 0.5  # a map under this share of its kind's median size was cut off (all views have the same size)


def problems(runner, mvs: str, images: list[str]) -> dict[str, str]:
    """{map path in the job: "missing" | "empty" | "truncated"} for the geometric map of every image."""
    found = {}
    for kind in MAPS:
        sizes = runner.sizes(f"{mvs}/stereo/{kind}")
        typical = statistics.median([s for s in sizes.values() if s > 0] or [0])
        for image in images:
            name = f"{image}.geometric.bin"
            size = sizes.get(name)
            reason = "missing" if size is None else "empty" if size == 0 else \
                "truncated" if size < SHORT * typical else None
            if reason:
                found[f"{mvs}/stereo/{kind}/{name}"] = reason
    return found


def drop_broken(runner, mvs: str, images: list[str]) -> int:
    """Deletes the empty and truncated maps (patch match skips maps that exist); returns how many."""
    broken = [path for path, reason in problems(runner, mvs, images).items() if reason != "missing"]
    if broken:
        runner.remove(*broken)
    return len(broken)


def require_whole(runner, mvs: str, images: list[str]):
    found = problems(runner, mvs, images)
    if found:
        path, reason = next(iter(found.items()))
        raise SystemExit(f"[dense] {len(found)} of {2 * len(images)} depth/normal maps are missing, empty or cut off "
                         f"(first: {path}, {reason}); not fusing. Run again with --resume-dense --keep-remote to "
                         f"redo just those, or without --resume-dense for a clean run.")
