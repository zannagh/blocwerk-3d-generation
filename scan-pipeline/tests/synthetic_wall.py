"""A made-up climbing wall as points with normals: 45 degree overhang, kickboard, left side wall, floor, mat, volume.

Scan world: y up. The wall faces +z, the overhang leans towards +z. Metres.
"""

import numpy as np

S45 = np.sqrt(0.5)
OVERHANG = {"origin": [0, 0.4, 0], "u": [1, 0, 0], "v": [0, S45, S45]}
KICKBOARD = {"origin": [0, 0, 0], "u": [1, 0, 0], "v": [0, 1, 0]}
SIDE = {"origin": [0, 0, 0], "u": [0, 0, -1], "v": [0, 1, 0]}  # plane x = 0, faces +x


def frame(plane):
    o, u, v = (np.array(plane[k], float) for k in ("origin", "u", "v"))
    return o, u, v, np.cross(u, v)


def patch(plane, a, b, rng, density=4000, noise=0.002, keep=None):
    """Random points on a rectangle of the plane."""
    o, u, v, n = frame(plane)
    count = int((a[1] - a[0]) * (b[1] - b[0]) * density)
    s, t = rng.uniform(*a, count), rng.uniform(*b, count)
    if keep is not None:
        ok = keep(s, t)
        s, t = s[ok], t[ok]
    p = o + s[:, None] * u + t[:, None] * v + rng.normal(0, noise, len(s))[:, None] * n
    return p, np.repeat(n[None], len(p), 0)


def bumps(plane, a, b, rng, count, height=0.05, radius=0.05):
    """Holds: half-spheres standing on the plane."""
    o, u, v, n = frame(plane)
    out_p, out_n = [], []
    for _ in range(count):
        c = o + rng.uniform(*a) * u + rng.uniform(*b) * v
        d = rng.normal(size=(150, 3))
        d /= np.linalg.norm(d, axis=1)[:, None]
        d = np.where((d @ n < 0)[:, None], -d, d)
        out_p.append(c + d * [radius] + (d @ n)[:, None] * n * (height - radius))
        out_n.append(d)
    return np.concatenate(out_p), np.concatenate(out_n)


def under_overhang(s, t):
    """On the side wall (a = -z): the triangle in front of and below the overhang, 2 m deep."""
    z = -s
    return (z > 0) & (z < 2.0) & (t < 0.4 + 2.4) & (z > t - 0.4)


def cameras(target, normal, count, rng, distance=1.8, spread=0.8):
    """ARKit camera-to-world poses looking at the target from in front."""
    out = []
    for _ in range(count):
        look = -np.asarray(normal, float)
        c = np.asarray(target, float) - look * distance + rng.uniform(-spread, spread, 3)
        z = -look
        x = np.cross([0, 1, 0], z)
        x = x / np.linalg.norm(x)
        pose = np.eye(4)
        pose[:3, :3] = np.stack([x, np.cross(z, x), z], 1)
        pose[:3, 3] = c
        out.append(pose)
    return out


def wall(seed=0, kickboard=True, side=True, mat=True, volume=True, room=True, floor=True, holds=150):
    """(points, normals, camera poses) of the wall with the chosen parts."""
    rng = np.random.default_rng(seed)
    parts = [patch(OVERHANG, (0, 4), (0, 3), rng), bumps(OVERHANG, (.1, 3.9), (.1, 2.9), rng, holds)]
    c2w = cameras([2, 1.4, 1.0], frame(OVERHANG)[3], 60, rng)
    if kickboard:
        parts += [patch(KICKBOARD, (0, 4), (0, .4), rng), bumps(KICKBOARD, (.1, 3.9), (.1, .3), rng, 40, .03, .03)]
        c2w += cameras([2, .2, 0], [0, 0, 1], 15, rng, 1.5, .1)
    if side:
        parts += [patch(SIDE, (-2, 0), (0, 2.8), rng, keep=under_overhang),
                  bumps(SIDE, (-1.6, -1.2), (.2, 1.2), rng, 30, .04, .04)]
        c2w += cameras([0, .9, 1.2], [1, 0, 0], 20, rng, 1.5, .2)
    if floor:
        parts.append(patch({"origin": [0, 0, 0], "u": [1, 0, 0], "v": [0, 0, -1]}, (0, 4), (-3, 0), rng))
    if mat:
        parts.append(patch({"origin": [0, .1, 0], "u": [1, 0, 0], "v": [0, 0, -1]}, (1, 3), (-2, -.4), rng))
    if volume:  # a box face 15 cm in front of the overhang
        o, u, v, n = frame(OVERHANG)
        face = {"origin": o + .15 * n, "u": u, "v": v}
        parts += [patch(face, (1, 1.7), (1, 1.6), rng), bumps(face, (1.1, 1.6), (1.1, 1.5), rng, 3, .03, .03)]
    if room:  # a room wall that faces the cameras, 60 cm behind and beside the overhang
        o, u, v, n = frame(OVERHANG)
        far = {"origin": np.array([4.6, 0.4, -.4]), "u": u, "v": v}
        parts += [patch(far, (0, 1.2), (0, 2), rng), bumps(far, (.2, 1), (.2, 1.8), rng, 6)]
        c2w += cameras([5.2, 1.1, .3], n, 8, rng, 1.5, .1)
    return np.concatenate([p for p, _ in parts]), np.concatenate([n for _, n in parts]), np.array(c2w)
