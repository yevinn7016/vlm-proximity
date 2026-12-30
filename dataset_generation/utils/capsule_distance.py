import numpy as np


def fit_capsule(vertices):
    """Conservative PCA capsule enclosing all input vertices."""
    v = np.asarray(vertices, dtype=np.float64)

    if v.ndim != 2 or v.shape[1] != 3 or len(v) < 3:
        raise ValueError("Invalid capsule vertices")
    if not np.isfinite(v).all():
        raise ValueError("Non-finite capsule vertices")

    center = v.mean(axis=0)
    centered = v - center
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    axis = vh[0]

    projection = centered @ axis
    radial = centered - np.outer(projection, axis)

    radius = float(np.linalg.norm(radial, axis=1).max())

    # Keeping both axial extrema ensures every vertex is
    # enclosed by the capsule (possibly conservatively).
    p0 = center + float(projection.min()) * axis
    p1 = center + float(projection.max()) * axis

    return {
        "p0": p0,
        "p1": p1,
        "radius": radius,
    }


def segment_distance(a0, a1, b0, b1):
    """Exact closest distance for two finite 3D segments."""
    a0, a1, b0, b1 = [
        np.asarray(x, dtype=np.float64)
        for x in (a0, a1, b0, b1)
    ]

    u = a1 - a0
    v = b1 - b0
    w = a0 - b0

    A = float(u @ u)
    B = float(u @ v)
    C = float(v @ v)
    D = float(u @ w)
    E = float(v @ w)
    eps = 1e-12

    if A <= eps and C <= eps:
        return float(np.linalg.norm(w))

    candidates = []

    def add(s, t):
        s = float(np.clip(s, 0.0, 1.0))
        t = float(np.clip(t, 0.0, 1.0))
        candidates.append(float(np.linalg.norm(w + s*u - t*v)))

    if A <= eps:
        add(0.0, E / C)
    elif C <= eps:
        add(-D / A, 0.0)
    else:
        denom = A*C - B*B

        if denom > eps:
            s = (B*E - C*D) / denom
            t = (A*E - B*D) / denom
            if 0.0 <= s <= 1.0 and 0.0 <= t <= 1.0:
                add(s, t)

        add(0.0, E / C)
        add(1.0, (E + B) / C)
        add(-D / A, 0.0)
        add((B - D) / A, 1.0)

    return min(candidates)


def capsule_distance(a, b):
    d = segment_distance(a["p0"], a["p1"], b["p0"], b["p1"])
    return max(0.0, d - a["radius"] - b["radius"])


def minimum_capsule_distance(robot_capsules, human_capsules):
    if not robot_capsules or not human_capsules:
        return None

    return min(
        capsule_distance(a, b)
        for a in robot_capsules
        for b in human_capsules
    )


def nearest_capsule_pair(robot_capsules, human_capsules):
    """Return the closest capsule pair and its geometry diagnostics."""
    if not robot_capsules or not human_capsules:
        return None

    best = None

    for robot in robot_capsules:
        for human in human_capsules:
            axis_distance = segment_distance(
                robot["p0"],
                robot["p1"],
                human["p0"],
                human["p1"],
            )

            surface_distance = max(
                0.0,
                axis_distance - robot["radius"] - human["radius"],
            )

            if best is None or surface_distance < best["distance_m"]:
                best = {
                    "robot_name": robot.get("name", "unknown"),
                    "human_name": human.get("name", "unknown"),
                    "robot_radius_m": float(robot["radius"]),
                    "human_radius_m": float(human["radius"]),
                    "axis_distance_m": float(axis_distance),
                    "distance_m": float(surface_distance),
                }

    return best
