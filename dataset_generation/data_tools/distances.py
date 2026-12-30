"""Spatial-proximity distance computation for the collaborative VLM dataset.

Units: metres. All mesh vertices must already be in the same world frame.
Mesh ground truth requires optional numpy + python-fcl; never falls back to a
representative point or capsule approximation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from math import dist, isfinite
from typing import Any, Iterable, Optional, Sequence

DANGER_M = 0.5
CAUTION_M = 1.0


class GeometryError(ValueError):
    """Invalid or incomplete geometry/measurement."""


def _nonnegative(value: Optional[float], name: str) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise GeometryError(f"{name} must be a finite nonnegative number or None")
    value = float(value)
    if not isfinite(value) or value < 0:
        raise GeometryError(f"{name} must be finite and >= 0")
    return value


def _vec3(value: Sequence[float], name: str) -> tuple[float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise GeometryError(f"{name} must have exactly 3 coordinates")
    result = []
    for x in value:
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not isfinite(x):
            raise GeometryError(f"{name} must contain finite numbers")
        result.append(float(x))
    return tuple(result)  # type: ignore[return-value]


def representative_distance(tcp_world_m: Sequence[float], pelvis_world_m: Sequence[float]) -> float:
    """Euclidean TCP-to-pelvis distance, in metres (NOT ground truth)."""
    return dist(_vec3(tcp_world_m, 'tcp_world_m'), _vec3(pelvis_world_m, 'pelvis_world_m'))


def proximity_label(distance_min_m: Optional[float]) -> Optional[str]:
    d = _nonnegative(distance_min_m, 'distance_min_m')
    if d is None:
        return None
    if d < DANGER_M:
        return 'danger'
    if d < CAUTION_M:
        return 'caution'
    return 'safe'


def boundary_margin(distance_min_m: Optional[float]) -> Optional[float]:
    d = _nonnegative(distance_min_m, 'distance_min_m')
    return None if d is None else min(abs(d - DANGER_M), abs(d - CAUTION_M))


@dataclass(frozen=True)
class Mesh:
    """Triangular surface mesh in WORLD coordinates (metres).

    Vertices must reflect the current simulation frame and posed human body.
    Faces are zero-based vertex indices. Meshes should be watertight for
    reliable overlap/penetration interpretation.
    """
    name: str
    vertices_world_m: Sequence[Sequence[float]]
    faces: Sequence[Sequence[int]]


@dataclass(frozen=True)
class PairDistance:
    distance_m: float
    collision: bool
    robot_component: str
    human_component: str


@dataclass(frozen=True)
class DistanceResult:
    distance_robot_only_m: Optional[float]
    distance_payload_m: Optional[float]
    distance_min_m: Optional[float]
    distance_capsule_m: Optional[float]
    distance_rep_m: Optional[float]
    closest_component: Optional[str]
    closest_human_part: Optional[str]
    proximity_label: Optional[str]
    boundary_margin_m: Optional[float]
    collision: Optional[bool]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def combine_distances(
    robot_pairs: Iterable[PairDistance],
    payload_pairs: Iterable[PairDistance],
    *,
    payload_attached: bool,
    distance_rep_m: Optional[float] = None,
    distance_capsule_m: Optional[float] = None,
) -> DistanceResult:
    """Aggregate complete pairwise mesh measurements for one simulation frame.

    Missing required mesh measurements result in null ground truth. In particular,
    if the payload is attached but payload mesh measurements are missing, do not
    silently return the robot-only result. Collision/contact maps to zero.
    """
    if not isinstance(payload_attached, bool):
        raise GeometryError('payload_attached must be boolean')
    rep = _nonnegative(distance_rep_m, 'distance_rep_m')
    cap = _nonnegative(distance_capsule_m, 'distance_capsule_m')
    robots = list(robot_pairs)
    payloads = list(payload_pairs)
    for pair in robots + payloads:
        if not isinstance(pair, PairDistance):
            raise GeometryError('mesh pairs must be PairDistance instances')
        _nonnegative(pair.distance_m, 'pair.distance_m')
        if not isinstance(pair.collision, bool):
            raise GeometryError('pair.collision must be boolean')
        if not pair.robot_component or not pair.human_component:
            raise GeometryError('pair component names cannot be empty')

    def nearest(pairs: list[PairDistance]) -> Optional[PairDistance]:
        return min(pairs, key=lambda p: (0.0 if p.collision else p.distance_m)) if pairs else None

    robot = nearest(robots)
    payload = nearest(payloads) if payload_attached else None
    robot_d = None if robot is None else (0.0 if robot.collision else float(robot.distance_m))
    payload_d = None if payload is None else (0.0 if payload.collision else float(payload.distance_m))
    complete = robot is not None and (not payload_attached or payload is not None)
    winner = nearest(([robot] if robot else []) + ([payload] if payload else [])) if complete else None
    d_min = None if winner is None else (0.0 if winner.collision else float(winner.distance_m))
    # Pair collision is recorded separately; zero distance alone may be touching.
    collision = None if not complete else any(p.collision for p in robots + (payloads if payload_attached else []))
    return DistanceResult(
        distance_robot_only_m=robot_d,
        distance_payload_m=payload_d,
        distance_min_m=d_min,
        distance_capsule_m=cap,
        distance_rep_m=rep,
        closest_component=None if winner is None else winner.robot_component,
        closest_human_part=None if winner is None else winner.human_component,
        proximity_label=proximity_label(d_min),
        boundary_margin_m=boundary_margin(d_min),
        collision=collision,
    )


def _fcl_object(mesh: Mesh):
    try:
        import numpy as np
        import fcl
    except ImportError as exc:
        raise RuntimeError('Mesh distances require numpy and python-fcl in the simulation environment') from exc
    if not mesh.name:
        raise GeometryError('mesh name is required')
    vertices = np.asarray(mesh.vertices_world_m, dtype=np.float64)
    faces = np.asarray(mesh.faces)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 3 or not np.isfinite(vertices).all():
        raise GeometryError(f'{mesh.name}: invalid world-space vertices')
    if faces.ndim != 2 or faces.shape[1] != 3 or len(faces) == 0 or not np.issubdtype(faces.dtype, np.integer):
        raise GeometryError(f'{mesh.name}: faces must be integer triangles')
    if (faces < 0).any() or (faces >= len(vertices)).any():
        raise GeometryError(f'{mesh.name}: face index out of bounds')
    model = fcl.BVHModel()
    model.beginModel(len(vertices), len(faces))
    model.addSubModel(vertices, faces.astype(np.int32))
    model.endModel()
    return fcl.CollisionObject(model)


def mesh_pair_distance(robot_mesh: Mesh, human_mesh: Mesh) -> PairDistance:
    """FCL triangle-mesh distance and collision test for two world-space meshes.

    Collision means overlap/contact according to FCL. FCL distance is unsigned;
    the dataset's distance is clamped to zero for collision.
    """
    try:
        import fcl
    except ImportError as exc:
        raise RuntimeError('Install python-fcl in a compatible dedicated environment') from exc
    a, b = _fcl_object(robot_mesh), _fcl_object(human_mesh)
    collision_result = fcl.CollisionResult()
    contacts = fcl.collide(a, b, fcl.CollisionRequest(num_max_contacts=1, enable_contact=True), collision_result)
    if contacts > 0:
        return PairDistance(0.0, True, robot_mesh.name, human_mesh.name)
    distance_result = fcl.DistanceResult()
    d = float(fcl.distance(a, b, fcl.DistanceRequest(enable_nearest_points=True), distance_result))
    _nonnegative(d, 'FCL distance')
    return PairDistance(d, False, robot_mesh.name, human_mesh.name)


def measure_scene(
    robot_meshes: Sequence[Mesh],
    human_meshes: Sequence[Mesh],
    *,
    payload_meshes: Sequence[Mesh] = (),
    payload_attached: bool,
    tcp_world_m: Optional[Sequence[float]] = None,
    pelvis_world_m: Optional[Sequence[float]] = None,
    distance_capsule_m: Optional[float] = None,
) -> DistanceResult:
    """Measure all current-frame mesh pairs; do not pass simplified collision hulls.

    Callers must supply all robot links INCLUDING gripper and all posed human
    surface meshes; attached payloads must be supplied when grasped.
    """
    rep = None
    if tcp_world_m is not None and pelvis_world_m is not None:
        rep = representative_distance(tcp_world_m, pelvis_world_m)
    if not robot_meshes or not human_meshes or (payload_attached and not payload_meshes):
        return combine_distances([], [], payload_attached=payload_attached,
                                 distance_rep_m=rep, distance_capsule_m=distance_capsule_m)
    robot_pairs = [mesh_pair_distance(r, h) for r in robot_meshes for h in human_meshes]
    payload_pairs = ([mesh_pair_distance(p, h) for p in payload_meshes for h in human_meshes]
                     if payload_attached else [])
    return combine_distances(robot_pairs, payload_pairs, payload_attached=payload_attached,
                             distance_rep_m=rep, distance_capsule_m=distance_capsule_m)
