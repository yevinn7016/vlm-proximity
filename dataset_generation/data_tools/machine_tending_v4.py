"""Pure-CPU Machine Tending v4 sampling helpers.

These helpers rank candidates only.  They never define proximity labels; the
Isaac worker's final skinned-mesh audit remains authoritative.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path


RISK_LABELS = ("danger", "caution", "safe")
STAGE_COUNT = 17

# Coarse XY swept envelopes derived from the 17 keyframes.  Radius includes
# robot links around the keyframe, not just the TCP.  Payload stages receive a
# further radius below.  This is deliberately conservative and is only a
# preflight ranking model.
STAGE_ENVELOPES = {
    0: ((0.00, 0.00, 0.46), (0.38, -0.32, 0.34)),
    1: ((0.00, 0.00, 0.46), (0.38, -0.32, 0.38)),
    2: ((0.00, 0.00, 0.46), (0.38, -0.32, 0.42)),
    3: ((0.00, 0.00, 0.46), (0.38, -0.32, 0.42)),
    4: ((0.00, 0.00, 0.46), (0.72, 0.12, 0.42)),
    5: ((0.00, 0.00, 0.46), (0.82, 0.34, 0.44)),
    6: ((0.00, 0.00, 0.46), (0.82, 0.34, 0.46)),
    7: ((0.00, 0.00, 0.46), (0.82, 0.34, 0.42)),
    8: ((0.00, 0.00, 0.46), (0.82, 0.34, 0.45)),
    9: ((0.00, 0.00, 0.46), (0.82, 0.34, 0.46)),
    10: ((0.00, 0.00, 0.46), (0.82, 0.34, 0.46)),
    11: ((0.00, 0.00, 0.46), (0.82, 0.34, 0.46)),
    12: ((0.00, 0.00, 0.46), (0.72, 0.12, 0.42)),
    13: ((0.00, 0.00, 0.46), (0.38, -0.02, 0.40)),
    14: ((0.00, 0.00, 0.46), (0.38, -0.02, 0.42)),
    15: ((0.00, 0.00, 0.46), (0.38, -0.02, 0.36)),
    16: ((0.00, 0.00, 0.46), (0.38, -0.02, 0.34)),
}
# Stage 2 is grasp setup: the payload is still on the supply tray.  Stage 3 is
# the first attached-payload keyframe.  This only affects candidate ranking;
# the worker remains authoritative for payload inclusion in distance GT.
PAYLOAD_STAGES = frozenset((3, 4, 5, 6, 10, 11, 12, 13, 14))
SAFE_HARD_STAGES = frozenset((6, 8, 9, 11))
SUPPLEMENT_POSITION_SAMPLER_VERSION = "mt_v4_supplement_grid_feedback_v1"
SUPPLEMENT_DEFAULT_OFFSETS_M = {2: 0.52, 3: 0.52}


def load_cell_quota_manifest(path: str | Path) -> dict[tuple[int, str], int]:
    """Load an explicit Machine Tending Stage x risk quota manifest."""
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    entries = document.get("cells") if isinstance(document, dict) else None
    if not isinstance(entries, list) or not entries:
        raise ValueError("quota manifest must contain a non-empty cells list")
    quotas = {}
    for entry in entries:
        stage = entry.get("stage")
        risk = entry.get("risk")
        quota = entry.get("quota")
        if stage not in range(STAGE_COUNT) or risk not in RISK_LABELS:
            raise ValueError(f"invalid manifest cell: {entry!r}")
        if not isinstance(quota, int) or quota < 1:
            raise ValueError(f"invalid manifest quota: {entry!r}")
        cell = (stage, risk)
        if cell in quotas:
            raise ValueError(f"duplicate manifest cell: {cell}")
        quotas[cell] = quota
    return quotas


def allocate_cell_quotas(total: int, seed: int = 0) -> dict[tuple[int, str], int]:
    """Distribute a total as evenly as possible over all 51 cells."""
    if total < 1:
        raise ValueError("total must be positive")
    cells = [(stage, risk) for stage in range(STAGE_COUNT) for risk in RISK_LABELS]
    base, remainder = divmod(total, len(cells))
    quotas = {cell: base for cell in cells}
    order = list(cells)
    random.Random(seed ^ 0x4D543451).shuffle(order)
    for cell in order[:remainder]:
        quotas[cell] += 1
    return quotas


def _cell_counts(runs, accepted_rows):
    attempts = Counter()
    accepted = Counter()
    last_attempt = {}
    consecutive_failures = Counter()
    for index, run in enumerate(runs):
        cell = (run.get("target_process_stage_index"), run.get("target_risk_label"))
        if cell[0] not in range(STAGE_COUNT) or cell[1] not in RISK_LABELS:
            continue
        attempts[cell] += 1
        last_attempt[cell] = index
        if run.get("accepted", 0):
            consecutive_failures[cell] = 0
        else:
            consecutive_failures[cell] += 1
    for row in accepted_rows:
        cell = (row.get("robot_task_stage_index"), row.get("skin_label"))
        if isinstance(cell[0], str) and cell[0].isdigit():
            cell = (int(cell[0]), cell[1])
        if cell[0] in range(STAGE_COUNT) and cell[1] in RISK_LABELS:
            accepted[cell] += 1
    return attempts, accepted, last_attempt, consecutive_failures


def select_cell(quotas, runs, accepted_rows, seed: int,
                failure_streak_limit: int = 4, cooldown_runs: int = 12):
    """Select a deficient cell while rotating temporarily failing cells.

    A cooled cell is reconsidered after ``cooldown_runs`` other run selections.
    If every deficient cell is cooling, the least recently attempted cell is
    selected so no combination can be permanently excluded.
    """
    attempts, accepted, last_attempt, streaks = _cell_counts(runs, accepted_rows)
    deficient = [cell for cell, quota in quotas.items() if accepted[cell] < quota]
    if not deficient:
        return None, {}
    now = len(runs)
    active = [cell for cell in deficient if not (
        streaks[cell] >= failure_streak_limit
        and now - last_attempt.get(cell, -cooldown_runs) < cooldown_runs
    )]
    pool = active or deficient
    risk_attempts = Counter()
    stage_attempts = Counter()
    for (stage, risk), count in attempts.items():
        risk_attempts[risk] += count
        stage_attempts[stage] += count

    def tie(cell):
        digest = hashlib.sha256(f"{seed}:{cell[0]}:{cell[1]}".encode()).digest()
        return int.from_bytes(digest[:8], "big")

    def key(cell):
        quota = max(1, quotas[cell])
        # First preserve risk and stage exploration, then fill cell deficits.
        return (
            risk_attempts[cell[1]],
            stage_attempts[cell[0]],
            accepted[cell] / quota,
            attempts[cell],
            streaks[cell],
            tie(cell),
        )

    selected = min(pool, key=key)
    return selected, {
        "quota": quotas[selected],
        "attempts_before": attempts[selected],
        "accepted_before": accepted[selected],
        "consecutive_failures_before": streaks[selected],
        "cooldown_active_cells": len(deficient) - len(active),
        "failure_streak_limit": failure_streak_limit,
        "cooldown_runs": cooldown_runs,
    }


def machine_position_candidates(stage: int, risk: str):
    """Return diverse, physically available CNC aisle candidates."""
    if stage not in range(STAGE_COUNT) or risk not in RISK_LABELS:
        raise ValueError("invalid Machine Tending stage/risk")
    if risk == "danger":
        return [(0.50, -0.70), (0.85, -0.70), (1.05, -0.70)]
    if risk == "caution":
        # v3 showed the rear-left (-.55,.30) anchor was consistently Danger.
        return [
            (0.45, -0.85), (0.75, -0.85), (1.05, -0.85), (1.35, -0.85),
            (0.45, -1.00), (0.75, -1.00), (1.05, -1.00), (1.35, -1.00),
            (1.65, 0.30), (1.85, 0.45),
        ]
    # New front-aisle bands extend beyond v3's -1.30 m limit.  Hard CNC stages
    # are given extra far candidates, but retain nearer candidates for variety.
    candidates = [
        (0.35, -1.35), (0.70, -1.35), (1.05, -1.35), (1.40, -1.35),
        (0.35, -1.50), (0.70, -1.50), (1.05, -1.50), (1.40, -1.50),
        (0.35, -1.65), (0.70, -1.65), (1.05, -1.65), (1.40, -1.65),
        (-0.75, -0.95), (1.90, -0.95),
    ]
    if stage in SAFE_HARD_STAGES:
        candidates.extend([(0.20, -1.75), (0.70, -1.75),
                           (1.20, -1.75), (1.55, -1.70)])
    return candidates


def supplement_position_candidates(stage: int, risk: str):
    """Dense macro-region search used only by explicit supplement manifests.

    Stage 2/3 Caution points cover the inside edge and the gap between legacy
    anchors 8/9.  All points remain in the CNC side service aisle (x >= 1.35).
    """
    if risk != "caution" or stage not in (2, 3):
        return machine_position_candidates(stage, risk)
    xs = (1.35, 1.42, 1.49, 1.56, 1.63)
    ys = (0.06, 0.15, 0.24, 0.33, 0.42)
    return [(x, y) for x in xs for y in ys]


def position_macro_region(point) -> str:
    """Stable coarse region used for forced exploration and feedback."""
    x, y = point
    return f"x{int((x - 1.35) // .14):02d}_y{int((y - .06) // .18):02d}"


def empirical_offset_m(runs, stage: int, risk: str, point,
                       animation_asset=None, body_width_scale: float = 1.0):
    """Return robust measured-minus-model clearance feedback for a region."""
    values = []
    region = position_macro_region(point)
    for run in runs:
        if (run.get("target_process_stage_index"), run.get("target_risk_label")) != (stage, risk):
            continue
        if run.get("position_macro_region") != region:
            continue
        measured = run.get("observed_skinned_distance_m")
        x, y = run.get("x"), run.get("y")
        if not isinstance(measured, (int, float)) or not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
            continue
        predicted = estimated_surface_clearance(
            (x, y), stage, run.get("animation_asset"),
            run.get("body_width_scale", 1.0),
        )
        values.append(float(measured) - predicted)
    if not values:
        return SUPPLEMENT_DEFAULT_OFFSETS_M.get(stage, 0.0)
    values.sort()
    median = values[len(values) // 2]
    return max(-0.25, min(0.80, median))


def select_supplement_model(models, runs, cell, seed: int,
                            failure_limit: int = 3):
    """Balance attempts per cell and avoid a failing-model lock-in."""
    ids = [model["id"] for model in models]
    attempts = Counter()
    streaks = Counter()
    totals = Counter(run.get("human_model_id") for run in runs)
    for run in runs:
        if (run.get("target_process_stage_index"), run.get("target_risk_label")) != cell:
            continue
        model_id = run.get("human_model_id")
        if model_id not in ids:
            continue
        attempts[model_id] += 1
        streaks[model_id] = 0 if run.get("accepted", 0) else streaks[model_id] + 1
    minimum = min(attempts[model_id] for model_id in ids)
    pool = [model_id for model_id in ids if attempts[model_id] == minimum]
    non_stuck = [model_id for model_id in pool if streaks[model_id] < failure_limit]
    pool = non_stuck or pool
    rng = random.Random(seed ^ 0x53555050)
    rng.shuffle(pool)
    selected = min(pool, key=lambda model_id: (totals[model_id], streaks[model_id]))
    return next(model for model in models if model["id"] == selected)


def forced_region_exclusions(runs, cell, failure_limit: int = 4):
    """Exclude the last repeatedly failing macro-region for one selection."""
    relevant = [run for run in runs if
                (run.get("target_process_stage_index"), run.get("target_risk_label")) == cell]
    if not relevant:
        return set()
    last_region = relevant[-1].get("position_macro_region")
    if last_region is None:
        return set()
    streak = 0
    for run in reversed(relevant):
        if run.get("position_macro_region") != last_region or run.get("accepted", 0):
            break
        streak += 1
    return {last_region} if streak >= failure_limit else set()


def animation_reach_margin(animation_asset: str | None, body_width_scale: float = 1.0):
    """Conservative planar Human protrusion beyond the pelvis anchor."""
    name = (animation_asset or "embedded").lower()
    margin = 0.34
    if any(token in name for token in ("stretch", "reach", "push", "pick", "snatch")):
        margin += 0.14
    elif "walk" in name:
        margin += 0.08
    return margin * max(0.95, float(body_width_scale))


def estimated_surface_clearance(point, stage: int, animation_asset=None,
                                body_width_scale: float = 1.0):
    """Conservative XY surface clearance including payload and Human reach."""
    px, py = point
    human_radius = animation_reach_margin(animation_asset, body_width_scale)
    payload_extra = 0.16 if stage in PAYLOAD_STAGES else 0.0
    clearances = []
    for cx, cy, radius in STAGE_ENVELOPES[stage]:
        extra = payload_extra if (cx, cy) != (0.0, 0.0) else 0.0
        clearances.append(math.hypot(px - cx, py - cy) - radius - extra - human_radius)
    return min(clearances)


def candidate_score(point, stage: int, risk: str, animation_asset=None,
                    body_width_scale: float = 1.0, prior_attempts: int = 0,
                    empirical_offset: float = 0.0,
                    placement_collision_attempts: int = 0):
    """Rank a candidate; lower is better. Final labels still use Skinned GT."""
    if risk == "danger":
        # Preserve the v3 advantage for Danger.
        work = STAGE_ENVELOPES[stage][1]
        approx = min(math.hypot(*point), math.hypot(point[0]-work[0], point[1]-work[1]))
        geometry_penalty = abs(approx - 0.38)
    else:
        clearance = estimated_surface_clearance(
            point, stage, animation_asset, body_width_scale
        ) + empirical_offset
        if risk == "caution":
            # Aim well inside Caution so both proxy and Skinned labels can
            # agree without relaxing either the 0.5/1.0 m thresholds or 5 cm.
            geometry_penalty = abs(clearance - 0.75)
            if not 0.65 <= clearance <= 0.85:
                geometry_penalty += 1.5 + abs(clearance - 0.75)
        else:
            # Prefer an internal planning margin; the final Safe threshold
            # remains exactly 1.0 m in the authoritative Skinned audit.
            geometry_penalty = abs(clearance - 1.22)
            if clearance < 1.10:
                geometry_penalty += 3.0 + (1.10 - clearance) * 4.0
            if stage in SAFE_HARD_STAGES and point[1] > -1.45:
                geometry_penalty += 1.5
    # Soft history penalty prevents a repeatedly failing anchor from dominating
    # while retaining every anchor as a future candidate.
    collision_penalty = min(int(placement_collision_attempts), 6) * 0.35
    return geometry_penalty + min(int(prior_attempts), 12) * 0.08 + collision_penalty

