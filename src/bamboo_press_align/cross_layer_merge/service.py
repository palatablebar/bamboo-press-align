"""Deterministic cross-layer batch merge planner with char-safe drift bounds.

The planner decides *how* pending micro-batches may be combined across daylight
tiers.  It is a pure, O(n) streaming decision component: it never mutates the
ledger and every decision carries machine-readable reason codes and numeric
evidence so the system can explain why a merge was chosen or refused.

Safety invariant: by default light-carbonized (``light``) and deep-carbonized
(``deep``) batches are never grouped together, and any merge whose estimated
shift of the light shear estimate exceeds :class:`MergePolicy` tolerance is
refused in favour of smaller groups / standalone batches.
"""

from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass, field
from typing import Mapping, Sequence

from bamboo_press_align.char_grad_scheduler import DEFAULT_INITIAL_WEIGHTS
from bamboo_press_align.platen_batch_intake.contracts import (
    CHAR_GRADE_DEEP,
    CHAR_GRADE_LIGHT,
    PlatenReading,
)
from bamboo_press_align.cross_layer_merge.contracts import (
    BatchMergeProfile,
    GradeProfile,
    MergeGroupDecision,
    MergePlan,
    MergePolicy,
)

# Default raw-channel dispersion scales used when no trained light model is
# available (per-feature standard deviation in the channel's native unit).
_FALLBACK_SCALES: tuple[float, float, float, float] = (3.75, 0.45, 2.8, 1.6)


def _welford_stats(values: Sequence[float]) -> tuple[float, float]:
    """Return (mean, population std) with numerically stable Welford updates."""
    n = 0
    mean = 0.0
    m2 = 0.0
    for value in values:
        n += 1
        delta = value - mean
        mean += delta / n
        m2 += delta * (value - mean)
    if n == 0:
        return 0.0, 0.0
    variance = m2 / n
    return mean, math.sqrt(max(0.0, variance))


def build_batch_profile(batch_key: str, readings: Sequence[PlatenReading]) -> BatchMergeProfile:
    """Build a compact deterministic profile from typed (already filtered) readings."""
    by_grade: dict[str, list[PlatenReading]] = {}
    tiers: set[int] = set()
    bays: set[str] = set()
    ts_min: int | None = None
    ts_max: int | None = None
    for row in readings:
        by_grade.setdefault(row.char_grade or CHAR_GRADE_LIGHT, []).append(row)
        tiers.add(row.daylight_tier)
        bays.add(row.press_bay)
        ts_min = row.cycle_ts_ms if ts_min is None else min(ts_min, row.cycle_ts_ms)
        ts_max = row.cycle_ts_ms if ts_max is None else max(ts_max, row.cycle_ts_ms)

    grade_profiles: list[GradeProfile] = []
    for grade in sorted(by_grade):
        rows = by_grade[grade]
        means: list[float] = []
        stds: list[float] = []
        for idx in range(4):
            channel = [r.feature_vector()[idx] for r in rows]
            mean, std = _welford_stats(channel)
            means.append(mean)
            stds.append(std)
        grade_profiles.append(
            GradeProfile(
                char_grade=grade,
                sample_count=len(rows),
                feature_means=(means[0], means[1], means[2], means[3]),
                feature_std=(stds[0], stds[1], stds[2], stds[3]),
                tier_set=tuple(sorted({r.daylight_tier for r in rows})),
            )
        )

    return BatchMergeProfile(
        batch_key=batch_key,
        sample_count=len(readings),
        grades=tuple(grade_profiles),
        tier_set=tuple(sorted(tiers)),
        bay_set=tuple(sorted(bays)),
        ts_min_ms=int(ts_min or 0),
        ts_max_ms=int(ts_max or 0),
    )


def _model_scales_and_weights(
    grade: str,
    grade_models: Mapping[str, tuple[Sequence[float], object | None]] | None,
    light_model: tuple[Sequence[float], object | None] | None,
    profile: BatchMergeProfile,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Resolve (per-channel std scales, feature weights) for a grade."""
    model = None
    if grade_models is not None:
        model = grade_models.get(grade)
    if model is None and grade == CHAR_GRADE_LIGHT and light_model is not None:
        model = light_model
    weights = DEFAULT_INITIAL_WEIGHTS[:4]
    scales = _FALLBACK_SCALES
    if model is not None:
        w, snapshot = model
        if w is not None and len(w) >= 4:
            weights = tuple(float(w[i]) for i in range(4))  # type: ignore[assignment]
        if snapshot is not None and hasattr(snapshot, "feature_stats"):
            stds = tuple(float(stat.std_dev) for stat in snapshot.feature_stats[:4])
            if all(s > 1e-9 for s in stds):
                scales = stds  # type: ignore[assignment]
        else:
            gp = profile.grade(grade)
            if gp is not None and all(s > 1e-9 for s in gp.feature_std):
                scales = gp.feature_std
    else:
        gp = profile.grade(grade)
        if gp is not None and all(s > 1e-9 for s in gp.feature_std):
            scales = gp.feature_std
    return scales, weights  # type: ignore[return-value]


def _centroid(gp: GradeProfile, members: Sequence[GradeProfile]) -> tuple[float, ...]:
    total = sum(g.sample_count for g in members)
    if total == 0:
        return gp.feature_means
    return tuple(
        sum(g.sample_count * g.feature_means[i] for g in members) / total for i in range(4)
    )


def _group_drift_mpa(
    grade: str,
    member_profiles: Sequence[tuple[BatchMergeProfile, GradeProfile]],
    scales: Sequence[float],
    weights: Sequence[float],
    floor: float,
) -> float:
    """Max estimated shear-MPa shift of any member vs the merged centroid."""
    gps = [gp for _, gp in member_profiles]
    centroid = _centroid(gps[0], gps)
    worst = 0.0
    for _, gp in member_profiles:
        impact = 0.0
        for i in range(4):
            scale = max(scales[i], floor)
            impact += weights[i] * (gp.feature_means[i] - centroid[i]) / scale
        worst = max(worst, abs(impact))
    return worst


@dataclass
class _GroupAcc:
    index: int
    grade: str
    members: list[BatchMergeProfile] = field(default_factory=list)
    grade_slices: list[tuple[BatchMergeProfile, GradeProfile]] = field(default_factory=list)
    ts_min: int = 0
    ts_max: int = 0
    tiers: set[int] = field(default_factory=set)
    sample_count: int = 0
    max_drift: float = 0.0

    def add(self, profile: BatchMergeProfile, gp: GradeProfile) -> None:
        if not self.members:
            self.ts_min = profile.ts_min_ms
            self.ts_max = profile.ts_max_ms
        else:
            self.ts_min = min(self.ts_min, profile.ts_min_ms)
            self.ts_max = max(self.ts_max, profile.ts_max_ms)
        self.members.append(profile)
        self.grade_slices.append((profile, gp))
        self.tiers.update(profile.tier_set)
        self.sample_count += profile.sample_count

    def evaluate_drift(
        self,
        planner: "CrossLayerMergePlanner",
        grade_models: Mapping[str, tuple[Sequence[float], object | None]] | None,
        light_model: tuple[Sequence[float], object | None] | None,
    ) -> float:
        scales, weights = _model_scales_and_weights(
            self.grade, grade_models, light_model, self.members[0]
        )
        return _group_drift_mpa(
            self.grade, self.grade_slices, scales, weights, planner.policy.drift_scale_floor
        )


class CrossLayerMergePlanner:
    """Greedy deterministic best-fit planner with hard char/time/drift bounds."""

    def __init__(self, policy: MergePolicy | Mapping[str, object] | None = None) -> None:
        if policy is None:
            self.policy = MergePolicy()
        elif isinstance(policy, MergePolicy):
            self.policy = policy
        else:
            self.policy = MergePolicy.from_mapping(policy)

    def _pairwise_drift(
        self,
        a: BatchMergeProfile,
        b: BatchMergeProfile,
        grade: str,
        grade_models: Mapping[str, tuple[Sequence[float], object | None]] | None,
        light_model: tuple[Sequence[float], object | None] | None,
    ) -> float:
        ga = a.grade(grade) or a.grades[0]
        gb = b.grade(grade) or b.grades[0]
        scales, weights = _model_scales_and_weights(grade, grade_models, light_model, a)
        return _group_drift_mpa(
            grade, [(a, ga), (b, gb)], scales, weights, self.policy.drift_scale_floor
        )

    def plan(
        self,
        profiles: Sequence[BatchMergeProfile],
        grade_models: Mapping[str, tuple[Sequence[float], object | None]] | None = None,
        light_model: tuple[Sequence[float], object | None] | None = None,
    ) -> MergePlan:
        ordered = sorted(profiles, key=lambda p: (p.ts_min_ms, p.batch_key))
        groups: list[_GroupAcc] = []
        # Per-candidate record of why it could not join an existing group.
        blocked_notes: dict[str, list[str]] = {p.batch_key: [] for p in ordered}

        for profile in ordered:
            primary = profile.primary_grade
            primary_gp = profile.grade(primary) or profile.grades[0]
            best_group: _GroupAcc | None = None
            best_drift = math.inf
            for group in groups:
                codes = self._compatibility_codes(group, profile, primary, primary_gp)
                if codes:
                    blocked_notes[profile.batch_key].extend(codes)
                    continue
                # Evaluate drift on the would-be enlarged group.
                trial_slices = group.grade_slices + [(profile, primary_gp)]
                scales, weights = _model_scales_and_weights(
                    group.grade, grade_models, light_model, group.members[0]
                )
                drift = _group_drift_mpa(
                    group.grade, trial_slices, scales, weights, self.policy.drift_scale_floor
                )
                if drift > self.policy.max_estimate_drift_mpa + 1e-12:
                    blocked_notes[profile.batch_key].append(
                        f"drift_exceeds_tolerance:{drift:.3f}>{self.policy.max_estimate_drift_mpa:.3f}"
                    )
                    continue
                if drift < best_drift:
                    best_drift = drift
                    best_group = group
            if best_group is None:
                acc = _GroupAcc(index=len(groups), grade=primary)
                acc.add(profile, primary_gp)
                groups.append(acc)
            else:
                best_group.add(profile, primary_gp)
                best_group.max_drift = max(best_group.max_drift, best_drift)

        decisions: list[MergeGroupDecision] = []
        char_isolation: dict[str, dict[str, int]] = {}
        total_saved = 0.0
        max_light_drift = 0.0
        merge_group_count = 0
        merged_batch_count = 0
        input_samples = sum(p.sample_count for p in ordered)

        for idx, group in enumerate(groups):
            gid = f"MG-{idx + 1:03d}"
            keys = tuple(p.batch_key for p in group.members)
            tiers = tuple(sorted(group.tiers))
            cross_layer = len(tiers) >= 2
            drift = group.evaluate_drift(self, grade_models, light_model) if len(group.members) >= 2 else 0.0
            group.max_drift = max(group.max_drift, drift)
            saved = max(0, len(group.members) - 1) * self.policy.per_batch_fixed_ms
            total_saved += saved
            is_merge = len(group.members) >= 2
            if is_merge:
                merge_group_count += 1
                merged_batch_count += len(keys)
                if group.grade == CHAR_GRADE_LIGHT:
                    max_light_drift = max(max_light_drift, drift)

            digest = hashlib.sha256("|".join(sorted(keys)).encode("utf-8")).hexdigest()[:10]
            merged_key = f"merge-{gid.lower()}-{digest}"

            codes: list[str] = []
            rationale: list[str] = []
            blocking: list[str] = []
            if is_merge:
                codes.append(f"same_char_grade:{group.grade}")
                rationale.append(
                    f"{len(keys)} {group.grade}-char micro-batches grouped under {gid}; "
                    f"they share carbonization stratum {group.grade!r}, so no deep/light mixing occurs."
                )
                if cross_layer:
                    codes.append(f"cross_layer_daylight_tiers:{len(tiers)}")
                    rationale.append(
                        f"Cross-layer merge spans {len(tiers)} daylight tiers {list(tiers)}; "
                        f"canonical integer reduction keeps the combined result identical to the unmerged union."
                    )
                else:
                    codes.append("single_daylight_tier")
                    rationale.append(f"All members occupy daylight tiers {list(tiers)} (no cross-layer span).")
                codes.append(f"time_span_ms:{group.ts_max - group.ts_min}<={self.policy.max_time_span_ms}")
                rationale.append(
                    f"Cycle window span {group.ts_max - group.ts_min} ms is within "
                    f"{self.policy.max_time_span_ms} ms policy."
                )
                codes.append(f"estimated_light_drift_mpa:{drift:.4f}<={self.policy.max_estimate_drift_mpa:.3f}")
                rationale.append(
                    f"Profile-drift estimate for the {group.grade} shear estimate is {drift:.4f} MPa "
                    f"(tolerance {self.policy.max_estimate_drift_mpa:.3f} MPa); merge is accepted."
                )
                codes.append(f"commit_overhead_saved_ms:{saved:.1f}")
                rationale.append(
                    f"Combining {len(keys)} submissions into 1 eliminates {len(keys) - 1} fixed "
                    f"submit/commit passes (~{saved:.1f} ms at {self.policy.per_batch_fixed_ms:.1f} ms/pass)."
                )
            else:
                codes.append("singleton_keep_separate")
                rationale.append(
                    f"Batch {keys[0]} is kept as its own group {gid}: no compatible peer satisfied "
                    f"the char/time/drift bounds."
                )
                blocking.extend(self._singleton_blocking(ordered, group.members[0], grade_models, light_model))
                if blocking:
                    rationale.append("Basis for separation: " + "; ".join(blocking) + ".")

            for grade in {gp.char_grade for p in group.members for gp in p.grades} | {group.grade}:
                slot = char_isolation.setdefault(grade, {"batches": 0, "groups": 0, "merged_batches": 0})
                slot["batches"] += len(group.members)
                slot["groups"] += 1
                if is_merge:
                    slot["merged_batches"] += len(group.members)

            decisions.append(
                MergeGroupDecision(
                    group_id=gid,
                    decision="merge" if is_merge else "keep_separate",
                    batch_keys=keys,
                    merged_batch_key=merged_key,
                    char_grade=group.grade,
                    daylight_tiers=tiers,
                    cross_layer=cross_layer,
                    sample_count=group.sample_count,
                    time_span_ms=group.ts_max - group.ts_min,
                    estimated_drift_mpa=drift,
                    drift_tolerance_mpa=self.policy.max_estimate_drift_mpa,
                    compatibility_score=round(1.0 / (1.0 + max(drift, 0.0)), 6),
                    estimated_time_saved_ms=saved,
                    reason_codes=tuple(codes),
                    rationale=tuple(rationale),
                    blocking_reasons=tuple(sorted(set(blocking))),
                )
            )

        summary = (
            f"Planned {len(ordered)} micro-batches ({input_samples} billets) into {len(groups)} groups: "
            f"{merge_group_count} cross/within-layer merges covering {merged_batch_count} batches, "
            f"~{total_saved:.1f} ms fixed submit overhead saved; "
            f"max light-char estimated drift {max_light_drift:.4f} MPa "
            f"(tolerance {self.policy.max_estimate_drift_mpa:.3f}); "
            f"deep-char batches are isolated from light-char groups."
        )
        return MergePlan(
            policy=self.policy,
            groups=tuple(decisions),
            input_batch_count=len(ordered),
            input_sample_count=input_samples,
            merge_group_count=merge_group_count,
            merged_batch_count=merged_batch_count,
            total_time_saved_ms=total_saved,
            max_light_drift_mpa=max_light_drift,
            char_isolation=char_isolation,
            summary=summary,
        )

    def _compatibility_codes(
        self,
        group: _GroupAcc,
        profile: BatchMergeProfile,
        primary_grade: str,
        primary_gp: GradeProfile,
    ) -> list[str]:
        codes: list[str] = []
        if not self.policy.allow_cross_char and primary_grade != group.grade:
            codes.append(f"char_stratum_mismatch:{primary_grade}!={group.grade}")
        new_span = max(group.ts_max, profile.ts_max_ms) - min(group.ts_min, profile.ts_min_ms)
        if new_span > self.policy.max_time_span_ms:
            codes.append(f"time_window_exceeded:{new_span}>{self.policy.max_time_span_ms}")
        if len(group.members) + 1 > self.policy.max_group_batches:
            codes.append(f"group_size_limit:{len(group.members) + 1}>{self.policy.max_group_batches}")
        if group.sample_count + profile.sample_count > self.policy.max_group_samples:
            codes.append("group_sample_limit_exceeded")
        return codes

    def _pairwise_codes(self, solo: BatchMergeProfile, peer: BatchMergeProfile, grade: str) -> list[str]:
        codes: list[str] = []
        if not self.policy.allow_cross_char and peer.primary_grade != grade:
            codes.append(f"char_stratum_mismatch:{peer.primary_grade}!={grade}")
        span = max(solo.ts_max_ms, peer.ts_max_ms) - min(solo.ts_min_ms, peer.ts_min_ms)
        if span > self.policy.max_time_span_ms:
            codes.append(f"time_window_exceeded:{span}>{self.policy.max_time_span_ms}")
        if 2 > self.policy.max_group_batches:
            codes.append("group_size_limit")
        if solo.sample_count + peer.sample_count > self.policy.max_group_samples:
            codes.append("group_sample_limit_exceeded")
        return codes

    def _singleton_blocking(
        self,
        all_profiles: Sequence[BatchMergeProfile],
        solo: BatchMergeProfile,
        grade_models: Mapping[str, tuple[Sequence[float], object | None]] | None,
        light_model: tuple[Sequence[float], object | None] | None,
    ) -> list[str]:
        reasons: list[str] = []
        best_drift = math.inf
        best_peer: BatchMergeProfile | None = None
        best_codes: list[str] = []
        solo_grade = solo.primary_grade
        for peer in all_profiles:
            if peer.batch_key == solo.batch_key:
                continue
            codes = self._pairwise_codes(solo, peer, solo_grade)
            drift = self._pairwise_drift(solo, peer, solo_grade, grade_models, light_model)
            if drift < best_drift:
                best_drift = drift
                best_peer = peer
                best_codes = codes
        if best_peer is None:
            return ["no_other_batch_available"]
        if best_codes:
            reasons.append(f"nearest_peer={best_peer.batch_key} blocked_by[{';'.join(best_codes)}]")
        if best_drift > self.policy.max_estimate_drift_mpa + 1e-12:
            reasons.append(
                f"nearest_profile_drift={best_drift:.3f}MPa_exceeds_tolerance={self.policy.max_estimate_drift_mpa:.3f}MPa"
            )
        if not reasons:
            reasons.append(f"nearest_peer={best_peer.batch_key} would merge under greedy best-fit ordering")
        if solo_grade == CHAR_GRADE_DEEP:
            reasons.append("deep_char_stratum_kept_isolated_from_light_estimates")
        return reasons


def generate_merge_demo_batches(
    *,
    seed: int = 20261211,
    light_batches: int = 8,
    deep_batches: int = 3,
    per_batch: int = 10,
    base_ts_ms: int = 1_710_000_000_000,
) -> list[dict[str, object]]:
    """Generate a deterministic mixed multi-layer frame set for merge planning.

    Most light batches share a thermal profile and occupy different tier bands
    (cross-layer merge candidates); two light batches carry an anomalous hot
    profile that the drift gate should keep separate; deep batches use a hotter
    carbonization regime and must be isolated.  One frame also contains spacer
    and empty-slot rows that the intake masks.
    """
    rng = random.Random(seed)
    frames: list[dict[str, object]] = []
    total = light_batches + deep_batches
    # One early deep frame interleaves with the light stream (the contamination
    # scenario); the remaining deep frames arrive as a late cluster.
    deep_slots = {2} | set(range(light_batches, light_batches + deep_batches))
    hot_light_indices = {3, light_batches - 1}

    def _reading(idx: int, batch_idx: int, grade: str, tier: int, ts: int, temp_mean: float) -> PlatenReading:
        temp = temp_mean + rng.uniform(-1.6, 1.6)
        hydraulic = 3.8 + rng.uniform(-0.35, 0.35)
        solids = 49.0 + rng.uniform(-1.8, 1.8)
        moisture = 9.2 + rng.uniform(-1.1, 1.1)
        if grade == CHAR_GRADE_DEEP:
            shear = (
                15.8
                + 0.05 * (temp - 196.0)
                + 1.1 * (hydraulic - 3.8)
                + 0.1 * (solids - 49.0)
                - 0.3 * (moisture - 9.2)
                + rng.uniform(-0.15, 0.15)
            )
        else:
            shear = (
                12.4
                + 0.045 * (temp - temp_mean)
                + 1.15 * (hydraulic - 3.8)
                + 0.12 * (solids - 49.0)
                - 0.35 * (moisture - 9.2)
                + rng.uniform(-0.15, 0.15)
            )
        return PlatenReading(
            press_bay=f"BAY-{chr(65 + (batch_idx % 3))}",
            daylight_tier=tier,
            billet_id=f"MERGE-{seed}-B{batch_idx:02d}-{idx:03d}",
            cycle_ts_ms=ts,
            resin_formula_rev=1,
            platen_temp_c=round(temp, 6),
            hydraulic_mpa=round(hydraulic, 6),
            resin_solids_pct=round(solids, 6),
            strip_moisture_pct=round(moisture, 6),
            target_shear_mpa=round(shear, 6),
            char_grade=grade,
        )

    for b in range(total):
        ts = base_ts_ms + b * 120_000
        is_deep = b in deep_slots
        readings: list[PlatenReading] = []
        if is_deep:
            band = 24 + (b % 8)
            temp_mean = 196.0 + rng.uniform(-1.5, 2.5)
            grade = CHAR_GRADE_DEEP
        else:
            band = (b % 6) * 4 + 1  # tier bands 1-4, 5-8, ..., 21-24
            profile_shift = 9.0 if b in hot_light_indices else ((b % 3) - 1) * 0.9
            temp_mean = 158.0 + profile_shift
            grade = CHAR_GRADE_LIGHT
        for j in range(per_batch):
            tier = band + (j % 4)
            readings.append(_reading(j, b, grade, min(32, max(1, tier)), ts + j * 1000, temp_mean))

        if b == 0:
            # Fixed-width frame contains a dummy spacer and a genuine empty slot.
            readings.append(
                PlatenReading("BAY-A", 31, "MERGE-PAD-001", ts + 9000, 1, 999.0, 9.0, 90.0, 20.0, 0.0, True)
            )
            readings.append(
                PlatenReading(
                    press_bay="BAY-A", daylight_tier=32, billet_id="", cycle_ts_ms=ts + 9500,
                    resin_formula_rev=1, platen_temp_c=math.nan, hydraulic_mpa=math.nan,
                    resin_solids_pct=math.nan, strip_moisture_pct=math.nan, target_shear_mpa=math.nan,
                    is_empty_slot=True,
                )
            )
        frames.append({"batch_key": f"merge-demo-{b:02d}", "readings": [r.to_dict() for r in readings]})
    return frames


def plan_merge_profiles(
    profiles: Sequence[BatchMergeProfile],
    policy: MergePolicy | Mapping[str, object] | None = None,
    grade_models: Mapping[str, tuple[Sequence[float], object | None]] | None = None,
    light_model: tuple[Sequence[float], object | None] | None = None,
) -> MergePlan:
    """Functional shortcut for :class:`CrossLayerMergePlanner.plan`."""
    return CrossLayerMergePlanner(policy).plan(profiles, grade_models=grade_models, light_model=light_model)
