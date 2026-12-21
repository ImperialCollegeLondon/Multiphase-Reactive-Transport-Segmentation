from __future__ import annotations
from dataclasses import asdict, dataclass
import math
import numpy as np
from scipy import ndimage as ndi
def gmm2(values: np.ndarray) -> dict:
    """Fit a deterministic two-component Gaussian mixture for this V8 pilot."""
    values = np.asarray(values, np.float64).ravel()
    values = values[np.isfinite(values)]
    if values.size < 4 or np.ptp(values) < 1e-6:
        centre = float(np.median(values)) if values.size else 0.0
        scale = max(float(np.std(values)) if values.size else 0.0, 1.0)
        return {
            "means": np.asarray((centre - 0.5 * scale, centre + 0.5 * scale)),
            "stds": np.asarray((scale, scale)),
            "weights": np.asarray((0.5, 0.5)),
            "separation": 1.0,
        }
    lo, hi = np.percentile(values, (0.2, 99.8))
    trimmed = values[(values >= lo) & (values <= hi)]
    if trimmed.size >= 4:
        values = trimmed
    means = np.percentile(values, (20, 80)).astype(float)
    stds = np.full(2, max(values.std() / 2.0, 1.0))
    weights = np.asarray((0.35, 0.65), float)
    for _ in range(100):
        log_probability = np.column_stack(
            [
                np.log(weights[index] + 1e-12)
                - np.log(stds[index])
                - 0.5 * ((values - means[index]) / stds[index]) ** 2
                for index in range(2)
            ]
        )
        log_probability -= log_probability.max(axis=1, keepdims=True)
        probability = np.exp(log_probability)
        probability /= probability.sum(axis=1, keepdims=True)
        count = probability.sum(axis=0)
        next_means = (probability * values[:, None]).sum(axis=0) / count
        next_stds = np.sqrt(
            (probability * (values[:, None] - next_means) ** 2).sum(axis=0) / count
        ).clip(1.0, None)
        next_weights = count / values.size
        converged = np.max(np.abs(next_means - means)) < 0.01
        means, stds, weights = next_means, next_stds, next_weights
        if converged:
            break
    order = np.argsort(means)
    means, stds, weights = means[order], stds[order], weights[order]
    separation = (means[1] - means[0]) / max(
        math.sqrt(0.5 * (stds[0] ** 2 + stds[1] ** 2)), 1.0
    )
    return {"means": means, "stds": stds, "weights": weights, "separation": float(separation)}


def component_log_odds(values: np.ndarray, fit: dict) -> np.ndarray:
    values = np.asarray(values, np.float32)
    means, stds, weights = fit["means"], fit["stds"], fit["weights"]
    low = (
        np.log(weights[0] + 1e-12)
        - np.log(stds[0])
        - 0.5 * ((values - means[0]) / stds[0]) ** 2
    )
    high = (
        np.log(weights[1] + 1e-12)
        - np.log(stds[1])
        - 0.5 * ((values - means[1]) / stds[1]) ** 2
    )
    return high - low


def robust_affine(wet: np.ndarray, reaction: np.ndarray, rock: np.ndarray) -> tuple[float, float]:
    x = np.asarray(wet[::3, ::3], float)[rock[::3, ::3]][::3]
    y = np.asarray(reaction[::3, ::3], float)[rock[::3, ::3]][::3]
    if x.size < 32:
        x = np.asarray(wet, float)[rock][::32]
        y = np.asarray(reaction, float)[rock][::32]
    if x.size < 2:
        support = rock if np.any(rock) else np.ones(rock.shape, bool)
        delta = np.asarray(reaction, float)[support][::64] - np.asarray(wet, float)[support][::64]
        return 1.0, float(np.median(delta)) if delta.size else 0.0
    keep = np.ones(x.size, bool)
    slope, offset = 1.0, float(np.median(y - x))
    for _ in range(5):
        if np.count_nonzero(keep) < 2:
            break
        slope, offset = np.polyfit(x[keep], y[keep], 1)
        residual = y - (slope * x + offset)
        centre = np.median(residual[keep])
        scale = 1.4826 * np.median(np.abs(residual[keep] - centre)) + 1.0
        next_keep = np.abs(residual - centre) < 2.5 * scale
        if np.count_nonzero(next_keep) < 2:
            break
        keep = next_keep
    return float(slope), float(offset)


@dataclass(frozen=True)
class ReactionPilotParameters:
    p0_delta_weak_sigma: float
    p0_delta_seed_sigma: float
    p0_absolute_weak_log_odds: float
    p0_absolute_seed_log_odds: float
    dissolved_delta_weak_sigma: float
    dissolved_delta_seed_sigma: float
    dissolved_absolute_log_odds: float
    core_edge_guard_pixels: int = 5
    minimum_2d_component_pixels: int = 6


PARAMETERS = {
    "Exp3": ReactionPilotParameters(2.0, 3.0, 0.0, -0.8, 2.8, 4.2, 0.10),
    "Exp1": ReactionPilotParameters(2.1, 3.2, 0.0, -0.9, 3.0, 4.4, 0.15),
    "Exp4": ReactionPilotParameters(2.3, 3.5, -0.1, -1.0, 3.2, 4.8, 0.25),
}
def hysteresis_2d(weak: np.ndarray, seed: np.ndarray, minimum_pixels: int) -> np.ndarray:
    component, count = ndi.label(weak, structure=np.ones((3, 3), bool))
    if count == 0:
        return np.zeros(weak.shape, bool)
    selected = np.zeros(count + 1, bool)
    selected[np.unique(component[seed])] = True
    sizes = np.bincount(component.ravel(), minlength=count + 1)
    selected &= sizes >= minimum_pixels
    selected[0] = False
    return selected[component]


def normalize_reaction_to_wet(
    reaction: np.ndarray,
    wet: np.ndarray,
    stable_rock: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict]:
    fit_support = stable_rock & ndi.binary_erosion(stable_rock, structure=np.ones((3, 3), bool))
    if np.count_nonzero(fit_support) < 64:
        fit_support = stable_rock
    slope, offset = robust_affine(wet, reaction, fit_support)

    step = 4
    residual_small = reaction[::step, ::step].astype(np.float32) - (
        slope * wet[::step, ::step].astype(np.float32) + offset
    )
    support_small = fit_support[::step, ::step].copy()
    supported = residual_small[support_small]
    centre0 = float(np.median(supported)) if supported.size else 0.0
    sigma0 = (
        float(1.4826 * np.median(np.abs(supported - centre0)) + 1.0)
        if supported.size
        else 1.0
    )
    support_small &= np.abs(residual_small - centre0) < 2.5 * sigma0
    denominator = ndi.gaussian_filter(support_small.astype(np.float32), 15.0)
    local_small = ndi.gaussian_filter(residual_small * support_small, 15.0) / np.maximum(denominator, 1e-4)
    local_small[denominator < 0.02] = centre0
    zoom = (reaction.shape[0] / local_small.shape[0], reaction.shape[1] / local_small.shape[1])
    local = ndi.zoom(local_small, zoom, order=1, prefilter=False)[: reaction.shape[0], : reaction.shape[1]]
    normalized = (reaction.astype(np.float32) - offset - local) / max(slope, 0.05)
    normalized = ndi.gaussian_filter(normalized, 0.8)
    difference = normalized - wet.astype(np.float32)

    stable_values = difference[fit_support]
    centre = float(np.median(stable_values)) if stable_values.size else 0.0
    sigma = (
        float(1.4826 * np.median(np.abs(stable_values - centre)) + 1.0)
        if stable_values.size
        else 1.0
    )
    return normalized, difference, {
        "slope_reaction_from_wet": float(slope),
        "offset_reaction_from_wet": float(offset),
        "rock_residual_centre": centre,
        "rock_residual_sigma": sigma,
        "local_correction_min": float(np.min(local)),
        "local_correction_max": float(np.max(local)),
        "stable_rock_voxels": int(np.count_nonzero(fit_support)),
    }


def reaction_plane_from_initial_r4(
    experiment: str,
    reaction: np.ndarray,
    wet: np.ndarray,
    initial_label: np.ndarray,
    params: ReactionPilotParameters | None = None,
) -> tuple[np.ndarray, dict]:
    """Return six-phase candidates from raw grayscale and the accepted R0/P0.

    The current reaction image never defines the core.  Pore provenance is
    determined before fluid identity: only P0 or accepted R0-to-fluid evidence
    may contain CO2/brine.
    """
    params = PARAMETERS[experiment] if params is None else params
    core = initial_label > 0
    rock0 = initial_label == 1
    pore0 = initial_label == 2
    six = np.zeros(reaction.shape, np.uint8)
    if np.count_nonzero(rock0) < 64 or np.count_nonzero(pore0) < 16:
        six[rock0] = 1
        six[pore0] = 3
        return six, {
            "fallback": "insufficient accepted R0/P0 support",
            "parameters": asdict(params),
            "core_voxels": int(core.sum()),
            "rock0_voxels": int(rock0.sum()),
            "pore0_voxels": int(pore0.sum()),
            "dissolved_voxels": 0,
        }

    safe = ndi.distance_transform_cdt(core, metric="chessboard") > params.core_edge_guard_pixels
    stable_rock = rock0 & safe
    normalized, difference, normalization = normalize_reaction_to_wet(reaction, wet, stable_rock)

    phase_values = normalized[pore0 & safe][::6]
    if phase_values.size < 64:
        phase_values = normalized[pore0][::6]
    phase_fit = gmm2(phase_values)
    phase_odds = component_log_odds(normalized, phase_fit)
    centre = normalization["rock_residual_centre"]
    sigma = normalization["rock_residual_sigma"]

    p0_weak = (
        pore0
        & safe
        & (difference < centre - params.p0_delta_weak_sigma * sigma)
        & (phase_odds < params.p0_absolute_weak_log_odds)
    )
    p0_seed = (
        pore0
        & safe
        & (difference < centre - params.p0_delta_seed_sigma * sigma)
        & (phase_odds < params.p0_absolute_seed_log_odds)
    )
    co2_initial = hysteresis_2d(p0_weak, p0_seed, params.minimum_2d_component_pixels)

    dark_weak = (
        rock0
        & safe
        & (difference < centre - params.dissolved_delta_weak_sigma * sigma)
        & (phase_odds < -params.dissolved_absolute_log_odds)
    )
    dark_seed = (
        rock0
        & safe
        & (difference < centre - params.dissolved_delta_seed_sigma * sigma)
        & (phase_odds < -params.dissolved_absolute_log_odds)
    )
    bright_weak = (
        rock0
        & safe
        & (difference > centre + params.dissolved_delta_weak_sigma * sigma)
        & (phase_odds > params.dissolved_absolute_log_odds)
    )
    bright_seed = (
        rock0
        & safe
        & (difference > centre + params.dissolved_delta_seed_sigma * sigma)
        & (phase_odds > params.dissolved_absolute_log_odds)
    )
    dissolved_dark = hysteresis_2d(dark_weak, dark_seed, params.minimum_2d_component_pixels)
    dissolved_bright = hysteresis_2d(bright_weak, bright_seed, params.minimum_2d_component_pixels)
    dissolved = dissolved_dark | dissolved_bright

    co2_new = dissolved & (phase_odds < 0.0)
    brine_new = dissolved & ~co2_new
    six[rock0 & ~dissolved] = 1
    six[pore0 & co2_initial] = 2
    six[pore0 & ~co2_initial] = 3
    six[co2_new] = 4
    six[brine_new] = 5

    closure = int(np.count_nonzero(core & (six == 0))) + int(np.count_nonzero((~core) & (six != 0)))
    if closure:
        raise RuntimeError(f"{experiment}: plane closure failed with {closure} voxels")
    report = {
        **normalization,
        "parameters": asdict(params),
        "core_voxels": int(core.sum()),
        "rock0_voxels": int(rock0.sum()),
        "pore0_voxels": int(pore0.sum()),
        "co2_initial_voxels": int(co2_initial.sum()),
        "dissolved_voxels": int(dissolved.sum()),
        "co2_new_voxels": int(co2_new.sum()),
        "brine_new_voxels": int(brine_new.sum()),
        "phase_fit": {key: value.tolist() if hasattr(value, "tolist") else value for key, value in phase_fit.items()},
        "closure_violations": closure,
        "counts_six": np.bincount(six.ravel(), minlength=6)[:6].tolist(),
    }
    return six, report


