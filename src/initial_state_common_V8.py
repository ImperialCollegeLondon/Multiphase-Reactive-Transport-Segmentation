from __future__ import annotations
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from pilot_common_V8 import component_log_odds, gmm2, robust_affine, specimen_core
@dataclass(frozen=True)
class InitialStateParameters:
    dry_weak_log_odds: float = 10.0
    dry_seed_log_odds: float = 12.0
    stable_rock_log_odds: float = -2.5
    wet_override_weak_sigma: float = 3.5
    wet_override_seed_sigma: float = 5.0
    wet_absolute_weak_log_odds: float = 0.0
    wet_absolute_seed_log_odds: float = 0.75
    core_edge_guard_pixels: int = 48
    adjacency_pixels: int = 3
    minimum_override_component_pixels: int = 12
    independent_override_component_pixels: int = 32
    independent_override_seed_pixels: int = 8


PARAMETERS = InitialStateParameters()
def hysteresis_components(weak: np.ndarray, seed: np.ndarray, minimum_pixels: int) -> np.ndarray:
    components, count = ndi.label(weak, structure=np.ones((3, 3), bool))
    if count == 0:
        return np.zeros(weak.shape, bool)
    sizes = np.bincount(components.ravel(), minlength=count + 1)
    seeded = np.zeros(count + 1, bool)
    seeded[np.unique(components[seed])] = True
    seeded &= sizes >= minimum_pixels
    seeded[0] = False
    return seeded[components]


def dry_core_and_pore(dry: np.ndarray, params: InitialStateParameters = PARAMETERS):
    core, exterior_threshold = specimen_core(dry)
    # Parameter estimation uses a regular deterministic subsample; the fitted
    # likelihood is still evaluated on every voxel below.
    sample = core[::6, ::6]
    fit = gmm2(np.asarray(dry[::6, ::6])[sample])
    odds = component_log_odds(dry, fit, high_is_positive=False)
    weak = core & (odds > params.dry_weak_log_odds)
    seed = core & (odds > params.dry_seed_log_odds)
    pore = hysteresis_components(weak, seed, minimum_pixels=4)
    return core, pore, odds, fit, float(exterior_threshold)


def normalize_wet_against_dry(
    dry: np.ndarray,
    wet: np.ndarray,
    stable_rock: np.ndarray,
):
    fit_support = stable_rock & ndi.binary_erosion(stable_rock, structure=np.ones((3, 3), bool))
    if np.count_nonzero(fit_support) < 64:
        fit_support = stable_rock
    slope, offset = robust_affine(dry, wet, fit_support)

    step = 4
    residual_small = wet[::step, ::step].astype(np.float32) - (
        slope * dry[::step, ::step].astype(np.float32) + offset
    )
    support_small = fit_support[::step, ::step].copy()
    support_values = residual_small[support_small]
    centre0 = float(np.median(support_values)) if support_values.size else 0.0
    sigma0 = (
        float(1.4826 * np.median(np.abs(support_values - centre0)) + 1.0)
        if support_values.size
        else 1.0
    )
    support_small &= np.abs(residual_small - centre0) < 2.5 * sigma0
    denominator = ndi.gaussian_filter(support_small.astype(np.float32), 18.0)
    local_small = ndi.gaussian_filter(residual_small * support_small, 18.0) / np.maximum(denominator, 1e-4)
    local_small[denominator < 0.02] = centre0
    zoom = (dry.shape[0] / local_small.shape[0], dry.shape[1] / local_small.shape[1])
    local = ndi.zoom(local_small, zoom, order=1, prefilter=False)[: dry.shape[0], : dry.shape[1]]

    normalized_wet = (wet.astype(np.float32) - offset - local) / max(slope, 0.05)
    normalized_wet = ndi.gaussian_filter(normalized_wet, 0.8)
    difference = normalized_wet - dry.astype(np.float32)
    stable_values = difference[fit_support]
    centre = float(np.median(stable_values)) if stable_values.size else 0.0
    sigma = (
        float(1.4826 * np.median(np.abs(stable_values - centre)) + 1.0)
        if stable_values.size
        else 1.0
    )
    return normalized_wet, difference, {
        "wet_from_dry_slope": float(slope),
        "wet_from_dry_offset": float(offset),
        "stable_rock_residual_centre": centre,
        "stable_rock_residual_sigma": sigma,
        "local_correction_min": float(np.min(local)),
        "local_correction_max": float(np.max(local)),
        "stable_rock_voxels": int(np.count_nonzero(fit_support)),
    }


def select_wet_override_components(
    candidate: np.ndarray,
    seed: np.ndarray,
    dry_pore: np.ndarray,
    params: InitialStateParameters = PARAMETERS,
) -> np.ndarray:
    components, count = ndi.label(candidate, structure=np.ones((3, 3), bool))
    if count == 0:
        return np.zeros(candidate.shape, bool)
    sizes = np.bincount(components.ravel(), minlength=count + 1)
    seed_sizes = np.bincount(components[seed].ravel(), minlength=count + 1)
    adjacency = ndi.binary_dilation(dry_pore, structure=np.ones((3, 3), bool), iterations=params.adjacency_pixels)
    touches = np.zeros(count + 1, bool)
    touches[np.unique(components[adjacency])] = True
    keep = (
        ((touches) & (sizes >= params.minimum_override_component_pixels))
        | (
            (sizes >= params.independent_override_component_pixels)
            & (seed_sizes >= params.independent_override_seed_pixels)
        )
    )
    keep[0] = False
    return keep[components]


def initial_state_plane(
    dry: np.ndarray,
    wet: np.ndarray,
    params: InitialStateParameters = PARAMETERS,
):
    core, dry_pore, dry_odds, dry_fit, exterior_threshold = dry_core_and_pore(dry, params)
    dry_rock = core & ~dry_pore
    stable_rock = dry_rock & (dry_odds < params.stable_rock_log_odds)
    stable_rock &= ~ndi.binary_dilation(dry_pore, structure=np.ones((3, 3), bool), iterations=2)
    # A chessboard distance is exactly equivalent to repeated erosion with a
    # 3x3 square, but is much faster for the 48-voxel dry-edge guard.
    safe = ndi.distance_transform_cdt(core, metric="chessboard") > params.core_edge_guard_pixels

    normalized_wet, difference, normalization = normalize_wet_against_dry(dry, wet, stable_rock)
    wet_fit = gmm2(normalized_wet[::6, ::6][core[::6, ::6]])
    wet_odds = component_log_odds(normalized_wet, wet_fit, high_is_positive=True)
    centre = normalization["stable_rock_residual_centre"]
    sigma = normalization["stable_rock_residual_sigma"]

    weak = (
        dry_rock
        & safe
        & (difference > centre + params.wet_override_weak_sigma * sigma)
        & (wet_odds > params.wet_absolute_weak_log_odds)
    )
    seed = (
        dry_rock
        & safe
        & (difference > centre + params.wet_override_seed_sigma * sigma)
        & (wet_odds > params.wet_absolute_seed_log_odds)
    )
    grown = hysteresis_components(weak, seed, params.minimum_override_component_pixels)
    wet_override = select_wet_override_components(grown, seed, dry_pore, params)
    final_pore = dry_pore | wet_override

    final = np.zeros(dry.shape, np.uint8)
    final[core] = 1
    final[final_pore] = 2
    provenance = np.zeros(dry.shape, np.uint8)
    provenance[core] = 1
    provenance[dry_pore] = 2
    provenance[wet_override] = 3

    report = {
        "parameters": asdict(params),
        "core_voxels": int(np.count_nonzero(core)),
        "dry_pore_voxels": int(np.count_nonzero(dry_pore)),
        "wet_override_voxels": int(np.count_nonzero(wet_override)),
        "final_pore_voxels": int(np.count_nonzero(final_pore)),
        "dry_pore_fraction": float(np.count_nonzero(dry_pore) / max(np.count_nonzero(core), 1)),
        "wet_override_fraction": float(np.count_nonzero(wet_override) / max(np.count_nonzero(core), 1)),
        "final_pore_fraction": float(np.count_nonzero(final_pore) / max(np.count_nonzero(core), 1)),
        "dry_core_exterior_threshold": exterior_threshold,
        "dry_fit": {key: value.tolist() if hasattr(value, "tolist") else value for key, value in dry_fit.items()},
        "normalized_wet_fit": {key: value.tolist() if hasattr(value, "tolist") else value for key, value in wet_fit.items()},
        **normalization,
    }
    return final, provenance, report


