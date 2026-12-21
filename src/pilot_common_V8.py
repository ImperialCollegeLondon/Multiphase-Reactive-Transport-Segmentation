from __future__ import annotations
import math
import sys
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
def multiotsu_three(values: np.ndarray, bins: int = 384) -> tuple[float, float]:
    values = np.asarray(values, np.float64).ravel()
    lo, hi = np.percentile(values, (0.05, 99.95))
    hist, edges = np.histogram(np.clip(values, lo, hi), bins=bins, range=(lo, hi))
    probability = hist.astype(np.float64) / max(hist.sum(), 1)
    centres = (edges[:-1] + edges[1:]) * 0.5
    omega = np.cumsum(probability)
    mu = np.cumsum(probability * centres)
    total = mu[-1]
    best = (-np.inf, 1, 2)
    for first in range(1, bins - 2):
        w0 = omega[first]
        if w0 <= 1e-9:
            continue
        w1 = omega[first + 1:-1] - w0
        w2 = 1.0 - omega[first + 1:-1]
        valid = (w1 > 1e-9) & (w2 > 1e-9)
        m0 = mu[first] / w0
        m1 = (mu[first + 1:-1] - mu[first]) / np.maximum(w1, 1e-30)
        m2 = (total - mu[first + 1:-1]) / np.maximum(w2, 1e-30)
        score = w0 * (m0 - total) ** 2 + w1 * (m1 - total) ** 2 + w2 * (m2 - total) ** 2
        score[~valid] = -np.inf
        offset = int(np.argmax(score))
        if score[offset] > best[0]:
            best = (float(score[offset]), first, first + 1 + offset)
    return float(edges[best[1] + 1]), float(edges[best[2] + 1])


def gmm2(values: np.ndarray) -> dict:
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
    mu = np.percentile(values, (20, 80)).astype(float)
    sigma = np.full(2, max(values.std() / 2.0, 1.0))
    weight = np.array((0.35, 0.65), float)
    for _ in range(100):
        logp = np.column_stack([
            np.log(weight[k] + 1e-12) - np.log(sigma[k]) - 0.5 * ((values - mu[k]) / sigma[k]) ** 2
            for k in range(2)
        ])
        logp -= logp.max(axis=1, keepdims=True)
        probability = np.exp(logp)
        probability /= probability.sum(axis=1, keepdims=True)
        count = probability.sum(axis=0)
        new_mu = (probability * values[:, None]).sum(axis=0) / count
        new_sigma = np.sqrt((probability * (values[:, None] - new_mu) ** 2).sum(axis=0) / count).clip(1.0, None)
        new_weight = count / values.size
        if np.max(np.abs(new_mu - mu)) < 0.01:
            mu, sigma, weight = new_mu, new_sigma, new_weight
            break
        mu, sigma, weight = new_mu, new_sigma, new_weight
    order = np.argsort(mu)
    mu, sigma, weight = mu[order], sigma[order], weight[order]
    separation = (mu[1] - mu[0]) / max(math.sqrt(0.5 * (sigma[0] ** 2 + sigma[1] ** 2)), 1.0)
    return {"means": mu, "stds": sigma, "weights": weight, "separation": float(separation)}


def component_log_odds(values: np.ndarray, fit: dict, high_is_positive: bool) -> np.ndarray:
    values = np.asarray(values, np.float32)
    mu, sigma, weight = fit["means"], fit["stds"], fit["weights"]
    low = np.log(weight[0] + 1e-12) - np.log(sigma[0]) - 0.5 * ((values - mu[0]) / sigma[0]) ** 2
    high = np.log(weight[1] + 1e-12) - np.log(sigma[1]) - 0.5 * ((values - mu[1]) / sigma[1]) ** 2
    result = high - low
    return result if high_is_positive else -result


def specimen_core(wet: np.ndarray) -> tuple[np.ndarray, float]:
    sampled = np.asarray(wet[::3, ::3], np.float32)
    first, _ = multiotsu_three(sampled)
    raw = np.asarray(wet) > first
    raw = ndi.binary_closing(raw, structure=np.ones((5, 5), bool), iterations=2)
    labelled, count = ndi.label(raw, structure=np.ones((3, 3), bool))
    if count == 0:
        raise RuntimeError("No specimen component")
    sizes = np.bincount(labelled.ravel())
    sizes[0] = 0
    core = labelled == int(np.argmax(sizes))
    core = ndi.binary_fill_holes(core)
    core = ndi.binary_closing(core, structure=np.ones((5, 5), bool), iterations=1)
    return core, first


def specimen_core_threshold(wet: np.ndarray, threshold: float) -> np.ndarray:
    raw = np.asarray(wet) > threshold
    raw = ndi.binary_closing(raw, structure=np.ones((5, 5), bool), iterations=2)
    labelled, count = ndi.label(raw, structure=np.ones((3, 3), bool))
    if count == 0:
        return np.zeros(wet.shape, bool)
    sizes = np.bincount(labelled.ravel())
    sizes[0] = 0
    core = labelled == int(np.argmax(sizes))
    core = ndi.binary_fill_holes(core)
    return ndi.binary_closing(core, structure=np.ones((5, 5), bool), iterations=1)


def make_label_header(title: str, reference: dict, materials: list[tuple[str, int, str]], maximum: int) -> bytes:
    nx, ny, nz = reference["dims"]
    lines = [
        "# Avizo BINARY-LITTLE-ENDIAN 3.0",
        f"# {title}",
        "# V8 raw-grayscale independent segmentation; historical labels not used",
        "",
        f"define Lattice {nx} {ny} {nz}",
        "",
        "Parameters {",
        "    Materials {",
    ]
    for name, identifier, color in materials:
        lines.append(f"        {name} {{ Id {identifier}, Color {color} }}")
    lines += [
        "    }",
        '    Units { Coordinates "m" }',
        f'    Content "{nx}x{ny}x{nz} byte, uniform coordinates",',
        f"    DataWindow 0 {maximum},",
        "    BoundingBox " + " ".join(f"{value:.16g}" for value in reference["bbox"]) + ",",
        '    CoordType "uniform"',
        "}",
        "",
        "Lattice { byte Labels } @1",
        "",
        "# Data section follows",
        "@1",
        "",
    ]
    return "\n".join(lines).encode("ascii")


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


