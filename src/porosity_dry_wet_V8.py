from __future__ import annotations
import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from am_io_register_V8 import mmap_am
from components_exact_V8 import union_all
STRUCTURE_6 = ndi.generate_binary_structure(3, 1)
BLOCK_Z = 64
MIN_COMPONENT_VOXELS = 10_000
MIN_FACE_CONTACT = 64
SMOOTH_MM = 0.45
def boundary_pairs(previous: np.ndarray, current: np.ndarray) -> np.ndarray:
    valid = (previous > 0) & (current > 0)
    if not np.any(valid):
        return np.empty((0, 2), np.int32)
    left = previous[valid].astype(np.uint64, copy=False)
    right = current[valid].astype(np.uint64, copy=False)
    packed = np.unique((left << np.uint64(32)) | right)
    return np.column_stack(((packed >> np.uint64(32)).astype(np.int32), packed.astype(np.uint32).view(np.int32)))


def opened_mask(labels: np.ndarray, path: Path, validity: np.ndarray | None = None) -> np.memmap:
    path.parent.mkdir(parents=True, exist_ok=True)
    complete_marker = path.with_name(path.name + ".complete")
    if path.exists():
        expected = int(np.prod(labels.shape, dtype=np.int64))
        if complete_marker.is_file() and path.stat().st_size == expected:
            return np.memmap(path, np.uint8, "r+", shape=labels.shape)
        raise RuntimeError(f"Refusing incomplete/unverified V8 porosity work mask: {path}")
    with path.open("wb") as handle:
        handle.truncate(int(np.prod(labels.shape, dtype=np.int64)))
    output = np.memmap(path, np.uint8, "r+", shape=labels.shape)
    for start in range(0, labels.shape[0], BLOCK_Z):
        end = min(labels.shape[0], start + BLOCK_Z)
        halo0, halo1 = max(0, start - 2), min(labels.shape[0], end + 2)
        pore = np.asarray(labels[halo0:halo1]) == 2
        if validity is not None:
            pore &= np.asarray(validity[halo0:halo1]) > 0
        opened = ndi.binary_dilation(
            ndi.binary_erosion(pore, structure=STRUCTURE_6, border_value=0),
            structure=STRUCTURE_6, border_value=0,
        )
        offset = start - halo0
        output[start:end] = opened[offset:offset + end - start]
        if end % 256 == 0 or end == labels.shape[0]:
            output.flush(); print("V8_POROSITY_OPEN", end, "/", labels.shape[0], flush=True)
    output.flush()
    complete_marker.write_text("complete\n", encoding="ascii")
    return output


def component_lookup(
    opened: np.memmap,
    connectivity_mode: str = "both_z",
    domain_labels: np.ndarray | None = None,
    validity: np.ndarray | None = None,
) -> tuple[np.ndarray, list[int], list[int], dict]:
    sizes_parts = []; face0_parts = []; face1_parts = []; side_parts = []; pairs = []; offsets = []; counts = []
    previous = None; offset = 0
    for start in range(0, opened.shape[0], BLOCK_Z):
        end = min(opened.shape[0], start + BLOCK_Z)
        local, count = ndi.label(np.asarray(opened[start:end], bool), structure=STRUCTURE_6, output=np.int32)
        sizes = np.bincount(local.ravel(), minlength=count + 1).astype(np.int64); sizes[0] = 0
        face0 = np.zeros(count + 1, np.int64); face1 = np.zeros(count + 1, np.int64)
        side = np.zeros(count + 1, np.int64)
        if start == 0:
            face0 = np.bincount(local[0].ravel(), minlength=count + 1).astype(np.int64); face0[0] = 0
        if end == opened.shape[0]:
            face1 = np.bincount(local[-1].ravel(), minlength=count + 1).astype(np.int64); face1[0] = 0
        if connectivity_mode == "any_surface":
            if domain_labels is None:
                raise ValueError("domain_labels are required for any_surface connectivity")
            domain = np.asarray(domain_labels[start:end]) > 0
            if validity is not None:
                domain &= np.asarray(validity[start:end]) > 0
            # True cylindrical specimen side surface: the within-plane core
            # boundary, rather than the rectangular array border around it.
            structure_xy = np.zeros((3, 3, 3), dtype=bool)
            structure_xy[1] = ndi.generate_binary_structure(2, 1)
            lateral_surface = domain & ~ndi.binary_erosion(domain, structure=structure_xy, border_value=0)
            side += np.bincount(local[lateral_surface].ravel(), minlength=count + 1).astype(np.int64)
        side[0] = 0
        offsets.append(offset); counts.append(count)
        if count:
            np.add(local, offset, out=local, where=local > 0)
        if previous is not None:
            pairs.append(boundary_pairs(previous, local[0]))
        previous = np.array(local[-1], copy=True)
        sizes_parts.append(sizes[1:]); face0_parts.append(face0[1:]); face1_parts.append(face1[1:]); side_parts.append(side[1:])
        offset += count
        if end % 256 == 0 or end == opened.shape[0]:
            print("V8_POROSITY_COMPONENT", end, "/", opened.shape[0], "local", count, "global", offset, flush=True)
    parent = union_all(offset, pairs)
    sizes = np.concatenate((np.zeros(1, np.int64), *sizes_parts))
    face0 = np.concatenate((np.zeros(1, np.int64), *face0_parts))
    face1 = np.concatenate((np.zeros(1, np.int64), *face1_parts))
    side = np.concatenate((np.zeros(1, np.int64), *side_parts))
    root_sizes = np.bincount(parent, weights=sizes, minlength=offset + 1).astype(np.int64)
    root_face0 = np.bincount(parent, weights=face0, minlength=offset + 1).astype(np.int64)
    root_face1 = np.bincount(parent, weights=face1, minlength=offset + 1).astype(np.int64)
    root_side = np.bincount(parent, weights=side, minlength=offset + 1).astype(np.int64)
    if connectivity_mode == "both_z":
        face_keep = (root_face0 >= MIN_FACE_CONTACT) & (root_face1 >= MIN_FACE_CONTACT)
    elif connectivity_mode == "either_z":
        face_keep = (root_face0 >= MIN_FACE_CONTACT) | (root_face1 >= MIN_FACE_CONTACT)
    elif connectivity_mode == "any_surface":
        face_keep = (root_face0 >= MIN_FACE_CONTACT) | (root_face1 >= MIN_FACE_CONTACT) | (root_side >= MIN_FACE_CONTACT)
    else:
        raise ValueError(f"Unknown connectivity mode: {connectivity_mode}")
    keep = (root_sizes >= MIN_COMPONENT_VOXELS) & face_keep
    keep[0] = False
    roots = np.flatnonzero((np.arange(offset + 1) == parent) & (root_sizes > 0))
    metrics = {
        "components": int(roots.size), "strict_components": int(np.count_nonzero(keep[roots])),
        "largest_component_voxels": int(root_sizes[roots].max(initial=0)),
        "strict_component_voxels": int(root_sizes[keep].sum()),
        "connectivity_mode": connectivity_mode,
    }
    return keep[parent], offsets, counts, metrics


def smooth(values: np.ndarray, voxel_um: float) -> np.ndarray:
    window = max(3, int(round(SMOOTH_MM * 1000.0 / voxel_um)))
    if window % 2 == 0:
        window += 1
    pad = window // 2
    return np.convolve(np.pad(values, pad, mode="reflect"), np.full(window, 1.0 / window), mode="valid")


def scan(
    label_path: Path,
    work_path: Path,
    *,
    validity_path: Path | None = None,
    z_start: int = 0,
    z_stop: int | None = None,
    connectivity_mode: str = "both_z",
) -> tuple[dict, dict]:
    label_owner, meta = mmap_am(label_path)
    if z_stop is None:
        z_stop = label_owner.shape[0]
    if not (0 <= z_start < z_stop <= label_owner.shape[0]):
        raise ValueError(f"Invalid Z range [{z_start}, {z_stop}) for {label_owner.shape}")
    labels = label_owner[z_start:z_stop]
    validity_owner = None
    validity = None
    if validity_path is not None:
        validity_owner, validity_meta = mmap_am(validity_path)
        if validity_owner.shape != label_owner.shape:
            raise RuntimeError("Validity/label shape mismatch")
        validity = validity_owner[z_start:z_stop]
    opened = opened_mask(labels, work_path, validity)
    lookup, offsets, counts, component_metrics = component_lookup(
        opened,
        connectivity_mode,
        domain_labels=labels,
        validity=validity,
    )
    core = np.zeros(labels.shape[0], np.int64)
    raw = np.zeros_like(core); strict = np.zeros_like(core); opened_count = np.zeros_like(core)
    for block_index, start in enumerate(range(0, labels.shape[0], BLOCK_Z)):
        end = min(labels.shape[0], start + BLOCK_Z)
        block = np.asarray(labels[start:end])
        valid = np.ones(block.shape, dtype=bool) if validity is None else np.asarray(validity[start:end]) > 0
        component, count = ndi.label(np.asarray(opened[start:end], bool), structure=STRUCTURE_6, output=np.int32)
        if count != counts[block_index]:
            raise RuntimeError("Non-deterministic strict component labelling")
        if count:
            np.add(component, offsets[block_index], out=component, where=component > 0)
        retained = lookup[component]
        core[start:end] = np.count_nonzero((block > 0) & valid, axis=(1, 2))
        raw[start:end] = np.count_nonzero((block == 2) & valid, axis=(1, 2))
        opened_count[start:end] = np.count_nonzero(np.asarray(opened[start:end]), axis=(1, 2))
        strict[start:end] = np.count_nonzero(retained, axis=(1, 2))
        if end % 256 == 0 or end == labels.shape[0]:
            print("V8_POROSITY_APPLY", end, "/", labels.shape[0], flush=True)
    voxel_um = float(meta["spacing_xyz_m"][2] * 1e6)
    with np.errstate(divide="ignore", invalid="ignore"):
        raw_porosity = np.divide(raw, core, out=np.full(core.shape, np.nan, float), where=core > 0)
        strict_porosity = np.divide(strict, core, out=np.full(core.shape, np.nan, float), where=core > 0)
    arrays = {
        "z_index": np.arange(z_start, z_stop),
        "length_mm": np.arange(labels.shape[0]) * voxel_um / 1000.0,
        "core_voxels": core, "raw_pore_voxels": raw,
        "opened_pore_voxels": opened_count, "strict_connected_pore_voxels": strict,
        "raw_porosity": raw_porosity, "strict_connected_porosity": strict_porosity,
        "strict_connected_porosity_smoothed": smooth(strict_porosity, voxel_um),
    }
    summary = {
        "source": str(label_path), "voxel_size_um_xyz": (meta["spacing_xyz_m"] * 1e6).tolist(),
        "validity_source": str(validity_path) if validity_path is not None else None,
        "source_z_range_start_inclusive": z_start,
        "source_z_range_stop_exclusive": z_stop,
        "raw_porosity": float(raw.sum() / core.sum()),
        "strict_connected_porosity": float(strict.sum() / core.sum()),
        "strict_fraction_of_raw_pore": float(strict.sum() / max(raw.sum(), 1)),
        "definition": (
            "one-voxel 3-D 6-neighbour opening; 6-connected component >=10000 voxels and >=64 voxel contact "
            + (
                "on both Z end faces" if connectivity_mode == "both_z"
                else "on at least one Z end face" if connectivity_mode == "either_z"
                else "on the true specimen-core lateral surface or at least one Z end face"
            )
        ),
        **component_metrics,
    }
    opened._mmap.close(); label_owner._mmap.close()
    if validity_owner is not None:
        validity_owner._mmap.close()
    os.remove(work_path)
    marker = work_path.with_name(work_path.name + ".complete")
    if marker.exists():
        marker.unlink()
    return summary, arrays


