from __future__ import annotations
import gc
import json
import sys
import time
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
STRUCTURE_26 = np.ones((3, 3, 3), np.uint8)
def boundary_pairs(previous: np.ndarray, current: np.ndarray) -> np.ndarray:
    packed = []
    height, width = previous.shape
    for dy in (-1, 0, 1):
        py0, py1 = max(0, -dy), min(height, height - dy)
        cy0, cy1 = max(0, dy), min(height, height + dy)
        for dx in (-1, 0, 1):
            px0, px1 = max(0, -dx), min(width, width - dx)
            cx0, cx1 = max(0, dx), min(width, width + dx)
            left = previous[py0:py1, px0:px1]
            right = current[cy0:cy1, cx0:cx1]
            valid = (left > 0) & (right > 0)
            if np.any(valid):
                a = left[valid].astype(np.uint64, copy=False)
                b = right[valid].astype(np.uint64, copy=False)
                packed.append((a << np.uint64(32)) | b)
    if not packed:
        return np.empty((0, 2), np.int32)
    keys = np.unique(np.concatenate(packed))
    return np.column_stack(((keys >> np.uint64(32)).astype(np.int32), keys.astype(np.uint32).view(np.int32)))


def union_all(total: int, blocks: list[np.ndarray]) -> np.ndarray:
    parent = np.arange(total + 1, dtype=np.int32)

    def find(value: int) -> int:
        root = value
        while int(parent[root]) != root:
            root = int(parent[root])
        while value != root:
            next_value = int(parent[value])
            parent[value] = root
            value = next_value
        return root

    for pairs in blocks:
        for left, right in pairs:
            a, b = find(int(left)), find(int(right))
            if a != b:
                if a < b:
                    parent[b] = a
                else:
                    parent[a] = b
    while True:
        compressed = parent[parent]
        if np.array_equal(compressed, parent):
            return parent
        parent = compressed


def filter_components_inplace(
    labels: np.memmap,
    values: tuple[int, ...],
    replacement: dict[int, int],
    min_voxels: int,
    min_z_span: int,
    min_max_slice_area: int,
    audit_path: Path,
    block_z: int = 32,
) -> dict:
    shape = labels.shape
    sizes_parts = []
    zmin_parts = []
    zmax_parts = []
    slice_ids = []
    slice_counts = []
    pairs = []
    offsets = []
    counts = []
    previous = None
    offset = 0
    started = time.time()
    for start in range(0, shape[0], block_z):
        end = min(shape[0], start + block_z)
        local, count = ndi.label(np.isin(np.asarray(labels[start:end]), values), structure=STRUCTURE_26, output=np.int32)
        sizes = np.zeros(count + 1, np.int64)
        zmin = np.full(count + 1, shape[0], np.int32)
        zmax = np.full(count + 1, -1, np.int32)
        for local_z in range(end - start):
            area = np.bincount(local[local_z].ravel(), minlength=count + 1).astype(np.int64)
            area[0] = 0
            ids = np.flatnonzero(area)
            sizes += area
            zmin[ids] = np.minimum(zmin[ids], start + local_z)
            zmax[ids] = np.maximum(zmax[ids], start + local_z)
            slice_ids.append((ids + offset).astype(np.int32, copy=False))
            slice_counts.append(area[ids])
        offsets.append(offset)
        counts.append(count)
        if count:
            np.add(local, offset, out=local, where=local > 0)
        if previous is not None:
            pairs.append(boundary_pairs(previous, local[0]))
        previous = np.array(local[-1], copy=True)
        sizes_parts.append(sizes[1:]); zmin_parts.append(zmin[1:]); zmax_parts.append(zmax[1:])
        offset += count
        if end % 128 == 0 or end == shape[0]:
            print("V8_COMPONENT_SCAN", values, end, "/", shape[0], flush=True)
    parent = union_all(offset, pairs)
    sizes_local = np.concatenate((np.zeros(1, np.int64), *sizes_parts))
    zmin_local = np.concatenate((np.full(1, shape[0], np.int32), *zmin_parts))
    zmax_local = np.concatenate((np.full(1, -1, np.int32), *zmax_parts))
    root_sizes = np.bincount(parent, weights=sizes_local, minlength=offset + 1).astype(np.int64)
    root_zmin = np.full(offset + 1, shape[0], np.int32)
    root_zmax = np.full(offset + 1, -1, np.int32)
    np.minimum.at(root_zmin, parent, zmin_local)
    np.maximum.at(root_zmax, parent, zmax_local)
    root_area = np.zeros(offset + 1, np.int64)
    for ids, area in zip(slice_ids, slice_counts):
        if ids.size:
            roots, inverse = np.unique(parent[ids], return_inverse=True)
            total = np.bincount(inverse, weights=area, minlength=roots.size).astype(np.int64)
            root_area[roots] = np.maximum(root_area[roots], total)
    span = root_zmax - root_zmin + 1
    keep_root = (root_sizes >= min_voxels) & (span >= min_z_span) & (root_area >= min_max_slice_area)
    keep_root[0] = False
    roots = np.flatnonzero((np.arange(offset + 1) == parent) & (root_sizes > 0))
    removed = roots[~keep_root[roots]]
    changed = {str(value): 0 for value in values}
    for block_index, start in enumerate(range(0, shape[0], block_z)):
        end = min(shape[0], start + block_z)
        block = np.asarray(labels[start:end])
        local, count = ndi.label(np.isin(block, values), structure=STRUCTURE_26, output=np.int32)
        if count != counts[block_index]:
            raise RuntimeError("Non-deterministic component labelling")
        if count:
            np.add(local, offsets[block_index], out=local, where=local > 0)
        keep = keep_root[parent[local]]
        for value in values:
            bad = (block == value) & ~keep
            amount = int(np.count_nonzero(bad))
            if amount:
                block[bad] = replacement[value]
            changed[str(value)] += amount
        labels[start:end] = block
        if end % 128 == 0 or end == shape[0]:
            labels.flush(); print("V8_COMPONENT_APPLY", values, end, "/", shape[0], flush=True)
    labels.flush(); gc.collect()
    report = {
        "values": list(values), "connectivity": 26,
        "min_voxels": min_voxels, "min_z_span": min_z_span,
        "min_max_slice_area": min_max_slice_area,
        "components_before": int(roots.size),
        "components_removed": int(removed.size),
        "voxels_removed": int(root_sizes[removed].sum()),
        "removed_by_source_label": changed,
        "replacement": {str(k): v for k, v in replacement.items()},
        "elapsed_minutes": (time.time() - started) / 60.0,
    }
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


