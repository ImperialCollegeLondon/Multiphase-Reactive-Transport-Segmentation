from collections import deque
from pathlib import Path
import time
import numpy as np
from scipy import ndimage as ndi
from am_io_register_V8 import mmap_am, parse_am, allocate_partial, finalize
from pilot_common_V8 import make_label_header, specimen_core

BY_THIRD_NAME = {}
THIRD_CROP_SHAPE_ZYX = (1923, 1328, 1328)
REVISION = "V8-common-dry-wet-core-z5-erode8-r1"
EROSION_XY_VOXELS = 8
Z_MAJORITY_DEPTH = 5
OUTPUT_DIRNAME = "common_core_mask_V8"

CORE_MATERIALS = [
    ("Exterior", 0, "0 0 0"),
    ("CommonCore", 1, "0.15 0.95 0.3"),
]
def largest_filled(mask: np.ndarray) -> np.ndarray:
    labelled, count = ndi.label(mask, structure=np.ones((3, 3), bool))
    if count == 0:
        return np.zeros(mask.shape, bool)
    sizes = np.bincount(labelled.ravel(), minlength=count + 1)
    sizes[0] = 0
    result = labelled == int(np.argmax(sizes))
    return ndi.binary_fill_holes(result)


def build_preerosion(name: str, destination: Path) -> dict:
    cfg = BY_THIRD_NAME[name]
    dry, dry_meta = mmap_am(cfg.dry_crop)
    wet, wet_meta = mmap_am(cfg.wet_crop)
    if dry.shape != THIRD_CROP_SHAPE_ZYX or wet.shape != THIRD_CROP_SHAPE_ZYX:
        raise RuntimeError(f"{name}: wrong dry/wet grid")
    if not np.allclose(dry_meta["bbox"], wet_meta["bbox"], atol=1e-12, rtol=0):
        raise RuntimeError(f"{name}: dry/wet BoundingBox mismatch")
    header = make_label_header(
        f"{name} dry-wet consensus core before z smoothing and XY erosion V8",
        wet_meta,
        CORE_MATERIALS,
        1,
    )
    pre = allocate_partial(destination, header, dry.shape, np.uint8)
    dry_count = wet_count = consensus_count = 0
    started = time.time()
    for z in range(dry.shape[0]):
        dry_core, _ = specimen_core(np.asarray(dry[z]))
        wet_core, _ = specimen_core(np.asarray(wet[z]))
        consensus = largest_filled(dry_core & wet_core)
        pre[z] = consensus
        dry_count += int(dry_core.sum())
        wet_count += int(wet_core.sum())
        consensus_count += int(consensus.sum())
        if (z + 1) % 64 == 0 or z + 1 == dry.shape[0]:
            pre.flush()
            print("V8_COMMON_CORE_PRE", name, z + 1, "/", dry.shape[0], flush=True)
    finalize(destination, pre)
    dry._mmap.close()
    wet._mmap.close()
    return {
        "dry_core_voxels": dry_count,
        "wet_core_voxels": wet_count,
        "consensus_preerosion_voxels": consensus_count,
        "elapsed_minutes": (time.time() - started) / 60.0,
    }


def build_final_mask(name: str, pre_path: Path, destination: Path) -> dict:
    cfg = BY_THIRD_NAME[name]
    pre, pre_meta = mmap_am(pre_path)
    wet_meta = parse_am(cfg.wet_crop)
    header = make_label_header(
        f"{name} fixed dry-wet common core z5 smoothed XY eroded 8 voxels V8",
        wet_meta,
        CORE_MATERIALS,
        1,
    )
    final = allocate_partial(destination, header, pre.shape, np.uint8)
    radius = Z_MAJORITY_DEPTH // 2
    queue: deque[np.ndarray] = deque()
    first = np.asarray(pre[0], dtype=np.uint8)
    for _ in range(radius):
        queue.append(first)
    for z in range(radius + 1):
        queue.append(np.asarray(pre[z], dtype=np.uint8))
    running = np.sum(np.stack(tuple(queue), axis=0), axis=0, dtype=np.uint8)
    core_voxels = 0
    area_min = None
    area_max = 0
    started = time.time()
    structure = np.ones((3, 3), bool)
    for z in range(pre.shape[0]):
        smoothed = running >= 3
        eroded = ndi.binary_erosion(
            smoothed,
            structure=structure,
            iterations=EROSION_XY_VOXELS,
            border_value=0,
        )
        eroded = largest_filled(eroded)
        final[z] = eroded
        area = int(eroded.sum())
        core_voxels += area
        area_min = area if area_min is None else min(area_min, area)
        area_max = max(area_max, area)
        if z + 1 < pre.shape[0]:
            outgoing = queue.popleft()
            incoming_index = min(z + radius + 1, pre.shape[0] - 1)
            incoming = np.asarray(pre[incoming_index], dtype=np.uint8)
            queue.append(incoming)
            running = running - outgoing + incoming
        if (z + 1) % 128 == 0 or z + 1 == pre.shape[0]:
            final.flush()
            print("V8_COMMON_CORE_FINAL", name, z + 1, "/", pre.shape[0], flush=True)
    finalize(destination, final)
    pre._mmap.close()
    return {
        "core_voxels": core_voxels,
        "area_min_voxels": int(area_min or 0),
        "area_max_voxels": area_max,
        "elapsed_minutes": (time.time() - started) / 60.0,
    }

