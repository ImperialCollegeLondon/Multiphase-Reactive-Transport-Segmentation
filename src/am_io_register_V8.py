from __future__ import annotations
import os
import re
from pathlib import Path
import numpy as np
PAYLOAD_PATTERN = re.compile(br"(?:\r?\n)@1(?:\r?\n)")
def parse_am(path: Path, maximum_header_bytes: int = 16 * 1024 * 1024) -> dict:
    """Parse uncompressed uniform Avizo byte/ushort lattices with long headers."""
    if not path.is_file():
        raise FileNotFoundError(path)
    data = bytearray()
    with path.open("rb") as handle:
        while len(data) < maximum_header_bytes:
            block = handle.read(min(1024 * 1024, maximum_header_bytes - len(data)))
            if not block:
                break
            data.extend(block)
            matches = list(PAYLOAD_PATTERN.finditer(data))
            if matches:
                # Avizo history may contain an earlier textual @1.  A valid
                # uncompressed file is confirmed below by exact payload size.
                for match in reversed(matches):
                    offset = match.end()
                    text = bytes(data[:offset]).decode("latin1", "replace")
                    dims_match = re.search(
                        r"define\s+Lattice\s+(\d+)\s+(\d+)\s+(\d+)", text
                    )
                    kind_match = re.search(r"Lattice\s*\{\s*(byte|ushort)\s+", text)
                    if not dims_match or not kind_match:
                        continue
                    dims = tuple(map(int, dims_match.groups()))
                    dtype = np.dtype("u1") if kind_match.group(1) == "byte" else np.dtype("<u2")
                    expected = offset + int(np.prod(dims, dtype=np.int64)) * dtype.itemsize
                    extra = path.stat().st_size - expected
                    if 0 <= extra <= 16:
                        bbox_match = re.search(
                            r"BoundingBox\s+" + r"\s+".join([r"([-+0-9.eE]+)"] * 6),
                            text,
                        )
                        if not bbox_match:
                            raise RuntimeError(f"No numeric BoundingBox: {path}")
                        bbox = tuple(map(float, bbox_match.groups()))
                        if extra:
                            with path.open("rb") as verify:
                                verify.seek(expected)
                                suffix = verify.read()
                            if suffix.strip(b"\x00\r\n\t "):
                                raise RuntimeError(f"Unexpected AM suffix: {path}")
                        spacing = np.asarray(
                            [
                                (bbox[1] - bbox[0]) / (dims[0] - 1),
                                (bbox[3] - bbox[2]) / (dims[1] - 1),
                                (bbox[5] - bbox[4]) / (dims[2] - 1),
                            ],
                            dtype=np.float64,
                        )
                        return {
                            "path": str(path),
                            "offset": offset,
                            "dims": dims,
                            "shape": (dims[2], dims[1], dims[0]),
                            "dtype": dtype,
                            "bbox": bbox,
                            "spacing_xyz_m": spacing,
                            "expected_size": expected,
                            "actual_size": path.stat().st_size,
                            "trailing_bytes": extra,
                            "header": text,
                        }
    raise RuntimeError(f"No valid uncompressed AM payload marker within header limit: {path}")


def mmap_am(path: Path, mode: str = "r") -> tuple[np.memmap, dict]:
    meta = parse_am(path)
    array = np.memmap(
        path, mode=mode, dtype=meta["dtype"], offset=meta["offset"], shape=meta["shape"]
    )
    return array, meta


def allocate_partial(path: Path, header: bytes, shape: tuple[int, ...], dtype: np.dtype) -> np.memmap:
    partial = Path(str(path) + ".partial")
    if path.exists() or partial.exists():
        raise RuntimeError(f"Refusing to overwrite V8 output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    nbytes = int(np.prod(shape, dtype=np.int64)) * np.dtype(dtype).itemsize
    with partial.open("wb") as handle:
        handle.write(header)
        handle.truncate(len(header) + nbytes)
    return np.memmap(partial, mode="r+", dtype=dtype, offset=len(header), shape=shape)


def finalize(path: Path, array: np.memmap) -> None:
    array.flush()
    array._mmap.close()
    del array
    os.replace(Path(str(path) + ".partial"), path)


