"""Replay one fixed V8-closed series. See README.md for the input contract."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "2")
import numpy as np
import scipy
import full_series_ensemble as engine
from am_io_register_V8 import mmap_am

base = engine.base
from settings import STUDY as study


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_runtime():
    require(sys.maxsize > 2**32 and sys.version_info[:2] == (3, 12)
            and np.__version__ == "2.2.6" and scipy.__version__ == "1.14.1",
            "Use 64-bit Python 3.12 and the versions in requirements.txt")


def distinct_keys(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"Duplicate manifest key: {key}")
        result[key] = value
    return result


def check_encoding(meta, path):
    # The archived reader maps every ushort as <u2. Prove the encoding before
    # using it. A matching byte count alone cannot establish byte order.
    text = meta["header"]
    require(re.match(r"^#\s*(?:Avizo|AmiraMesh)\s+(?:3D\s+)?BINARY-LITTLE-ENDIAN\b",
                     text, flags=re.I), f"Expected BINARY-LITTLE-ENDIAN Avizo/AmiraMesh: {path}")
    require(re.search(r"(?m)^\s*Lattice\s*\{\s*(?:byte|ushort)\s+[^{}]+?\}\s*@1[ \t]*\r?$",
                      text), f"Expected an uncompressed lattice at @1: {path}")


def resolve(q, data, manifest):
    spec = study[q]
    if manifest:
        mapping = json.loads(manifest.read_text(encoding="utf-8-sig"),
                             object_pairs_hook=distinct_keys)
        require(isinstance(mapping, dict) and isinstance(mapping.get(q), dict),
                f"Missing or invalid manifest entry for {q}")
        paths = {k: (manifest.parent / v).resolve() for k, v in mapping[q].items()}
    else:
        paths = {k: (data / q / v).resolve() for k, v in spec["files"].items()}
        for index, time in enumerate(spec["times"], start=1):
            key = "reaction_" + time
            raw = data / q / f"{q}_{index}.raw"
            if not paths[key].exists() and raw.exists():
                paths[key] = raw.resolve()
    require(paths.keys() == spec["files"].keys(), "Expected dry, wet, core and the complete time series")
    require(len(set(paths.values())) == len(paths), "Duplicate input path")
    return paths


def check(q, paths):
    spec = study[q]
    for k, p in paths.items():
        print(k, p)
    raw_files = set()
    identities = set()
    for k, p in paths.items():
        require(p.is_file(), f"Missing file for {k}: {p}")
        st = p.stat()
        if st.st_ino:
            identity = (st.st_dev, st.st_ino)
            require(identity not in identities, f"Duplicate input file: {p}")
            identities.add(identity)
        if p.suffix.lower() == ".raw":
            require(k.startswith("reaction_"), "Only reactive scans may use RAW")
            require(st.st_size == 2 * np.prod(spec["shape"], dtype=np.int64), f"Wrong RAW length: {p}")
            raw_files.add(p)
        else:
            m = base.parse_am(p)
            check_encoding(m, p)
            require(list(m["shape"]) == spec["shape"] and
                    np.allclose(m["bbox"], spec["bbox"], atol=2e-12, rtol=0), f"Grid mismatch: {p}")
            require(np.dtype(m["dtype"]) == np.dtype("u1" if k == "core" else "<u2"), f"Wrong type: {p}")
    core, _ = mmap_am(paths["core"])
    try:
        require(all(np.max(plane) == 1 for plane in core),
                "Expected a binary sample mask with a nonempty core on every Z plane")
    finally:
        base.close_all([core])
    meta = base.parse_am(paths["wet"])

    def load(p):
        if p in raw_files:
            return np.memmap(p, mode="r", shape=meta["shape"], dtype="<u2"), meta
        return mmap_am(p)

    base.mmap_am = load
    return meta


def verify_labels(six_path, counts, meta):
    """Cross-check both files from disk and the count in the stage marker."""
    three_path = six_path.with_name(
        six_path.name.removesuffix(".six-phase.labels.am") + ".three-phase.labels.am")
    lookup = np.array([0, 1, 2, 3, 2, 3], dtype=np.uint8)
    actual = np.zeros(6, dtype=np.int64)
    arrays = []
    try:
        for path in (six_path, three_path):
            array, saved = mmap_am(path)
            arrays.append(array)
            check_encoding(saved, path)
            require(array.dtype == np.uint8 and array.shape == meta["shape"] and
                    np.allclose(saved["bbox"], meta["bbox"], rtol=0, atol=2e-12),
                    f"Output grid or type mismatch: {path}")
        for z, (six, three) in enumerate(zip(*arrays)):
            hist = np.bincount(six.ravel(), minlength=6)
            require(hist.size == 6, f"Six-phase code out of range at z={z}: {six_path}")
            require(np.array_equal(lookup[six], three),
                    f"Three-phase mapping mismatch at z={z}: {three_path}")
            actual += hist
        require(actual.tolist() == counts, f"Saved label counts disagree with marker: {six_path}")
    finally:
        base.close_all(arrays)


def calculate(spec, paths, rid, root, meta):
    name, times = spec["experiment"], spec["times"]
    engine.TIMES[name] = times
    engine.BATCH_CONFIGS[name] = SimpleNamespace(reaction=lambda t: paths["reaction_" + t])
    signature = base.source_signature(paths)
    code = hashlib.sha256()
    for p in sorted((HERE / "src").glob("*.py")) + [Path(__file__), HERE / "settings.py"]:
        code.update(p.read_bytes())
    args = (meta, signature, code.hexdigest())
    owners = {k: base.mmap_am(paths[k])[0] for k in ("dry", "wet", "core")}
    root.mkdir(parents=True, exist_ok=False)
    base.write_json(root / "run.json", dict(start_utc=base.now(), inputs=signature, software_sha256=args[-1],
        experiment=name, times=times, realization=rid, seed=base.BASE_SEEDS[name], shape_zyx=meta["shape"],
        spacing_xyz_m=meta["spacing_xyz_m"], roi="fixed core mask", connectivity="26 candidate, 6 final gas",
        six_labels=base.SIX, three_labels=base.THREE, python=sys.version, numpy=np.__version__, scipy=scipy.__version__))
    initial_path = engine.initial_stage(name, rid, root, owners, *args)
    initial = base.mmap_am(initial_path)[0]
    candidates = [engine.candidate_stage(name, t, rid, root, owners, initial, *args) for t in times]
    arrays = [base.mmap_am(p)[0] for p in candidates]
    entry_path = engine.entry_stage(name, root, initial, arrays, *args)
    base.close_all(arrays)
    entry = base.mmap_am(entry_path)[0]
    outputs = []
    with (root / "counts.csv").open("x", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["interval_h", "outside", "rock", "initial_CO2", "initial_brine", "new_CO2", "new_brine"])
        for i, tm in enumerate(times):
            p = engine.fluid_stage(name, tm, i, rid, root, owners, initial, entry, *args)
            outputs.append(p)
            counts = json.loads((p.parent / "COMPLETE.json").read_text(encoding="utf-8"))["six_phase_counts"]
            require(len(counts) == 6 and min(counts) >= 0 and sum(counts) == int(np.prod(meta["shape"])),
                    f"Invalid phase counts: {tm}")
            verify_labels(p, counts, meta)
            writer.writerow([tm, *counts])
    engine.audit_profiles(name, root, initial_path, outputs, meta)
    base.close_all([initial, entry, *owners.values()])
    require(signature == base.source_signature(paths), "Input changed during processing")
    base.write_json(root / "verified.json", dict(finished_utc=base.now(), phase_counts_checked=True,
        three_phase_mapping_checked=True, outputs=outputs, audit="QC_logs/full_series_audit.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "run"])
    parser.add_argument("sample", choices=study)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", type=Path)
    source.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--rid", type=int, choices=range(6), default=0)
    a = parser.parse_args()
    check_runtime()
    paths = resolve(a.sample, a.data, a.manifest)
    meta = check(a.sample, paths)
    print("Input headers, lengths and mask OK", a.sample, meta["shape"])
    if a.action == "run":
        require(a.output is not None, "Specify a new --output directory")
        dest = a.output.resolve()
        print("Output", dest)
        require(not dest.exists() and dest.parent.is_dir(), "Use a new directory under an existing parent")
        require(shutil.disk_usage(dest.parent).free >= 300 * 1024**3, "Allow 300 GiB free per run")
        calculate(study[a.sample], paths, a.rid, dest, meta)
        print("Validated", dest)


if __name__ == "__main__":
    main()

