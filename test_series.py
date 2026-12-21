"""Exercise the production stages on small, deterministic synthetic volumes."""
import csv
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import run
import build_mask

np = run.np
base = run.base
engine = run.engine


def write_am(path, volume, box, encoding="BINARY-LITTLE-ENDIAN", codec=""):
    nz, ny, nx = volume.shape
    kind = "byte" if volume.dtype.itemsize == 1 else "ushort"
    header = (f"# Avizo {encoding} 3.0\n"
              f"define Lattice {nx} {ny} {nz}\n"
              "Parameters {\n    BoundingBox " + " ".join(map(str, box)) +
              ',\n    CoordType "uniform"\n}\n'
              f"Lattice {{ {kind} Data }} @1{codec}\n\n# Data section follows\n@1\n")
    path.write_bytes(header.encode("ascii") + volume.tobytes())


def read_volume(path):
    data, _ = run.mmap_am(path)
    try:
        return data.copy()
    finally:
        base.close_all([data])


def specimen(parent):
    # Two pores and two sites of dissolution within a cylinder of textured rock.
    # Sites are much wider than the production filters and extend through Z.
    shape = (6, 224, 224)
    box = [0., 0.00223, 0., 0.00223, 0., 0.00005]
    rng = np.random.default_rng(9324)
    _, y, x = np.indices(shape)
    def disk(cy, cx, radius):
        return (y-cy)**2 + (x-cx)**2 < radius**2
    core = disk(112, 112, 100)
    gas, brine = disk(78, 76, 26), disk(78, 148, 26)
    new_gas, new_brine = disk(150, 76, 17), disk(150, 148, 17)
    def noise(scale):
        return rng.integers(-scale, scale + 1, size=shape)
    dry = np.where(core, 30000, 500) + noise(380)
    dry[gas | brine] -= 20000
    wet = dry + noise(50)
    wet[gas | brine] += 33000
    first = wet + noise(45)
    first[gas] -= 34000
    last = first + noise(30)
    last[new_gas] -= 21000
    last[new_brine] += 13000
    times = ["0-1h", "1-2h"]
    files = {k: run.study["Q2"]["files"][k] for k in
             ["dry", "wet", "core", "reaction_0-1h", "reaction_1-2h"]}
    sample = parent / "Q2"
    sample.mkdir()
    for key, image in [("dry", dry), ("wet", wet), ("reaction_0-1h", first)]:
        write_am(sample / files[key], image.astype("<u2"), box)
    (sample / "Q2_2.raw").write_bytes(last.astype("<u2").tobytes())
    return dict(run.study["Q2"], shape=list(shape), bbox=box, files=files, times=times)


class Series(unittest.TestCase):
    def test_mask_and_temporal_workflow(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root = Path(tmp)
            spec = specimen(root)
            source = root / "Q2"
            paths = {k: source / v for k, v in spec["files"].items()}
            with (patch.dict(run.study, Q2=spec),
                  patch.object(build_mask.mask, "THIRD_CROP_SHAPE_ZYX", tuple(spec["shape"])),
                  patch.dict(build_mask.mask.BY_THIRD_NAME),
                  patch.dict(engine.TIMES), patch.dict(engine.BATCH_CONFIGS),
                  patch.object(base, "mmap_am", base.mmap_am)):
                maskdir = root / "built"
                # Only the full-size mask needs the 8 GiB production allowance.
                with patch.object(run.shutil, "disk_usage",
                                  return_value=run.SimpleNamespace(free=9 * 1024**3)):
                    build_mask.build("Q2", paths["dry"], paths["wet"], maskdir)
                paths["core"].write_bytes((maskdir / paths["core"].name).read_bytes())
                core = read_volume(paths["core"])
                self.assertEqual(set(np.unique(core)), {0, 1})
                found = run.resolve("Q2", root, None)
                self.assertEqual(found["reaction_1-2h"].name, "Q2_2.raw")
                for rid in (0, 1):
                    with self.subTest(rid=rid):
                        meta = run.check("Q2", found)
                        dest = root / f"case_{rid}"
                        run.calculate(spec, found, rid, dest, meta)
                        verified = json.loads((dest / "verified.json").read_bytes())
                        self.assertTrue(verified["phase_counts_checked"])
                        audit = json.loads((dest / verified["audit"]).read_bytes())
                        self.assertEqual(audit["status"], "validated")
                        self.assertFalse(any(audit["geometry_closure_violations"].values()))
                        self.assertGreater(audit["dissolved_voxels"][1], audit["dissolved_voxels"][0])
                        self.assertGreater(audit["porosity_profiles"]["initial"]["summary"]
                                           ["strict_connected_porosity"], 0)
                        with (dest / "counts.csv").open(newline="") as handle:
                            rows = list(csv.reader(handle))[1:]
                        self.assertEqual([row[0] for row in rows], spec["times"])
                        self.assertEqual(len(verified["outputs"]), 2)
                        for i, filename in enumerate(verified["outputs"]):
                            six_path = Path(filename)
                            six = read_volume(six_path)
                            three = read_volume(next(six_path.parent.glob("*.three-phase.labels.am")))
                            np.testing.assert_array_equal(six > 0, core)
                            np.testing.assert_array_equal([int(n) for n in rows[i][1:]],
                                                          np.bincount(six.ravel(), minlength=6))
                            np.testing.assert_array_equal(three, np.array([0, 1, 2, 3, 2, 3])[six])
                            self.assertEqual(six[2, 78, 76], 2)
                            self.assertEqual(six[2, 78, 148], 3)
                            self.assertEqual(six[2, 150, 76], 4 if i else 1)
                            self.assertEqual(six[2, 150, 148], 5 if i else 1)
                        self.assertFalse(list(dest.rglob("*.partial")))


if __name__ == "__main__":
    unittest.main()
