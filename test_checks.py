"""Input and output failures that should stop a V8-closed run."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import run
from test_series import write_am, np


class CheckFiles(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.shape = (4, 7, 8)
        self.box = [0., 7e-6, 0., 6e-6, 0., 3e-6]
        self.image = np.arange(np.prod(self.shape), dtype="<u2").reshape(self.shape)
        self.mask = (self.image % 8 != 0).astype("u1")
        self.paths = {key: self.root / (key + ".am")
                      for key in ["dry", "wet", "core", "reaction_0-1h"]}
        for k, p in self.paths.items():
            write_am(p, self.mask if k == "core" else self.image, self.box)
        self.spec = dict(run.study["Q2"], shape=list(self.shape), bbox=self.box,
                         files={k: p.name for k, p in self.paths.items()}, times=["0-1h"])
        self.enterContext(patch.dict(run.study, Q2=self.spec))
        self.enterContext(patch.object(run.base, "mmap_am", run.base.mmap_am))
        self.enterContext(redirect_stdout(StringIO()))

    def test_valid_am_and_raw(self):
        run.check("Q2", self.paths)
        raw = self.root / "reaction.raw"
        raw.write_bytes(self.image.tobytes())
        self.paths["reaction_0-1h"] = raw
        run.check("Q2", self.paths)
        data, _ = run.base.mmap_am(raw)
        try:
            np.testing.assert_array_equal(data, self.image)
        finally:
            run.base.close_all([data])

    def test_reject_big_endian(self):
        write_am(self.paths["dry"], self.image.astype(">u2"), self.box, "BINARY-BIG-ENDIAN")
        with self.assertRaisesRegex(ValueError, "LITTLE-ENDIAN"):
            run.check("Q2", self.paths)

    def test_reject_compressed_declaration_even_if_size_matches(self):
        write_am(self.paths["wet"], self.image, self.box, codec="(HxZip,448)")
        with self.assertRaisesRegex(ValueError, "uncompressed"):
            run.check("Q2", self.paths)

    def test_core_content(self):
        for value in (0, 2):
            with self.subTest(value=value):
                write_am(self.paths["core"], np.full_like(self.mask, value), self.box)
                with self.assertRaisesRegex(ValueError, "mask"):
                    run.check("Q2", self.paths)

    def test_raw_wrong_size(self):
        raw = self.root / "reaction.raw"
        raw.write_bytes(self.image.tobytes()[:-2])
        with self.assertRaisesRegex(ValueError, "RAW length"):
            run.check("Q2", dict(self.paths, **{"reaction_0-1h": raw}))

    def test_bad_grid(self):
        write_am(self.paths["wet"], self.image, [0, 8e-6, *self.box[2:]])
        with self.assertRaisesRegex(ValueError, "Grid mismatch"):
            run.check("Q2", self.paths)

    def test_manifest_relative_paths_and_duplicates(self):
        manifest = self.root / "paths.json"
        manifest.write_text(json.dumps({"Q2": self.spec["files"]}), encoding="utf8")
        self.assertEqual(run.resolve("Q2", None, manifest), self.paths)
        manifest.write_text(json.dumps({"Q2": dict(self.spec["files"], dry="wet.am")}),
                            encoding="utf8")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            run.resolve("Q2", None, manifest)

    def test_manifest_duplicate_key(self):
        manifest = self.root / "paths.json"
        manifest.write_text('{"Q2":{"dry":"different.am", "dry":"dry.am",'
                            '"wet":"wet.am","core":"core.am","reaction_0-1h":"reaction_0-1h.am"}}',
                            encoding="utf8")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            run.resolve("Q2", None, manifest)

    def test_reject_corrupted_labels_and_counts(self):
        six = np.arange(self.image.size, dtype="u1").reshape(self.shape) % 6
        three = np.array([0, 1, 2, 3, 2, 3], "u1")[six]
        path = self.root / "interval.six-phase.labels.am"
        path3 = self.root / "interval.three-phase.labels.am"
        write_am(path, six, self.box)
        write_am(path3, three, self.box)
        counts = np.bincount(six.ravel(), minlength=6).tolist()
        data = run.base.parse_am(path)
        run.verify_labels(path, counts, data)
        wrong = counts[:]
        wrong[1] -= 1
        wrong[2] += 1
        with self.assertRaisesRegex(ValueError, "counts"):
            run.verify_labels(path, wrong, data)
        three[1, 1, 2] ^= 1
        write_am(path3, three, self.box)
        with self.assertRaisesRegex(ValueError, "Three-phase"):
            run.verify_labels(path, counts, data)
        six[1, 1, 2] = 6
        write_am(path, six, self.box)
        with self.assertRaisesRegex(ValueError, "Six-phase"):
            run.verify_labels(path, counts, data)


class Connectivity(unittest.TestCase):
    def test_26_and_6_at_block_seams(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            folder = Path(tmp)
            image = np.zeros((6, 12, 12), "u1")
            image[:3, 1:5, 1:5] = 3
            image[3:, 5:9, 5:9] = 3
            for depth in (1, 3, 6):
                with self.subTest(depth=depth):
                    labels = np.memmap(folder / f"work{depth}", "u1", "w+", shape=image.shape)
                    try:
                        labels[:] = image
                        run.base.filter_components_inplace(labels, (3,), {3: 1}, 70, 3, 8,
                                                           folder / "qc.json", block_z=depth)
                        np.testing.assert_array_equal(labels, image)
                    finally:
                        run.base.close_all([labels])
                    gas = np.zeros_like(image)
                    run.base.filter_seeded(image, gas, 70, block_z=depth, min_area=8)
                    self.assertFalse(gas.any())
                    joined = image.copy()
                    joined[3:, 4:8, 4:8] = 3
                    run.base.filter_seeded(joined, gas, 70, block_z=depth, min_area=8)
                    np.testing.assert_array_equal(gas, joined > 0)


if __name__ == "__main__":
    unittest.main()
