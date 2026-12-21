"""Small tests that do not require CT scans."""
from itertools import product
import unittest
import run

np = run.np
engine = run.engine


class Workflow(unittest.TestCase):
    def test_projection(self):
        for n in range(1, 15):
            cases = np.asarray(list(product([0, 1], repeat=n))).T[:, :, None]
            cuts = range(n + 1)
            costs = np.array([np.sum(cases[:k], axis=0) + np.sum(1 - cases[k:], axis=0) for k in cuts])
            latest = n - np.argmin(costs[::-1], axis=0)
            answer = np.where(latest == n, 0, latest + 1)
            np.testing.assert_array_equal(answer, engine.project_entry_plane(cases))

    def test_configuration(self):
        for spec in run.study.values():
            self.assertEqual(spec["seed"], engine.base.BASE_SEEDS[spec["experiment"]])
            self.assertEqual(set(spec["files"]), {"dry", "wet", "core"} |
                             {"reaction_" + t for t in spec["times"]})
            self.assertEqual(len(set(spec["files"].values())), len(spec["files"]))

    def test_raw_names(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "Q2"
            folder.mkdir()
            raw = folder / "Q2_1.raw"
            raw.touch()
            paths = run.resolve("Q2", Path(tmp), None)
            self.assertEqual(paths["reaction_" + run.study["Q2"]["times"][0]], raw.resolve())

    def test_bootstrap(self):
        weights = engine.base.bootstrap_weights
        seed = engine.base.BASE_SEEDS["Exp1"]
        args = ((512, 512), seed)
        self.assertTrue((weights(*args, 1, 0) == 1).all())
        np.testing.assert_array_equal(weights(*args, 1, 1), weights(*args, 31, 1))
        self.assertFalse(np.array_equal(weights(*args, 1, 1), weights(*args, 32, 1)))


if __name__ == "__main__":
    unittest.main()

