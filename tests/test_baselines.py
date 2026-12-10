import importlib.util
import os
import re
import unittest


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASELINES = os.path.join(ROOT, "baselines")
CJK = re.compile(u"[\u3400-\u9fff\uf900-\ufaff]")


def load_paths():
    spec = importlib.util.spec_from_file_location(
        "baseline_paths", os.path.join(BASELINES, "paths.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class BaselinePathTest(unittest.TestCase):
    def test_splits_and_backgrounds(self):
        paths = load_paths()
        self.assertTrue(str(paths.SPLIT_DIR).endswith(os.path.join("Datasets", "CoDy")))
        self.assertTrue(str(paths.BACKGROUND_DIR).endswith(
            os.path.join("Datasets", "CoDy", "backgrounds")))
        for dataset in ("ballsCF", "blocktowerCF"):
            ids = paths.split_ids(dataset)
            self.assertEqual(len(ids), 188)
            self.assertTrue(paths.split_path(dataset).is_file())
            names = paths.background_names(dataset)
            self.assertEqual(len(names), 4)
            for name in names:
                self.assertTrue((paths.BACKGROUND_DIR / name).is_file())
            if dataset == "ballsCF":
                self.assertTrue(all(name.endswith("_balls.png") for name in names))
            else:
                self.assertTrue(all("_balls" not in name for name in names))

    def test_data_root_override_and_missing_registration(self):
        paths = load_paths()
        resolved = paths.resolve_data_root("ballsCF", "/tmp/cophy/ballsCF/4")
        self.assertEqual(resolved, "/tmp/cophy/ballsCF/4")
        original = paths.DATASET_DIR
        paths.DATASET_DIR = paths.REPO_ROOT / "Datasets" / "missing-dataset-dir.json"
        try:
            with self.assertRaises(SystemExit):
                paths.resolve_data_root("ballsCF", "")
        finally:
            paths.DATASET_DIR = original

    def test_configs_have_no_machine_paths(self):
        expected = {"ballsCF": (3, 50), "blocktowerCF": (1, 50)}
        for dataset, steps in expected.items():
            path = os.path.join(BASELINES, "configs", dataset + ".yaml")
            with open(path) as handle:
                text = handle.read()
            self.assertNotIn("data_root", text)
            self.assertNotIn("/remote-home", text)
            self.assertIn("observed_steps: %d" % steps[0], text)
            self.assertIn("predicted_steps: %d" % steps[1], text)

    def test_predicted_steps_follow_the_input(self):
        paths = load_paths()
        self.assertEqual(paths.resolve_predicted_steps(25, 50), 25)
        self.assertEqual(paths.resolve_predicted_steps(50, 50), 50)
        self.assertEqual(paths.resolve_predicted_steps(None, 50), 50)
        self.assertEqual(
            [name for name, _ in paths.metric_windows(25)], ["0-25"])
        self.assertEqual(
            [name for name, _ in paths.metric_windows(50)], ["0-25", "25-50"])
        with self.assertRaises(ValueError):
            paths.resolve_predicted_steps(10, 50)
        with self.assertRaises(ValueError):
            paths.metric_windows(10)
        with open(os.path.join(BASELINES, "run.sh")) as handle:
            script = handle.read()
        self.assertNotIn("LD_LIBRARY_PATH", script)
        self.assertNotIn("anaconda", script)
        self.assertIn("python", script)

    def test_published_text_has_no_chinese(self):
        offenders = []
        for dirpath, _, files in os.walk(BASELINES):
            for name in files:
                if not name.endswith((".py", ".md", ".yaml", ".sh")):
                    continue
                path = os.path.join(dirpath, name)
                with open(path, encoding="utf-8") as handle:
                    text = handle.read()
                if CJK.search(text):
                    offenders.append(path)
        self.assertEqual(offenders, [])


if __name__ == "__main__":
    unittest.main()
