import pathlib
import unittest

from tools.make_imagenet100 import load_class_ids


ROOT = pathlib.Path(__file__).resolve().parents[1]


class ReleaseTreeTest(unittest.TestCase):
    def test_only_release_methods_are_registered(self):
        method_files = {path.name for path in (ROOT / "solo" / "methods").glob("*.py")}
        self.assertEqual(
            method_files,
            {"__init__.py", "ar_jepa.py", "base.py", "rectified_lpjepa.py"},
        )
        registry = (ROOT / "solo" / "methods" / "__init__.py").read_text()
        self.assertIn('"ar_jepa": S2JEPA', registry)
        self.assertNotIn("SimCLR", registry)
        self.assertNotIn("TopKJEPA", registry)

    def test_only_required_loss_is_exported(self):
        loss_files = {path.name for path in (ROOT / "solo" / "losses").glob("*.py")}
        self.assertEqual(loss_files, {"__init__.py", "rectified_lpjepa.py"})

    def test_paper_configs_are_self_contained(self):
        configs = ROOT / "configs"
        names = {path.name for path in configs.glob("*.yaml")}
        self.assertEqual(
            names,
            {
                "cifar100_resnet18.yaml",
                "cifar100_vit_small.yaml",
                "stl10_resnet18.yaml",
                "imagenet100_resnet50.yaml",
            },
        )
        for path in configs.glob("*.yaml"):
            text = path.read_text()
            self.assertIn('method: "ar_jepa"', text)
            self.assertIn("s2jepa:", text)
            self.assertIn("pacing:", text)
            self.assertIn("curvature:", text)
            self.assertIn("magnitude:", text)
            self.assertIn("eligibility:", text)
            self.assertIn("enabled: true", text)
            self.assertIn("max_epochs: 100", text)
            self.assertNotIn("/" + "share_", text)

        self.assertIn(
            "mu_min: -3.0",
            (configs / "imagenet100_resnet50.yaml").read_text(),
        )
        for name in (
            "cifar100_resnet18.yaml",
            "cifar100_vit_small.yaml",
            "stl10_resnet18.yaml",
        ):
            self.assertIn("mu_min: -2.5", (configs / name).read_text())

    def test_requirements_are_release_dependencies(self):
        requirements = {
            line.strip()
            for line in (ROOT / "requirements.txt").read_text().splitlines()
            if line.strip() and not line.startswith("#")
        }
        self.assertEqual(
            requirements,
            {
                "hydra-core==1.3.2",
                "lightning==2.1.2",
                "mpmath==1.3.0",
                "numpy==2.2.3",
                "omegaconf==2.3.0",
                "pillow==11.1.0",
                "scikit-learn==1.6.1",
                "scipy==1.15.2",
                "timm==1.0.15",
                "torch==2.6.0",
                "torchmetrics==0.11.4",
                "torchvision==0.21.0",
                "tqdm==4.67.1",
                "wandb==0.19.10",
            },
        )

    def test_stale_release_notes_and_experiment_configs_are_removed(self):
        self.assertFalse((ROOT / "MINIMAL.md").exists())
        self.assertFalse((ROOT / "scripts" / "pretrain").exists())
        entrypoint = (ROOT / "main_pretrain.py").read_text().lower()
        self.assertNotIn("dali", entrypoint)
        self.assertNotIn("auto_umap", entrypoint)

    def test_imagenet100_class_list_has_100_unique_ids(self):
        class_list = (
            ROOT / "solo" / "data" / "dataset_subset" / "imagenet100_classes.txt"
        )
        class_ids = class_list.read_text().split()
        self.assertEqual(len(class_ids), 100)
        self.assertEqual(len(set(class_ids)), 100)
        self.assertEqual(load_class_ids(), class_ids)

    def test_dataset_download_flag_is_respected(self):
        loader = (ROOT / "solo" / "data" / "classification_dataloader.py").read_text()
        self.assertNotIn("download=True", loader)


if __name__ == "__main__":
    unittest.main()
