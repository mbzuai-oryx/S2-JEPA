import pathlib
import re
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[1]
README = ROOT / "README.md"


class ReadmeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = README.read_text(encoding="utf-8")

    def test_contains_release_identity_and_usage_sections(self):
        required = (
            "Self-Sparsifying Representations",
            "Shravan Venkatraman",
            "Abdelrahman M Shaker",
            "Rao Muhammad Anwer",
            "Salman Khan",
            "Fahad Shahbaz Khan",
            "## 📌 Overview",
            "## ✨ Key Results",
            "## 🚀 Installation",
            "## 🏋️ Training",
            "## 🔎 Evaluation",
            "## 📂 Repository structure",
            "## 🙏 Acknowledgements",
        )
        for value in required:
            self.assertIn(value, self.text)

    def test_uses_lab_branding_and_existing_assets(self):
        self.assertIn("https://i.imgur.com/waxVImv.png", self.text)
        for path in re.findall(r'<img src="([^"]+)"', self.text):
            if path.startswith("http"):
                continue
            self.assertTrue((ROOT / path).is_file(), path)
        for logo in ("IVAL_logo.png", "Oryx_logo.png", "MBZUAI_logo.png"):
            self.assertIn(logo, self.text)

    def test_installation_uses_the_private_repository_url(self):
        self.assertIn("git clone https://github.com/mbzuai-oryx/S2-JEPA.git", self.text)
        self.assertIn("cd S2-JEPA", self.text)

    def test_license_is_documented_without_dropping_upstream_notice(self):
        self.assertIn("License-Apache_2.0", self.text)
        self.assertIn("LICENSES/UPSTREAM_MIT.txt", self.text)
        self.assertTrue((ROOT / "LICENSES" / "UPSTREAM_MIT.txt").is_file())

    def test_no_unpublished_or_local_links(self):
        forbidden = (
            "Project Page",
            "arxiv.org",
            "PLACEHOLDER",
            "/" + "Users/",
            "/" + "share_",
            "file://",
        )
        for value in forbidden:
            self.assertNotIn(value, self.text)


if __name__ == "__main__":
    unittest.main()
