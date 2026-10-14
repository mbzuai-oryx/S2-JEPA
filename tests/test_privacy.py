import pathlib
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {".py", ".yaml", ".yml", ".md", ".txt", ".sh"}
FORBIDDEN = (
    "/" + "share_",
    "/" + "home/",
    "/" + "mnt/",
    "shravan" + "_venkatraman",
    "SECTION5" + "_EVAL_ARMS",
    "code" + "_candidate",
)


class PrivacyAuditTest(unittest.TestCase):
    def test_release_has_no_private_paths_or_internal_run_lists(self):
        findings = []
        for path in ROOT.rglob("*"):
            if not path.is_file() or path.suffix not in TEXT_SUFFIXES:
                continue
            text = path.read_text(errors="ignore")
            for token in FORBIDDEN:
                if token.lower() in text.lower():
                    findings.append(f"{path.relative_to(ROOT)}: {token}")
        self.assertEqual(findings, [])

    def test_legacy_evaluation_files_are_not_released(self):
        legacy = sorted((ROOT / "tools").glob("*_legacy.py"))
        self.assertEqual(legacy, [])


if __name__ == "__main__":
    unittest.main()
