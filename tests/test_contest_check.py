"""contest_check.py must pass on the shipped tree and fail on each defect it exists to catch."""
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent


def tracked_copy() -> pathlib.Path:
    """A throwaway tree holding the tracked files and committed to its own git, so `git ls-files` works."""
    work = pathlib.Path(tempfile.mkdtemp(prefix="contest-check-"))
    files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    for rel in files.splitlines():
        if (ROOT / rel).exists():
            (work / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / rel, work / rel)
    subprocess.run(["git", "init", "-q"], cwd=work, check=True)
    subprocess.run(["git", "add", "-A"], cwd=work, check=True)
    return work


def run(work: pathlib.Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "scripts/contest_check.py"], cwd=work, capture_output=True, text=True,
                          check=False)


class ContestCheck(unittest.TestCase):
    def setUp(self):
        self.work = tracked_copy()
        self.addCleanup(shutil.rmtree, self.work, ignore_errors=True)

    def edit(self, rel: str, old: str, new: str) -> None:
        path = self.work / rel
        text = path.read_text()
        self.assertIn(old, text, f"{rel} no longer contains the text this test mutates")
        path.write_text(text.replace(old, new))
        subprocess.run(["git", "add", "-A"], cwd=self.work, check=True)

    def assert_fails(self, needle: str) -> None:
        result = run(self.work)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn(needle, result.stdout)

    def test_the_shipped_tree_passes(self):
        result = run(self.work)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("contest_check: ok", result.stdout)

    def test_a_missing_readme_link_target_fails(self):
        self.edit("README.md", "(docs/track2-taxonomy.md)", "(docs/no-such-file.md)")
        self.assert_fails("links: README.md links to missing docs/no-such-file.md")

    def test_a_dead_in_page_anchor_fails(self):
        self.edit("docs/index.html", 'href="#hw"', 'href="#nowhere"')
        self.assert_fails("anchor #nowhere has no target")

    def test_a_section_number_gap_fails(self):
        self.edit("docs/index.html", '<span class="no">06</span>', '<span class="no">07</span>')
        self.assert_fails("section numbers")

    def test_a_network_dependency_in_the_studio_fails(self):
        self.edit("docs/index.html", "<title>", '<script src="https://cdn.example/x.js"></script><title>')
        self.assert_fails("loads something from the network")

    def test_a_drifted_f1_claim_fails(self):
        self.edit("README.md", "0.983", "0.999")
        self.assert_fails("README does not state full-lineage F1")

    def test_a_drifted_hardware_speedup_fails(self):
        speedup = json.loads((self.work / "results/hardware_verification_gb10.json").read_text())[
            "summary"]["speedup_vs_reference_by_family"]["quantize_g64"]
        self.edit("README.md", f"{speedup:.2f}x", "9.99x")
        self.assert_fails("quantize_g64 speedup")

    def test_a_drifted_ladder_number_fails(self):
        self.edit("README.md", "| 0.462 |", "| 0.999 |")
        self.assert_fails("README does not state ladder ladder_bm25_p50 F1 = 0.462")

    def test_a_stale_spend_file_fails(self):
        calls = json.loads((self.work / "results/spend.json").read_text())["calls"]
        self.edit("results/spend.json", f'"calls": {calls},', f'"calls": {calls - 1},')
        self.assert_fails("results/spend.json is stale")

    def test_the_old_free_spend_claim_fails(self):
        self.edit("README.md", "## Reproduce", "Spend was $0 at list price.\n\n## Reproduce")
        self.assert_fails("still says")

    def test_a_readme_that_says_the_ladder_is_unrun_fails_once_ladder_results_exist(self):
        self.edit("README.md", "## Context-size ladder", "It has not been run yet.\n\n## Context-size ladder")
        self.assert_fails("README says the ladder has not been run")

    def test_each_kind_of_leak_fails(self):
        for secret, kind in (
            ("sk-abcdefghijklmnopqrstuvwx", "API key"),
            ("192.168.4.7", "private address"),
            ("/home/someone/project/", "home path"),
            ("macstudio", "lab hostname"),
        ):
            with self.subTest(kind=kind):
                work = tracked_copy()
                self.addCleanup(shutil.rmtree, work, ignore_errors=True)
                with (work / "docs/track2-taxonomy.md").open("a") as fh:
                    fh.write(f"\n{secret}\n")
                subprocess.run(["git", "add", "-A"], cwd=work, check=True)
                result = run(work)
                self.assertEqual(result.returncode, 1, result.stdout)
                self.assertIn(f"holds a {kind}", result.stdout)


if __name__ == "__main__":
    unittest.main()
