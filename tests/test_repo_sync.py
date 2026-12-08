"""End-to-end Git synchronization checks using a local bare remote, no network."""

from pathlib import Path
import subprocess
import tempfile
import unittest

from scripts.repo_sync import Conflict, RepositorySync


class SyncTests(unittest.TestCase):
    def git(self, path, *args):
        return subprocess.check_output(["git", "-C", str(path), *args], stderr=subprocess.STDOUT).decode().strip()

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        root = Path(self.directory.name)
        self.remote = root / "HoST-IsaacLab.git"
        self.dev = root / "dev"
        self.training = root / "training"
        subprocess.run(["git", "init", "--bare", str(self.remote)], check=True, capture_output=True)
        subprocess.run(["git", "init", "-b", "main", str(self.dev)], check=True, capture_output=True)
        self.git(self.dev, "config", "user.name", "Sync Test")
        self.git(self.dev, "config", "user.email", "sync@example.invalid")
        (self.dev / ".gitignore").write_text("outputs/\n.repo-sync/\n")
        (self.dev / "code.py").write_text("version = 1\n")
        self.git(self.dev, "add", ".")
        self.git(self.dev, "commit", "-m", "initial")
        self.git(self.dev, "remote", "add", "origin", str(self.remote))
        self.git(self.dev, "push", "-u", "origin", "main")
        subprocess.run(["git", "clone", "-b", "main", str(self.remote), str(self.training)], check=True, capture_output=True)
        self.git(self.training, "config", "user.name", "Training Test")
        self.git(self.training, "config", "user.email", "training@example.invalid")

    def test_push_then_pull_transfers_code_but_not_training_outputs(self):
        (self.dev / "code.py").write_text("version = 2\n")
        (self.dev / "new.py").write_text("new = True\n")
        (self.dev / "outputs").mkdir()
        (self.dev / "outputs/model.pt").write_bytes(b"local model")
        RepositorySync(self.dev, "push").once()
        RepositorySync(self.training, "pull").once()
        self.assertEqual((self.training / "code.py").read_text(), "version = 2\n")
        self.assertTrue((self.training / "new.py").is_file())
        self.assertFalse((self.training / "outputs/model.pt").exists())
        self.assertEqual(self.git(self.dev, "rev-parse", "HEAD"), self.git(self.training, "rev-parse", "HEAD"))

    def test_dirty_receiver_is_left_untouched(self):
        (self.training / "code.py").write_text("local edit\n")
        (self.dev / "code.py").write_text("remote edit\n")
        RepositorySync(self.dev, "push").once()
        result = RepositorySync(self.training, "pull").once()
        self.assertIn("Skipped pull", result)
        self.assertEqual((self.training / "code.py").read_text(), "local edit\n")

    def test_divergent_commits_are_not_overwritten(self):
        (self.training / "code.py").write_text("training edit\n")
        self.git(self.training, "commit", "-am", "local training change")
        original = self.git(self.training, "rev-parse", "HEAD")
        (self.dev / "code.py").write_text("development edit\n")
        RepositorySync(self.dev, "push").once()
        with self.assertRaises(Conflict):
            RepositorySync(self.training, "pull").once()
        self.assertEqual(self.git(self.training, "rev-parse", "HEAD"), original)

    def test_clean_developer_can_fast_forward_and_push_new_changes(self):
        (self.training / "other.py").write_text("update = True\n")
        self.git(self.training, "add", ".")
        self.git(self.training, "commit", "-m", "remote update")
        self.git(self.training, "push")
        RepositorySync(self.dev, "push").once()
        self.assertTrue((self.dev / "other.py").is_file())

    def test_fingerprint_detects_saved_edits_and_wrong_remote_is_rejected(self):
        sync = RepositorySync(self.dev, "push")
        self.assertIsNone(sync.fingerprint())
        (self.dev / "code.py").write_text("version = 2\n")
        first = sync.fingerprint()
        (self.dev / "code.py").write_text("version = 12345\n")
        self.assertNotEqual(first, sync.fingerprint())
        self.git(self.dev, "remote", "set-url", "origin", "https://github.com/Sage-PhysicalAI/HoST.git")
        with self.assertRaises(Conflict):
            RepositorySync(self.dev, "push")
