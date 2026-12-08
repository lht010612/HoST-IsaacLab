"""One-way Git synchronization: development machine pushes, training machine pulls.

No forced updates, automatic stashes, rebases, or conflict resolution are used.
Only start push --watch when automatic commits of saved code are intended.
"""

import argparse
import hashlib
import os
from pathlib import Path
import socket
import subprocess
import time


class SyncError(RuntimeError):
    pass


class Conflict(SyncError):
    pass


class RepositorySync:
    def __init__(self, repo, mode, remote=None, expected_repo="HoST-IsaacLab"):
        self.repo = Path(repo).resolve()
        self.mode = mode
        self.branch = self.git("symbolic-ref", "--quiet", "--short", "HEAD").strip()
        if not self.branch:
            raise Conflict("Check out a branch before synchronizing.")
        self.remote = remote or self.git("config", "--get", "branch." + self.branch + ".remote", check=False).strip() or "origin"
        if self.remote.startswith("-") or self.remote == ".":
            raise Conflict("Use a named remote for the GitHub repository.")
        url = self.git("remote", "get-url", self.remote).strip()
        name = url.rstrip("/").rsplit("/", 1)[-1].rsplit(":", 1)[-1]
        if name.endswith(".git"):
            name = name[:-4]
        if name != expected_repo:
            raise Conflict("The selected remote is not " + expected_repo + ". Publish/configure your own repository first.")

    def git(self, *args, check=True):
        result = subprocess.run(["git", "-C", str(self.repo), *args], capture_output=True,
                                env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})
        if check and result.returncode:
            raise SyncError(result.stderr.decode(errors="replace").strip() or "Git command failed: " + args[0])
        return result.stdout.decode(errors="surrogateescape")

    def status(self):
        return self.git("status", "--porcelain=v1", "--untracked-files=all", "--no-renames", "-z")

    def fingerprint(self):
        status = self.status()
        if not status:
            return None
        digest = hashlib.sha256(status.encode(errors="surrogateescape"))
        for entry in status.split("\0"):
            if not entry:
                continue
            path = self.repo / entry[3:]
            try:
                info = path.stat()
                digest.update(str((info.st_size, info.st_mtime_ns)).encode())
            except FileNotFoundError:
                digest.update(b"deleted")
        return digest.hexdigest()

    def ancestor(self, older, newer):
        result = subprocess.run(["git", "-C", str(self.repo), "merge-base", "--is-ancestor", older, newer],
                                capture_output=True)
        if result.returncode not in (0, 1):
            raise SyncError("Could not compare local and remote history.")
        return result.returncode == 0

    def preflight(self):
        current = self.git("symbolic-ref", "--quiet", "--short", "HEAD").strip()
        if current != self.branch:
            raise Conflict("The active branch changed. Restart synchronization on the intended branch.")
        for marker in ("MERGE_HEAD", "CHERRY_PICK_HEAD", "REVERT_HEAD", "rebase-merge", "rebase-apply"):
            path = Path(self.git("rev-parse", "--git-path", marker).strip())
            if not path.is_absolute():
                path = self.repo / path
            if path.exists():
                raise Conflict("Finish the current merge/rebase/cherry-pick before synchronizing.")

    def once(self):
        self.preflight()
        dirty = bool(self.status())
        if self.mode == "pull" and dirty:
            return "Skipped pull: this machine has local changes; nothing was overwritten."
        self.git("fetch", "--no-tags", self.remote, self.branch)
        local = self.git("rev-parse", "HEAD").strip()
        remote = self.git("rev-parse", "FETCH_HEAD").strip()
        if local != remote:
            if self.ancestor(local, remote):
                if dirty:
                    raise Conflict("Remote advanced while this machine has local edits. Commit or resolve them manually.")
                self.git("merge", "--ff-only", "FETCH_HEAD")
            elif self.ancestor(remote, local):
                if self.mode == "pull":
                    raise Conflict("The training copy has local commits. Resolve them manually; no overwrite was attempted.")
            else:
                raise Conflict("Local and remote histories diverged. Resolve the conflict manually.")
        if self.mode == "push":
            if self.status():
                self.git("add", "--all")
                staged = self.git("diff", "--cached", "--name-only")
                if staged:
                    message = "Auto-sync from " + socket.gethostname() + " at " + time.strftime("%Y-%m-%d %H:%M:%S")
                    self.git("commit", "-m", message)
            # Also retry a previously committed but not yet uploaded change.
            self.git("push", self.remote, "HEAD:refs/heads/" + self.branch)
            return "Pushed " + self.git("rev-parse", "--short", "HEAD").strip()
        return "Updated to " + self.git("rev-parse", "--short", "HEAD").strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("push", "pull"))
    parser.add_argument("--watch", action="store_true", help="Repeat until Ctrl+C; push mode automatically commits saved changes")
    parser.add_argument("--interval", type=float, default=10.0, help="Seconds between remote checks")
    parser.add_argument("--settle", type=float, default=2.0, help="Wait for local files to stop changing before an auto-commit")
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--remote", default=None, help="Defaults to the current branch's configured remote")
    parser.add_argument("--expected-repo", default="HoST-IsaacLab")
    args = parser.parse_args()
    if args.interval < 1 or args.settle < 0:
        parser.error("interval must be at least one second; settle must not be negative")
    try:
        sync = RepositorySync(args.repo, args.mode, args.remote, args.expected_repo)
        if not args.watch:
            print(sync.once(), flush=True)
            return
        # This directory is ignored by Git and holds no credentials.
        state_dir = sync.repo / ".repo-sync"
        state_dir.mkdir(exist_ok=True)
        lock_path = state_dir / "watch.lock"
        try:
            lock = lock_path.open("x")
        except FileExistsError:
            raise SyncError("A watcher lock already exists at " + str(lock_path) + ". Stop the previous watcher first.")
        lock.write(str(os.getpid()))
        lock.close()
        print("Watching " + args.mode + " on " + sync.branch + "; Ctrl+C stops synchronization.", flush=True)
        previous = None
        changed_at = time.monotonic()
        checked_at = 0.0
        try:
            while True:
                now = time.monotonic()
                fingerprint = sync.fingerprint() if args.mode == "push" else None
                if fingerprint != previous:
                    previous, changed_at = fingerprint, now
                ready = fingerprint is None or now - changed_at >= args.settle
                if ready and now - checked_at >= args.interval:
                    try:
                        print(time.strftime("%H:%M:%S") + " " + sync.once(), flush=True)
                    except Conflict:
                        raise
                    except SyncError as exc:
                        print("Sync failed; retrying later: " + str(exc), flush=True)
                    checked_at = time.monotonic()
                time.sleep(min(args.interval, 1.0))
        finally:
            lock_path.unlink(missing_ok=True)
    except KeyboardInterrupt:
        print("Synchronization stopped.", flush=True)
    except SyncError as exc:
        parser.exit(1, "Synchronization stopped: " + str(exc) + "\n")


if __name__ == "__main__":
    main()
