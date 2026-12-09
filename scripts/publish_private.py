#!/usr/bin/env python3
"""Guarded one-time GitHub upload. Run only from the extracted release archive.

No operation targets the current shell directory. The project root is resolved
from this script, and every staged file must match the release manifest.
"""
import argparse
import hashlib
from pathlib import Path
import subprocess

OWNER = "HassanRezaee"
REPO = "ml-inference-systems"
ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "MANIFEST.sha256"


def call(*args, check=True, capture=False):
    return subprocess.run(args, cwd=ROOT, check=check, text=True,
                          capture_output=capture)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory():
    if ROOT.name != REPO or not (ROOT / "pyproject.toml").is_file() or not (ROOT / "src/inference_lab/model.py").is_file():
        raise SystemExit("STOP: This script is not in the extracted project directory.")
    if ROOT == Path.home() or (Path.home() / ".git").exists():
        raise SystemExit("STOP: Home-directory Git repository detected. Resolve that first.")
    entries = {}
    for line in (ROOT / MANIFEST).read_text().splitlines():
        digest, rel = line.split("  ", 1)
        p = ROOT / rel
        if rel in entries or not p.resolve().is_relative_to(ROOT) or p.is_symlink() or not p.is_file():
            raise SystemExit(f"STOP: Unsafe or missing manifest path: {rel}")
        if sha(p) != digest:
            raise SystemExit(f"STOP: File differs from the release: {rel}")
        entries[rel] = digest
    actual = {str(p.relative_to(ROOT)) for p in ROOT.rglob("*") if p.is_file() and p.name != ".DS_Store"}
    expected = set(entries) | {MANIFEST}
    if actual != expected:
        extras = sorted(actual - expected)
        missing = sorted(expected - actual)
        raise SystemExit(f"STOP: Unexpected project inventory. Extra: {extras}; missing: {missing}. Use a clean extraction.")
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--push", action="store_true", help="Create a private repository after verification")
    args = parser.parse_args()
    entries = inventory()
    print(f"Verified {len(entries)} release files in {ROOT}")
    if not args.push:
        print("Dry run only. Add --push to create the private repository.")
        return
    if call("git", "rev-parse", "--show-toplevel", check=False, capture=True).returncode == 0:
        raise SystemExit("STOP: Already inside a Git repository. No changes made.")
    login = call("gh", "api", "user", "--jq", ".login", capture=True).stdout.strip()
    if login.casefold() != OWNER.casefold():
        raise SystemExit(f"STOP: Unexpected GitHub account: {login}")
    if call("gh", "repo", "view", f"{OWNER}/{REPO}", check=False, capture=True).returncode == 0:
        raise SystemExit("STOP: Target repository already exists. No changes made.")
    call("git", "init", "-b", "main")
    root = call("git", "rev-parse", "--show-toplevel", capture=True).stdout.strip()
    if Path(root).resolve() != ROOT:
        raise SystemExit("STOP: Git initialized in unexpected directory.")
    # Stage the explicit manifest paths, never the current working directory.
    call("git", "add", "--", *entries.keys(), MANIFEST)
    staged = call("git", "ls-files", "-z", capture=True).stdout.split("\0")
    if set(filter(None, staged)) != set(entries) | {MANIFEST}:
        raise SystemExit("STOP: Staged inventory differs from the release.")
    for rel, digest in {**entries, MANIFEST: sha(ROOT / MANIFEST)}.items():
        raw = subprocess.check_output(["git", "show", ":" + rel], cwd=ROOT)
        if hashlib.sha256(raw).hexdigest() != digest:
            raise SystemExit(f"STOP: Staged bytes differ: {rel}")
    call("git", "commit", "-m", "Initial reproducible inference systems benchmark")
    call("gh", "repo", "create", f"{OWNER}/{REPO}", "--private", f"--source={ROOT}", "--remote=origin", "--push")
    call("gh", "repo", "view", f"{OWNER}/{REPO}", "--json", "visibility,url")


if __name__ == "__main__":
    main()
