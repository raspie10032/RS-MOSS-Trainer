"""Install a verified, project-local sd-scripts runtime without editing the user's checkout."""

import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / ".runtime"
COMMIT = "11d8cedd0c67b93a10f8b2d75f43554f6f12c794"
REMOTE = "https://github.com/kohya-ss/sd-scripts.git"


def configure(source):
    if RUNTIME.exists():
        raise SystemExit(".runtime already exists. Move it aside or use a fresh directory.")
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        work = Path(tmp)
        base = work / "stock"
        subprocess.run(
            [
                "git",
                "-c",
                "core.autocrlf=false",
                "clone",
                "--depth=1",
                "--no-local",
                "--branch",
                "v0.12.2",
                source,
                str(base),
            ],
            check=True,
        )
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=base, text=True).strip()
        if commit != COMMIT:
            raise SystemExit(f"Unexpected upstream commit {commit}")
        if subprocess.check_output(["git", "status", "--porcelain"], cwd=base):
            raise SystemExit("Unexpected changes after checkout")
        for family in ("moss", "anima"):
            fast = work / family
            shutil.copytree(base, fast, ignore=shutil.ignore_patterns(".git"))
            patch = (ROOT / f"{family}.patch").read_bytes().replace(b"\r\n", b"\n")
            subprocess.run(["git", "apply", "--no-index", "-"], input=patch, cwd=fast, check=True)
        shutil.copyfile(ROOT / "moss_ada/rs_moss/ops/moss_training_ops.py", work / "moss/library/moss_training_ops.py")
        (work / "revision").write_text(COMMIT + "\n")
        work.rename(RUNTIME)
    print("Ready", COMMIT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path, help="Local sd-scripts Git repository that contains the tag")
    args = parser.parse_args()
    configure(args.local.resolve().as_uri() if args.local else REMOTE)
