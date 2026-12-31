"""Run project commands on Kaggle (free CPU) instead of this computer, then bring results/ back.

The current code (src/, sql/, results/, requirements) is packed into the Kaggle script itself,
so unreviewed code never has to be pushed to GitHub first. Kaggle rebuilds the database from the
competition files, runs the commands, and saves results/ as the kernel output.

    python -m frl.kaggle_run label-damage "python -m frl.label_damage"   # push, wait, download
    python -m frl.kaggle_run baseline --fetch                            # re-attach to a running job
"""
import argparse
import base64
import io
import json
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path

from frl.config import RESULTS, ROOT

KAGGLE = str(ROOT / ".venv" / "bin" / "kaggle")
LOGS = ROOT / "kaggle_logs"                      # git-ignored
PACK = ["src", "sql", "results", "requirements.txt", "pyproject.toml"]
SKIP = re.compile(r"(__pycache__|\.egg-info|results/predictions|results/parts)")

REMOTE = '''import base64, glob, io, os, shutil, subprocess, sys, tarfile
COMMANDS = {commands!r}
os.makedirs("/tmp/frl", exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode("{bundle}"))).extractall("/tmp/frl")
os.chdir("/tmp/frl")

def sh(cmd):
    print(">>", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)

print(sys.version, "| cores:", os.cpu_count(), flush=True)
sh("pip install -q -r requirements.txt && pip install -q -e .")
os.environ.update(PYTHONUNBUFFERED="1", FRL_DB="/tmp/fraud.duckdb",
                  FRL_DATA=os.path.dirname(glob.glob("/kaggle/input/**/train_transaction.csv", recursive=True)[0]))
files = lambda: {{p: os.path.getmtime(p) for p in glob.glob("results/**", recursive=True) if os.path.isfile(p)}}
before = files()
try:
    sh("python -m frl.load && python -m frl.features")
    for c in COMMANDS:
        sh(c)
finally:  # send back only what this job wrote (even if a command failed), never the bundled copies
    for p, t in files().items():
        if before.get(p) != t:
            os.makedirs(os.path.dirname("/kaggle/working/" + p), exist_ok=True)
            shutil.copy2(p, "/kaggle/working/" + p)
'''


NETWORK = re.compile(r"Max retries|NameResolution|ConnectionError|Timeout|temporarily", re.I)


def kaggle(*args, tries=10):
    """Call the Kaggle CLI; retry brief network drops (common over a long wait), fail on real errors."""
    for attempt in range(tries):
        r = subprocess.run([KAGGLE, *map(str, args)], capture_output=True, text=True)
        msg = (r.stdout + r.stderr).strip()
        if not (r.returncode or "error" in r.stdout.lower()):
            return r.stdout
        if not NETWORK.search(msg) or attempt == tries - 1:
            raise RuntimeError(f"kaggle {args[0]} {args[1]}: {msg[-400:]}")
        print(time.strftime("%H:%M"), "network hiccup, retrying in 30 s", flush=True)
        time.sleep(30)


def bundle():
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name in PACK:
            tar.add(ROOT / name, arcname=name, filter=lambda t: None if SKIP.search(t.name) else t)
    return base64.b64encode(buf.getvalue()).decode()


def push(ref, commands):
    with tempfile.TemporaryDirectory() as d:
        Path(d, "run.py").write_text(REMOTE.format(commands=commands, bundle=bundle()))
        Path(d, "kernel-metadata.json").write_text(json.dumps({
            "id": ref, "title": ref.split("/")[1], "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_tpu": False,
            "enable_internet": True, "competition_sources": ["ieee-fraud-detection"],
            "dataset_sources": [], "kernel_sources": []}))
        while True:  # Kaggle runs at most 5 CPU jobs at once: wait for a free slot
            try:
                return print(kaggle("kernels", "push", "-p", d).strip(), flush=True)
            except RuntimeError as e:
                if "session count" not in str(e):
                    raise
                print(time.strftime("%H:%M"), "all Kaggle CPU slots busy, retrying in 60 s", flush=True)
                time.sleep(60)


def wait(ref, every=60):
    while True:
        status = kaggle("kernels", "status", ref).strip().split('"')[-2]
        print(time.strftime("%H:%M"), status, flush=True)
        if not re.search(r"RUNNING|QUEUED", status):
            return status
        time.sleep(every)


def fetch(ref, name):
    """Download the kernel output; copy its results/ into ours and keep the log in kaggle_logs/."""
    with tempfile.TemporaryDirectory() as d:
        kaggle("kernels", "output", ref, "-p", d)
        out = Path(d, "results")
        for f in out.rglob("*") if out.exists() else []:
            if f.is_file():
                dest = RESULTS / f.relative_to(out)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dest)
                print("got", dest.relative_to(ROOT))
        LOGS.mkdir(exist_ok=True)
        for log in Path(d).glob("*.log"):
            shutil.copy2(log, LOGS / f"{name}.log")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", help="job name; the Kaggle kernel is called frl-<name>")
    ap.add_argument("commands", nargs="*", help="shell commands to run on Kaggle, in order")
    ap.add_argument("--fetch", action="store_true", help="do not push: wait for the existing job and download")
    ap.add_argument("--no-wait", action="store_true", help="push and return at once (to start jobs in parallel)")
    args = ap.parse_args()
    user = re.search(r"username: (\S+)", kaggle("config", "view"))[1]
    ref = f"{user}/frl-{args.name}"
    if not args.fetch:
        push(ref, args.commands)
    if args.no_wait:
        return
    status = wait(ref)
    fetch(ref, args.name)
    if "COMPLETE" not in status:
        raise SystemExit(f"Kaggle job ended with {status}: see kaggle_logs/{args.name}.log")


if __name__ == "__main__":
    main()
