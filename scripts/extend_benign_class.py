#!/usr/bin/env python3
"""
Committee item: "the benign set is limited to Windows system binaries — add IIoT
software and more diverse clean programs".

Adds clean binaries to data/malimg/Benign WITHOUT replacing what is there, taking
at most --per-folder files from each program folder so no single application
dominates, and tagging each source in manifest.csv:

  Windows applications and IIoT tools (install them first: Mosquitto, Node.js /
  Node-RED, Python, Wireshark, PuTTY, Notepad++, 7-Zip, OpenPLC Editor, ...):
    python scripts/extend_benign_class.py --tag iiot-windows --src "C:\\Program Files" "C:\\Program Files (x86)" --max 600

  Linux ELF programs from the Digital Twin image (what IIoT gateways run):
    python scripts/extend_benign_class.py --tag linux-elf --from-twin-image --max 300

Keep a different folder for the false-positive test so it stays unseen, e.g.
    python scripts/evaluate_benign.py --src "%LOCALAPPDATA%\\Programs" --max 300

Then retrain:  python scripts/train.py      (the Benign class is larger and more varied)
"""
import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402


def export_twin_elfs(dest: Path) -> Path:
    """Copy /usr/bin, /usr/sbin and /usr/lib out of the twin image (Linux ELF binaries)."""
    cid = subprocess.run(['docker', 'create', config.TWIN_IMAGE], capture_output=True, text=True,
                         check=True).stdout.strip()
    try:
        for d in ('/usr/bin', '/usr/sbin', '/usr/lib', '/usr/local/bin', '/usr/local/lib'):
            target = dest / d.strip('/').replace('/', '_')
            subprocess.run(['docker', 'cp', '-L', f'{cid}:{d}', str(target)], capture_output=True)
    finally:
        subprocess.run(['docker', 'rm', cid], capture_output=True)
    return dest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src', nargs='*', default=[])
    ap.add_argument('--from-twin-image', action='store_true')
    ap.add_argument('--tag', required=True, help='source label, e.g. iiot-windows, linux-elf')
    ap.add_argument('--max', type=int, default=500)
    ap.add_argument('--per-folder', type=int, default=25)
    ap.add_argument('--max-mb', type=float, default=10.0)
    ap.add_argument('--out', default=str(config.DATA_DIR / config.BENIGN_CLASS_NAME))
    a = ap.parse_args()
    from modules.dataset.benign import extend_benign_class, manifest_summary

    srcs = [Path(s) for s in a.src]
    tmp = None
    if a.from_twin_image:
        tmp = Path(tempfile.mkdtemp(prefix='maltwin_elf_'))
        print("Copying Linux binaries out of the twin image…")
        export_twin_elfs(tmp)
        srcs.append(tmp)
    if not srcs:
        sys.exit("Give --src folders and/or --from-twin-image")
    try:
        # the twin image has only a few big folders (/usr/bin, /usr/lib): allow more per folder
        per = max(a.per_folder, 150) if a.from_twin_image else a.per_folder
        rows = extend_benign_class(srcs, Path(a.out), a.tag, max_files=a.max,
                                   per_folder=per, max_size=int(a.max_mb * 1024 * 1024))
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)
    folders = len({r['folder'] for r in rows})
    print(f"Added {len(rows)} clean binaries from {folders} program folders (tag '{a.tag}')")
    print(f"Benign class now: {manifest_summary(Path(a.out))}")


if __name__ == '__main__':
    main()
