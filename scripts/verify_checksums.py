"""
Check the shipped models and reference results against SHA256SUMS.

    python scripts/verify_checksums.py            # exit 0 if every file matches
    python scripts/verify_checksums.py --write    # regenerate SHA256SUMS (maintainers only)

SHA256SUMS uses the `sha256sum` format, so `sha256sum -c SHA256SUMS` works too.
"""
import glob
import hashlib
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUMS = os.path.join(ROOT, "SHA256SUMS")
PATTERNS = ["models/*.pt", "reference/*.csv", "configs/*.json"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    if "--write" in sys.argv:
        files = sorted(p for pat in PATTERNS for p in glob.glob(os.path.join(ROOT, pat)))
        with open(SUMS, "w", newline="\n") as f:
            for p in files:
                f.write(f"{sha256(p)}  {os.path.relpath(p, ROOT).replace(os.sep, '/')}\n")
        print(f"wrote {len(files)} entries to SHA256SUMS")
        return
    bad = 0
    lines = [l.split(None, 1) for l in open(SUMS) if l.strip()]
    for digest, rel in lines:
        rel = rel.strip()
        path = os.path.join(ROOT, rel)
        if not os.path.exists(path):
            print(f"MISSING  {rel}")
            bad += 1
        elif sha256(path) != digest:
            print(f"FAILED   {rel}")
            bad += 1
        else:
            print(f"OK       {rel}")
    print(f"{len(lines) - bad} of {len(lines)} files match")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
