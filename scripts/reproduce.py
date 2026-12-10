"""
Re-run the final results on their recorded test sets and compare every episode
with the recorded result: the three single-course models, three drones in one
course (three_drone_*), and the three-drone combined field (multi_drone).

    python scripts/reproduce.py                    # everything, full test sets
    python scripts/reproduce.py --quick            # 1 of 8 worker seeds per seed base
    python scripts/reproduce.py --only narrow_channel
    python scripts/reproduce.py --only multi_drone
    python scripts/reproduce.py --only three_drone_scattered_debris
    python scripts/reproduce.py --ablations        # the combined-field ablation rows instead

For every episode (keyed by seed, layout, rep) it compares the verdict (success /
crash / timeout; with three drones success / timeout / all_crashed) exactly, every
numeric column (steps, start distance, closest approach, targets rescued, ...)
within --tol, and every text column (rescue order, rescue steps) exactly, and
prints the largest difference per column. It also recomputes each result's outcome
rates and checks them against configs/final_models.json. Exit code 0 only if
everything matches.

Evaluation is deterministic (noise off, fixed seeds), so on the same software
stack every value should match exactly. Different CPUs or library versions can
shift floating-point results; the printed differences show by how much.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEY = ("seed", "layout", "rep")
SKIP = {"checkpoint", "mode", "split"} | set(KEY)


def _read(path):
    with open(path, newline="") as f:
        return {tuple(r[k] for k in KEY): r for r in csv.DictReader(f)}


def _rates(rows, outcomes):
    n = len(rows)
    return n, {o: sum(r["outcome"] == o for r in rows) / n for o in outcomes}


def _num(v):
    if v in ("True", "False"):
        return float(v == "True")
    return float(v)


def _is_num(v):
    try:
        _num(v)
        return True
    except ValueError:
        return False


def compare(ref, new, tol):
    """Returns (ok, lines)."""
    lines, ok = [], True
    missing = sorted(set(ref) - set(new))
    extra = sorted(set(new) - set(ref))
    if missing or extra:
        ok = False
        lines.append(f"    episode sets differ: {len(missing)} recorded episodes not re-run, "
                     f"{len(extra)} re-run episodes not recorded")
    common = sorted(set(ref) & set(new), key=lambda k: tuple(int(x) for x in k))
    flips = [k for k in common if ref[k]["outcome"] != new[k]["outcome"]]
    if flips:
        ok = False
        lines.append(f"    verdict differs in {len(flips)} of {len(common)} episodes, e.g. "
                     + ", ".join(f"{k}: {ref[k]['outcome']} -> {new[k]['outcome']}" for k in flips[:3]))
    cols = [c for c in next(iter(ref.values())) if c not in SKIP and c != "outcome"
            and c in next(iter(new.values()))]
    for c in cols:
        if not all(_is_num(ref[k][c]) and _is_num(new[k][c]) for k in common):
            n_bad = sum(ref[k][c] != new[k][c] for k in common)
            if n_bad:
                ok = False
            lines.append(f"    {c:10s} {'identical' if not n_bad else f'differs in {n_bad} episodes'}"
                         " (text, compared exactly)")
            continue
        diffs = [abs(_num(new[k][c]) - _num(ref[k][c])) for k in common]
        worst = max(diffs) if diffs else 0.0
        n_bad = sum(d > tol for d in diffs)
        if n_bad:
            ok = False
        lines.append(f"    {c:10s} max |diff| {worst:.6g}" + (f"  ({n_bad} episodes over tol {tol})" if n_bad else ""))
    lines.append(f"    {len(common)} episodes compared, {len(flips)} verdict differences")
    return ok, lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="one result name from configs/final_models.json")
    ap.add_argument("--ablations", action="store_true",
                    help="re-run the combined-field ablation rows instead of the final results")
    ap.add_argument("--quick", action="store_true", help="first worker seed of each seed base only")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tol", type=float, default=1e-3,
                    help="largest allowed difference in a numeric column (CSV values are rounded "
                         "to 3 decimals)")
    ap.add_argument("--keep", default=None, help="directory to keep the re-run CSVs in")
    args = ap.parse_args()

    allcfg = json.load(open(os.path.join(ROOT, "configs", "final_models.json")))
    cfg = {**allcfg["models"], **allcfg.get("ablations", {})}
    if args.only:
        names = [args.only]
    else:
        names = list(allcfg["ablations"] if args.ablations else allcfg["models"])
    out_dir = args.keep or tempfile.mkdtemp(prefix="reproduce_")
    os.makedirs(out_dir, exist_ok=True)
    all_ok = True
    for name in names:
        c = cfg[name]
        print(f"\n== {name}  ({c['model']})", flush=True)
        ref_all, new_all = [], []
        for base, ref_path in zip(c["seed_bases"], c["reference"]):
            out = os.path.join(out_dir, f"{name}_s{base}.csv")
            ev = os.path.basename(c["evaluator"])
            multi = ev in ("evaluate_multi.py", "evaluate_course_multi.py")
            cmd = [sys.executable, os.path.join(ROOT, c["evaluator"])]
            if ev == "evaluate_course_multi.py":
                cmd += ["--ck", os.path.join(ROOT, c["model"])]
            elif not multi:
                cmd.append(os.path.join(ROOT, c["model"]))
            cmd += [*c["evaluate_args"], "--seed-base", str(base),
                    "--workers", str(args.workers), "--out", out]
            if args.quick:
                cmd += ["--seeds" if multi else "--n-seeds", "1"]
            r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
            if r.returncode != 0 or not os.path.exists(out):
                print(r.stdout[-2000:], r.stderr[-2000:])
                print(f"  seed base {base}: {os.path.basename(c['evaluator'])} FAILED "
                      f"(exit {r.returncode})")
                all_ok = False
                continue
            ref, new = _read(os.path.join(ROOT, ref_path)), _read(out)
            if args.quick:
                ref = {k: v for k, v in ref.items() if int(k[0]) == base}
            ok, lines = compare(ref, new, args.tol)
            all_ok &= ok
            print(f"  seed base {base}: {'MATCH' if ok else 'DIFFERENT'}")
            print("\n".join(lines))
            ref_all += list(ref.values())
            new_all += list(new.values())
        if not new_all:
            continue
        outcomes = [o for o in c["expected"] if o != "n"]
        n_r, rr = _rates(ref_all, outcomes)
        n_n, rn = _rates(new_all, outcomes)
        line = "  ".join(f"{o} {rn[o]:.1%} (recorded {rr[o]:.1%})" for o in rn)
        print(f"  rates over {n_n} episodes: {line}")
        if not args.quick:
            exp = c["expected"]
            bad = [o for o in outcomes if abs(rn[o] - exp[o]) > 5e-5]
            if n_n != exp["n"] or bad:
                all_ok = False
                print(f"  expected n {exp['n']}, " + ", ".join(f"{o} {exp[o]:.2%}" for o in exp if o != "n")
                      + "  -> MISMATCH")
            else:
                print(f"  matches the reported result: success {exp['success']:.1%} over n {exp['n']}")
    print(f"\nre-run CSVs in {out_dir}")
    print("ALL MATCH" if all_ok else "SOME RESULTS DIFFER (see above)")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
