"""Summarise gate.jsonl files written by script/collect_data_bimodal.py (gates G0/G1/G4 of the plan).

    python script/bimodal_gate_report.py <dir> [<dir> ...] [--out report.md]

<dir> is a collector save path (contains gate.jsonl) or a parent of several (searched two levels deep).
Per task and config: tries, kept seeds, plan/success rate per forced branch, realised branch counts and
modal balance gamma = 2*min/(sum) over the two most frequent modes, mean simulator steps per branch (the
counterfactual episode length), seconds per expert run, and for scene-dependent tasks the realised rate per bin of
the coin's probability.
"""
import argparse
import collections
import glob
import json
import os
import statistics


def load(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def failure_kind(r):
    """ok | unstable (scene rejected before the expert ran, as in stock RoboTwin) | exception | plan_fail |
    check_fail | failed (records written before plan_ok/check_ok were split)."""
    if r.get("ok"):
        return "ok"
    err = r.get("error") or ""
    if err.startswith("UnStableError"):
        return "unstable"
    if err:
        return "exception"
    if r.get("plan_ok") is False:
        return "plan_fail"
    if r.get("check_ok") is False:
        return "check_fail"
    return "failed"


def summarise(rows):
    runs = [r for rec in rows for r in rec["runs"]]
    stable = [rec for rec in rows if rec["runs"] and failure_kind(rec["runs"][0]) != "unstable"]
    per_branch = collections.defaultdict(lambda: {"n": 0, "ok": 0, "steps": [], "sec": [],
                                                  "kinds": collections.Counter(),
                                                  "stages": collections.Counter()})
    for r in runs:
        b = r["forced"] if r["forced"] is not None else "coin"
        d = per_branch[b]
        kind = failure_kind(r)
        if kind == "unstable":
            continue
        d["n"] += 1
        d["ok"] += int(r["ok"])
        d["kinds"][kind] += 1
        if kind != "ok" and r.get("fail_stage"):
            d["stages"][f"{kind}@{r['fail_stage']}"] += 1
        if r["ok"] and r["steps"] is not None:
            d["steps"].append(r["steps"])
        if r["seconds"] is not None:
            d["sec"].append(r["seconds"])
    # coin audit over every stable scene (kept or not): the gate must not be what shapes the drawn labels
    drawn_all = collections.Counter(rec.get("drawn") for rec in stable if rec.get("drawn") is not None)
    expected_all = collections.defaultdict(float)
    var_first = 0.0
    labels = None
    for rec in stable:
        p = rec.get("p")
        if p:
            labels = labels or sorted(p)
            for b, x in p.items():
                expected_all[b] += x
            var_first += p[labels[0]] * (1 - p[labels[0]])
    z_first = None
    if labels and len(labels) == 2 and var_first > 0:
        z_first = round((drawn_all[labels[0]] - expected_all[labels[0]]) / var_first ** 0.5, 2)
    kept = [rec for rec in rows if rec.get("kept")]
    realised = collections.Counter(rec["branch"] for rec in kept)
    top = realised.most_common(2)
    gamma = (2 * top[1][1] / (top[0][1] + top[1][1])) if len(top) == 2 else 0.0
    # realised rate vs the coin's p, binned (scene-dependent tasks)
    bins = collections.defaultdict(lambda: [0, 0])
    for rec in kept:
        p = rec.get("p") or {}
        if rec.get("branch") in p and len(p) == 2:
            first = sorted(p)[0]
            pf = p[first]
            k = min(int(pf * 5), 4)
            bins[k][0] += int(rec["branch"] == first)
            bins[k][1] += 1
    errors = collections.Counter((r["error"] or "").split(":")[0] for r in runs if r["error"])
    return {
        "tries": len(rows), "kept": len(kept), "stable": len(stable),
        "pass_rate_stable": round(sum(bool(rec.get("kept")) for rec in stable) / len(stable), 3) if stable else None,
        "per_branch": {b: {"runs": d["n"], "ok_rate": round(d["ok"] / d["n"], 3) if d["n"] else None,
                           "mean_steps": round(statistics.mean(d["steps"]), 1) if d["steps"] else None,
                           "mean_sec": round(statistics.mean(d["sec"]), 1) if d["sec"] else None,
                           "kinds": dict(d["kinds"]), "fail_stages": dict(d["stages"])}
                       for b, d in sorted(per_branch.items())},
        "drawn_all_stable": dict(drawn_all),
        "expected_all_stable": {b: round(x, 1) for b, x in sorted(expected_all.items())},
        "z_first_label": z_first,
        "realised": dict(realised), "gamma": round(gamma, 3),
        "rate_by_p_bin": {f"p in [{k/5:.1f},{(k+1)/5:.1f})": f"{v[0]}/{v[1]}" for k, v in sorted(bins.items())},
        "errors": dict(errors),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    files = []
    for d in a.dirs:
        files += glob.glob(os.path.join(d, "gate.jsonl")) + glob.glob(os.path.join(d, "*", "gate.jsonl")) \
            + glob.glob(os.path.join(d, "*", "*", "gate.jsonl"))
    lines = ["# bimodal gate report", ""]
    for f in sorted(set(files)):
        s = summarise(load(f))
        name = os.path.relpath(os.path.dirname(f), os.path.commonpath(a.dirs) if len(a.dirs) > 1 else a.dirs[0])
        lines.append(f"## {name}")
        lines.append(f"tries {s['tries']}, stable scenes {s['stable']}, kept {s['kept']}, "
                     f"all-branch pass rate over stable scenes {s['pass_rate_stable']} (G0: >= 0.9), "
                     f"realised {s['realised']}, gamma {s['gamma']}")
        lines.append(f"coin audit over stable scenes: drawn {s['drawn_all_stable']}, expected from p "
                     f"{s['expected_all_stable']}, z of first label {s['z_first_label']}")
        lines.append("")
        lines.append("| branch | runs (stable) | ok rate | failure kinds | where (kind@function:line) | mean steps | mean s/run |")
        lines.append("|---|---:|---:|---|---|---:|---:|")
        for b, d in s["per_branch"].items():
            kinds = {k: v for k, v in d["kinds"].items() if k != "ok"}
            stages = d.get("fail_stages") or {}
            lines.append(f"| {b} | {d['runs']} | {d['ok_rate']} | {kinds or '-'} | {stages or '-'} | {d['mean_steps']} "
                         f"| {d['mean_sec']} |")
        if s["rate_by_p_bin"]:
            lines.append("")
            lines.append("realised rate of the alphabetically first branch per bin of its p: " + str(s["rate_by_p_bin"]))
        if s["errors"]:
            lines.append("")
            lines.append("errors: " + str(s["errors"]))
        lines.append("")
    text = "\n".join(lines)
    print(text)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text)


if __name__ == "__main__":
    main()
