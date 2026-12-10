"""Per-setting time per update, diagonal vs off-diagonal microsteps, and memory (timing.sbatch)."""
import json
import re
import statistics
import sys
from pathlib import Path

UPDATES = 8046
root = Path(sys.argv[1])
pat = re.compile(r"\[STEPTIMING\] rank=(\d+) micro=(\d+) step=(\d+) wait_ms=(\d+) fwd_ms=(\d+) bwd_ms=(\d+) "
                 r"post_ms=(\d+) total_ms=(\d+)")
rows = []
for log in sorted(root.glob('*/train_stdout.log')):
    text = log.read_text(errors='replace')
    row = dict(setting=log.parent.name, oom='out of memory' in text.lower())
    per = {}
    for m in pat.finditer(text):
        rank, micro, step, wait, fwd, bwd, post, total = map(int, m.groups())
        per.setdefault(micro, dict(step=step, ranks=[]))['ranks'].append((wait, fwd, bwd, post, total))
    # Ranks run in lockstep: a microstep costs its slowest rank. `step` is the update count before it.
    by_update = {}
    for micro, item in sorted(per.items()):
        cost = [max(r[i] for r in item['ranks']) / 1e3 for i in range(5)]
        by_update.setdefault(item['step'], []).append(cost)
    full = max((len(v) for v in by_update.values()), default=0)
    # Update 1 (step 0) allocates Adam and compiles; the last group is the cut-off start of the next update.
    steady = {u: v for u, v in by_update.items() if u >= 1 and len(v) == full}
    if steady:
        totals = [sum(c[4] for c in micro) for micro in steady.values()]
        work = [c[1] + c[2] for micro in steady.values() for c in micro]
        fast = statistics.median(sorted(work)[:max(1, len(work) // 2)])
        slow = [w for w in work if w > 2 * fast]
        row.update(updates_timed=len(totals), microsteps_per_update=[len(v) for v in steady.values()],
                   s_per_update=[round(t, 1) for t in totals],
                   s_per_update_mean=round(statistics.mean(totals), 1),
                   projected_hours=round(UPDATES * statistics.mean(totals) / 3600, 1),
                   microstep_work_median_s=round(statistics.median(work), 2),
                   microstep_fast_s=round(fast, 2), slow_microsteps=f"{len(slow)}/{len(work)}",
                   slow_microstep_mean_s=round(statistics.mean(slow), 2) if slow else None,
                   microstep_work_sorted_s=[round(w, 2) for w in sorted(work)],
                   data_wait_mean_s=round(statistics.mean(c[0] for micro in steady.values() for c in micro), 3))
    metrics = log.parent / 'train_update_metrics.jsonl'
    lines = [json.loads(l) for l in metrics.read_text().splitlines()] if metrics.exists() else []
    if lines:
        row.update(updates_logged=len(lines), examples=sorted({l['examples'] for l in lines}),
                   peak_allocated_gib=round(max(l['peak_allocated_gib'] for l in lines), 1),
                   peak_reserved_gib=round(max(l['peak_reserved_gib'] for l in lines), 1),
                   loss=[round(l['metrics']['loss']['mean'], 4) for l in lines],
                   grad_norm=[round(l['grad_norm'], 2) for l in lines],
                   last_metrics={k: round(v['mean'], 4) for k, v in lines[-1]['metrics'].items()})
    gpu = log.parent / 'gpu.csv'
    if gpu.exists():
        used = [int(p[2]) for p in ([x.strip() for x in l.split(',')] for l in gpu.read_text().splitlines())
                if len(p) == 3 and p[2].isdigit()]
        if used:
            row['nvidia_smi_mem_max_gib'] = round(max(used) / 1024, 1)
    rows.append(row)
(root / 'summary.json').write_text(json.dumps(rows, indent=2) + '\n')
for row in rows:
    print(json.dumps(row))
