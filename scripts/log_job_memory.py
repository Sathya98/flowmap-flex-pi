"""Log a running SLURM job's host memory from inside it, by process role (FM 3-epoch host OOM, 2026-12-08).

Attach to a training job without disturbing it:
  srun --jobid=JOB --overlap --ntasks=1 --cpus-per-task=1 --mem=1G python scripts/log_job_memory.py --output OUT.jsonl
Every --interval seconds: the job cgroup's memory.current/max, memory.stat (anon, file, file_mapped, shmem,
active/inactive file, pgscan/pgsteal) and memory.events, and per process in the job (training ranks, their
DataLoader workers, others) smaps_rollup Rss/Pss/Pss_Anon/Pss_File/Pss_Shmem; every 10th record also the resident
bytes per mapped-file group of one rank and one worker. Read-only /proc and /sys reads.
"""
import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

CG_KEYS = ("anon", "file", "file_mapped", "file_dirty", "file_writeback", "shmem", "active_anon", "inactive_anon",
           "active_file", "inactive_file", "unevictable", "slab", "kernel", "sock", "pgscan", "pgsteal",
           "workingset_refault_file", "pgmajfault")


def job_cgroup():
    rel = Path("/proc/self/cgroup").read_text().strip().splitlines()[0].split("::", 1)[-1]
    parts = rel.strip("/").split("/")
    i = parts.index("slurmstepd.scope")
    return Path("/sys/fs/cgroup", *parts[:i + 2])


def cg_stats(path):
    out = {"current": int((path / "memory.current").read_text())}
    mx = (path / "memory.max").read_text().strip()
    out["max"] = None if mx == "max" else int(mx)
    for line in (path / "memory.stat").read_text().splitlines():
        k, v = line.split()
        if k in CG_KEYS:
            out[k] = int(v)
    for line in (path / "memory.events").read_text().splitlines():
        k, v = line.split()
        out["events_" + k] = int(v)
    return out


def pids_in(path):
    out = []
    for f in path.rglob("cgroup.procs"):
        try:
            out += [int(x) for x in f.read_text().split()]
        except OSError:
            pass
    return sorted(set(out))


def proc_info(pid):
    try:
        cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")[:200]
        ppid = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
        out = {}
        for line in open(f"/proc/{pid}/smaps_rollup"):
            p = line.split()
            if len(p) >= 3 and p[2] == "kB":
                out[p[0].rstrip(":")] = int(p[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return {"ppid": ppid, "cmd": cmd, **{k: out.get(k, 0) for k in ("Rss", "Pss", "Pss_Anon", "Pss_File", "Pss_Shmem")}}


def rss_by_file(pid, top=12):
    groups, cur = defaultdict(int), None
    try:
        for line in open(f"/proc/{pid}/smaps"):
            first = line.split(None, 1)[0]
            if "-" in first and not first.endswith(":"):
                parts = line.split()
                path = parts[5] if len(parts) > 5 else "[anon]"
                if "/shards/shard_" in path:
                    cur = "text_shards"
                elif path.endswith(".npy"):
                    cur = "cache:" + Path(path).name
                elif path.startswith("/dev/shm") or "torch_" in path:
                    cur = "shm"
                elif path.startswith("/dev/nvidia") or "nvidia" in path:
                    cur = "nvidia"
                elif path.startswith("["):
                    cur = path
                else:
                    cur = "other_files"
            elif first == "Rss:":
                groups[cur] += int(line.split()[1]) * 1024
    except OSError:
        return None
    return dict(sorted(groups.items(), key=lambda kv: -kv[1])[:top])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--interval", type=float, default=60)
    args = ap.parse_args()
    cg, me, k = job_cgroup(), os.getpid(), 0
    print("job cgroup", cg, flush=True)
    with open(args.output, "a") as out:
        while (cg / "memory.current").exists():
            procs = {p: proc_info(p) for p in pids_in(cg) if p != me}
            procs = {p: v for p, v in procs.items() if v}
            # accelerate launcher -> training ranks -> their DataLoader workers (forked: same cmdline as the rank)
            launchers = [p for p, v in procs.items() if "accelerate.commands.launch" in v["cmd"]]
            ranks = [p for p, v in procs.items() if v["ppid"] in launchers]
            workers = [p for p, v in procs.items() if v["ppid"] in ranks]
            rec = {"time": time.time(), "cgroup": cg_stats(cg),
                   "ranks": {str(p): procs[p] for p in ranks}, "workers": {str(p): procs[p] for p in workers},
                   "other": {str(p): v for p, v in procs.items() if p not in ranks and p not in workers}}
            if k % 10 == 0 and ranks:
                rec["rank0_rss_by_file"] = rss_by_file(ranks[0])
                if workers:
                    rec["worker0_rss_by_file"] = rss_by_file(workers[0])
            out.write(json.dumps(rec) + "\n")
            out.flush()
            k += 1
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
