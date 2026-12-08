"""Host-memory probe of the training data path (CPU, no model).

Why: the FM 3-epoch run 30229294 was host-OOM-killed after 15.7 h (step MaxRSS, summed PSS, 701 GB of 700G),
and preview LSD 28853403 the same way after ~20 h at 384G. Host memory grows during a segment. This builds the
training dataset exactly as scripts/train.py does (build_datasets + wrap_latent_cache), iterates it through the
trainer's DataLoader settings (batch 4, 4 persistent workers, prefetch 4, the trainer's sampler) and logs, every
--interval seconds:
  - the job's cgroup v2 memory (memory.current / memory.max, memory.stat: anon, file, file_mapped, shmem,
    active/inactive file, pgscan/pgsteal, and memory.events oom/oom_kill);
  - per process (main + each worker) smaps_rollup: Rss, Pss, Pss_Anon, Pss_File, Pss_Shmem;
  - for worker 0, resident bytes per mapped file group (latent-cache arrays by name, text shards).
Run it under a deliberately small --mem: if the resident file pages cannot be reclaimed at the cgroup limit, the
loader is OOM-killed there; if they can, memory.current plateaus at the limit while pgsteal climbs.

Phases (each with fresh workers; the readers are those of the imported tree, CODE_ROOT in the sbatch):
  stock  - the training path as imported.
  remap  - the same, but each worker drops its memory maps every --remap-every samples (latent-cache memmaps
           and the text-shard safetensors handles are reopened on next use), a candidate fix.
  NAME+freeze - NAME after gc.collect(); gc.freeze() in the parent before the workers fork.
"""
import argparse
import gc
import json
import os
import threading
import time
from collections import defaultdict
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from torch.utils.data import DataLoader

from flexpi.runtime import build_datasets, wrap_latent_cache
from flexpi.utils.samplers import ResumableEpochSampler

CG_KEYS = ("anon", "file", "file_mapped", "file_dirty", "file_writeback", "shmem", "active_anon", "inactive_anon",
           "active_file", "inactive_file", "unevictable", "slab", "kernel", "pgscan", "pgsteal",
           "workingset_refault_file", "pgmajfault")


def cgroup_dirs():
    rel = Path("/proc/self/cgroup").read_text().strip().splitlines()[0].split("::", 1)[-1]
    here = Path("/sys/fs/cgroup" + rel)
    dirs = {"self": here}
    for p in [here, *here.parents]:
        if p.name.startswith("job_"):
            dirs["job"] = p
        elif p.name.startswith("step_"):
            dirs["step"] = p
    return dirs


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


def rollup(pid):
    out = {}
    try:
        for line in open(f"/proc/{pid}/smaps_rollup"):
            p = line.split()
            if len(p) >= 3 and p[2] == "kB":
                out[p[0].rstrip(":")] = int(p[1]) * 1024
    except OSError:
        return None
    return {k: out.get(k, 0) for k in ("Rss", "Pss", "Pss_Anon", "Pss_File", "Pss_Shmem", "Anonymous")}


def children(pid):
    try:
        return [int(c) for c in Path(f"/proc/{pid}/task/{pid}/children").read_text().split()]
    except OSError:
        return []


def rss_by_file(pid, top=14):
    groups, cur = defaultdict(int), None
    try:
        for line in open(f"/proc/{pid}/smaps"):
            first = line.split(None, 1)[0]
            if "-" in first and not first.endswith(":"):
                parts = line.split()
                path = parts[5] if len(parts) > 5 else "[anon]"
                if "/shards/shard_" in path:
                    cur = "text_shards/*.safetensors"
                elif path.endswith(".npy"):
                    cur = "cache:" + Path(path).name
                elif path.startswith("/dev/shm") or "torch_" in path:
                    cur = "shm"
                elif path.startswith("["):
                    cur = path
                else:
                    cur = "other_files"
            elif first == "Rss:":
                groups[cur] += int(line.split()[1]) * 1024
    except OSError:
        return None
    return dict(sorted(groups.items(), key=lambda kv: -kv[1])[:top])


class Remap:
    """Wraps the cached dataset: every `every` samples in a worker, drop the memory maps (reopened lazily)."""

    def __init__(self, ds, every):
        self.ds, self.every, self.n = ds, every, 0

    def __len__(self):
        return len(self.ds)

    def __getattr__(self, name):
        return getattr(self.__dict__["ds"], name)

    def __getitem__(self, i):
        self.n += 1
        if self.every and self.n % self.every == 0:
            self.ds.cache._arrays.clear()
            shards = self.ds.raw_dataset.__dict__.get("_text_shards")
            if shards:
                shards._handles.clear()
        return self.ds[i]


def _oom_first(_):
    # As in the failed run, let the OOM killer take a worker (the main process then logs the error).
    with open("/proc/self/oom_score_adj", "w") as f:
        f.write("1000")


def run_phase(name, ds, args, out, cg):
    sampler = ResumableEpochSampler(dataset=ds, seed=42, batch_size=args.batch_size, num_processes=4)
    sampler.set_epoch(0)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, sampler=sampler, num_workers=args.workers,
                        pin_memory=False, persistent_workers=True, prefetch_factor=4, worker_init_fn=_oom_first)
    state = {"samples": 0, "stop": False, "error": None}
    main = os.getpid()
    freeze = name.endswith("+freeze")
    if freeze:   # as the trainer does before its persistent workers fork
        gc.collect()
        gc.freeze()
    t0 = time.time()

    def monitor():
        k = 0
        while not state["stop"]:
            rec = {"phase": name, "t": round(time.time() - t0, 1), "samples": state["samples"],
                   "cgroup": {lvl: cg_stats(p) for lvl, p in cg.items() if lvl in ("job", "step")},
                   "main": rollup(main)}
            workers = children(main)
            rec["workers"] = {str(w): rollup(w) for w in workers}
            if workers and k % 4 == 0:
                rec["worker0_rss_by_file"] = rss_by_file(workers[0])
            out.write(json.dumps(rec) + "\n")
            out.flush()
            k += 1
            time.sleep(args.interval)

    th = threading.Thread(target=monitor, daemon=True)
    th.start()
    try:
        for batch in loader:
            state["samples"] += int(batch["idx"].shape[0])
            del batch
            if time.time() - t0 > args.seconds:
                break
    except Exception as exc:   # a worker killed by the cgroup OOM killer surfaces here
        state["error"] = f"{type(exc).__name__}: {exc}"
    time.sleep(args.interval + 1)
    state["stop"] = True
    th.join()
    summary = {"phase": name, "end": True, "seconds": round(time.time() - t0, 1), "samples": state["samples"],
               "error": state["error"]}
    out.write(json.dumps(summary) + "\n")
    out.flush()
    print(json.dumps(summary), flush=True)
    del loader
    if freeze:
        gc.unfreeze()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config-name", default="flowmap_robotwin_preview_fm_3ep")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--phases", default="stock,remap")
    ap.add_argument("--seconds", type=float, default=1800)
    ap.add_argument("--interval", type=float, default=15)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--remap-every", type=int, default=256)
    args = ap.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with initialize_config_dir(config_dir=str(Path(__file__).resolve().parents[1] / "configs"), version_base=None):
        cfg = compose(args.config_name)
    torch.set_num_threads(2)
    cg = cgroup_dirs()
    print(json.dumps({k: str(v) for k, v in cg.items()}), flush=True)
    import flexpi
    print("flexpi imported from", flexpi.__file__, flush=True)
    with open(args.output, "a") as out:
        for name in args.phases.split(","):
            train_ds, val_ds = wrap_latent_cache(cfg, *build_datasets(cfg.data))
            ds = Remap(train_ds, args.remap_every) if name.startswith("remap") else train_ds
            run_phase(name, ds, args, out, cg)
            del train_ds, val_ds, ds


if __name__ == "__main__":
    main()
