"""Host memory of this SLURM job, for the per-update log (cgroup v2 memory of the whole job on this node).

Added after the FM 3-epoch run 30229294 was host-OOM-killed after 15.7 h with no trend on record (2026-12-08):
``host_job_gib`` is what the job's memory limit is enforced against; ``host_anon_gib`` is process memory,
``host_file_gib`` page cache charged to the job (``host_file_mapped_gib`` of it mapped into processes),
``host_shmem_gib`` shared memory (DataLoader batches in flight). Empty outside a SLURM cgroup v2 job.
"""
from pathlib import Path

_CGROUP = None


def job_cgroup():
    global _CGROUP
    if _CGROUP is None:
        try:
            rel = Path("/proc/self/cgroup").read_text().strip().splitlines()[0].split("::", 1)[-1]
            parts = rel.strip("/").split("/")
            i = parts.index("slurmstepd.scope")
            _CGROUP = Path("/sys/fs/cgroup", *parts[:i + 2])
            if not (_CGROUP / "memory.current").exists():
                _CGROUP = False
        except (OSError, ValueError, IndexError):
            _CGROUP = False
    return _CGROUP or None


def host_memory_gib():
    cg = job_cgroup()
    if cg is None:
        return {}
    try:
        out = {"host_job_gib": int((cg / "memory.current").read_text()) / 2**30}
        stat = dict(line.split() for line in (cg / "memory.stat").read_text().splitlines())
        for key in ("anon", "file", "file_mapped", "shmem"):
            out[f"host_{key}_gib"] = int(stat[key]) / 2**30
    except (OSError, KeyError, ValueError):
        return {}
    return out
