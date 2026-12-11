"""RoboTwin data collection for the bimodal task variants, with the both-branch gate.

Same two phases as ``script/collect_data.py`` (whose ``main`` is reused: config loading, embodiment, save path,
then ``run``), with one change in phase 1: a seed is kept only if the expert plans and succeeds under *every*
forced branch of the task (``GATE_BRANCHES``, default all of ``BRANCHES``). The trajectory saved for the seed is the
one of the branch the coin drew (the coin is a deterministic function of the seed, so it is the same in every forced
run); if the drawn branch is outside the gate set, one more run with the coin records it. Every seed, kept or not,
appends a line to ``gate.jsonl``: per branch plan/success, simulator steps (the counterfactual episode length of
that branch), seconds, and the coin's record (drawn branch, p, scene variables). Phase 2 (rendering, HDF5,
instructions) is the base behaviour.

    python script/collect_data_bimodal.py <task_name> <task_config>
    BIMODAL_GATE=none  → no gate (base behaviour plus the record)      BIMODAL_FAIL_FAST=0 → run every branch
    even after one failed (default stops at the first failure)

Design and task list: faster-wams/notes/robotwin-bimodal-tasks.md.
"""
import sys

sys.path.append("./")
sys.path.append("./script")

import json
import os
import time
import traceback

import collect_data as base  # noqa: E402  (script/collect_data.py; cwd must be the RoboTwin root)


def _jsonable(x):
    """numpy scalars/arrays → plain JSON values (without importing the envs package, which pulls in the simulator)."""
    def default(o):
        if hasattr(o, "tolist"):
            return o.tolist()
        if hasattr(o, "item"):
            return o.item()
        return str(o)
    return json.loads(json.dumps(x, default=default))

GATE_FILE = "gate.jsonl"


def _install_step_counter(env):
    """Count simulator steps during play_once by wrapping scene.step (falls back to planned waypoints)."""
    counter = {"n": 0}
    scene = getattr(env, "scene", None)
    if scene is None:
        return counter, None
    orig = scene.step

    def counting_step(*a, **k):
        counter["n"] += 1
        return orig(*a, **k)

    try:
        scene.step = counting_step
    except (AttributeError, TypeError):
        return counter, None
    return counter, "scene.step"


def _episode_steps(env, counter, method):
    if method == "scene.step":
        return int(counter["n"])
    n = 0  # fallback: planned waypoints of both arms (simultaneous moves count twice)
    for path in (getattr(env, "left_joint_path", []), getattr(env, "right_joint_path", [])):
        for seg in path:
            try:
                n += int(seg["position"].shape[0])
            except Exception:
                pass
    return n


def run_expert(TASK_ENV, args, ep_idx, seed, force_branch):
    """One scripted-expert run of a seed under a forced branch (None = the coin). Returns (ok, record)."""
    t0 = time.time()
    rec = {"forced": force_branch, "ok": False, "plan_ok": None, "check_ok": None, "detail": None, "steps": None,
           "steps_method": None, "seconds": None, "drawn": None, "branch": None, "u": None, "p": None,
           "scene": None, "error": None, "fail_stage": None}
    try:
        TASK_ENV.setup_demo(now_ep_num=ep_idx, seed=seed, force_branch=force_branch, **args)
        counter, method = _install_step_counter(TASK_ENV)
        TASK_ENV.play_once()
        rec["plan_ok"] = bool(TASK_ENV.plan_success)
        rec["check_ok"] = bool(TASK_ENV.check_success())
        rec["ok"] = rec["plan_ok"] and rec["check_ok"]
        try:
            detail = getattr(TASK_ENV, "success_detail", None)
            rec["detail"] = _jsonable(detail()) if detail is not None else None
        except Exception as e:
            rec["detail"] = {"error": f"{type(e).__name__}: {e}"}
        rec["steps"] = _episode_steps(TASK_ENV, counter, method)
        rec["steps_method"] = method or "waypoints"
    except Exception as e:  # UnStableError and planner errors alike: the seed fails this branch
        rec["error"] = f"{type(e).__name__}: {e}"
        # line of play_once that raised (e.g. a grasp pose of None), same format as the planner's fail_stage
        frames = [f for f in traceback.extract_tb(e.__traceback__) if f.name == "play_once"]
        if frames:
            rec["fail_stage"] = f"play_once:{frames[-1].lineno}"
        if not isinstance(e, base.UnStableError):
            traceback.print_exc()
    finally:
        br = getattr(TASK_ENV, "branch_record", None) or {}
        rec.update(drawn=br.get("drawn"), branch=br.get("branch"), u=br.get("u"), p=br.get("p"),
                   scene=br.get("scene"))
        if rec["fail_stage"] is None:
            rec["fail_stage"] = getattr(TASK_ENV, "fail_stage", None)
        rec["seconds"] = round(time.time() - t0, 1)
        try:
            TASK_ENV.close_env()
        except Exception:
            pass
    return rec["ok"], rec


def _read_seeds(save_path):
    p = os.path.join(save_path, "seed.txt")
    if not os.path.exists(p):
        return []
    with open(p) as f:
        return [int(s) for s in f.read().split()]


def _write_seeds(save_path, seeds):
    with open(os.path.join(save_path, "seed.txt"), "w") as f:
        for s in seeds:
            f.write("%s " % s)


def run(TASK_ENV, args):
    # stock tasks have no BRANCHES: no gate, one coin-free expert run per seed (script/collect_data.py's phase 1)
    branches = list(getattr(TASK_ENV, "BRANCHES", ()))
    gate = list(getattr(TASK_ENV, "GATE_BRANCHES", None) or branches)
    if os.environ.get("BIMODAL_GATE", "all") == "none":
        gate = []
    fail_fast = os.environ.get("BIMODAL_FAIL_FAST", "1") != "0"
    # probes only: stop phase 1 after this many seeds tried in this run (0 = no cap; collection runs leave it unset).
    # Probe 28820423 kept retrying a collapsed variant (0 kept in 132 tries) until the job was cancelled.
    max_tries = int(os.environ.get("BIMODAL_MAX_TRIES", "0"))
    save_path = args["save_path"]
    os.makedirs(save_path, exist_ok=True)
    gate_path = os.path.join(save_path, GATE_FILE)
    print(f"Task Name: \033[34m{args['task_name']}\033[0m  branches={branches}  gate={gate or 'none'}  "
          f"episodes={args['episode_num']}  save_path={save_path}")

    # =========== Phase 1: seeds + trajectories, gated ===========
    if not args["use_seed"]:
        args["need_plan"] = True
        seed_list = _read_seeds(save_path)
        suc_num = len(seed_list)
        # seed_start (task config key, default 0): collection shards use disjoint seed ranges below the eval
        # harness's 100000 * (1 + seed), so shards can run in parallel and never share a scene with evaluation
        epid = max(seed_list) + 1 if seed_list else int(args.get("seed_start", 0))
        fail_num, tries = 0, 0
        if seed_list:
            print(f"Exist seed file, Start from: {epid} / {suc_num}")
        while suc_num < args["episode_num"]:
            if max_tries and tries >= max_tries:
                print(f"[bimodal] BIMODAL_MAX_TRIES: stopping after {tries} tries with {suc_num} / "
                      f"{args['episode_num']} seeds kept")
                break
            tries += 1
            record = {"episode": suc_num, "seed": epid, "runs": [], "kept": False}
            ok_all, saved = True, False
            for b in gate:
                ok, rec = run_expert(TASK_ENV, args, suc_num, epid, force_branch=b)
                record["runs"].append(rec)
                if ok and rec["drawn"] == b:
                    TASK_ENV.save_traj_data(suc_num)
                    saved = True
                ok_all = ok_all and ok
                if not ok_all and fail_fast:
                    break
            if ok_all and not saved:  # the coin's branch is outside the gate set (or no gate): record it
                ok, rec = run_expert(TASK_ENV, args, suc_num, epid, force_branch=None)
                record["runs"].append(rec)
                ok_all = ok_all and ok
                if ok:
                    TASK_ENV.save_traj_data(suc_num)
            coin = next((r for r in record["runs"] if r["drawn"] is not None), None)
            if coin is not None:
                record.update(drawn=coin["drawn"], u=coin.get("u"), p=coin["p"], scene=coin["scene"])
                record["steps_by_branch"] = {r["forced"]: r["steps"] for r in record["runs"]
                                             if r["forced"] is not None and r["ok"]}
            if ok_all:
                record["kept"] = True
                record["branch"] = record.get("drawn")
                seed_list.append(epid)
                suc_num += 1
                print(f"simulate data episode {suc_num - 1} success! (seed = {epid}, branch = {record['branch']})")
            else:
                fail_num += 1
                bad = [r["forced"] for r in record["runs"] if not r["ok"]]
                print(f"simulate data episode {suc_num} fail! (seed = {epid}, failed branches = {bad})")
            with open(gate_path, "a") as f:
                f.write(json.dumps(record) + "\n")
            epid += 1
            _write_seeds(save_path, seed_list)
        print(f"\nComplete simulation, failed \033[91m{fail_num}\033[0m times / {epid} tries \n")
    else:
        print("\033[93m" + "Use Saved Seeds List".center(30, "-") + "\033[0m")
        seed_list = _read_seeds(save_path)

    # =========== Phase 2: replay with rendering, HDF5, instructions (base behaviour) ===========
    if args["collect_data"]:
        print("\033[93m" + "[Start Data Collection]" + "\033[0m")
        args["need_plan"] = False
        args["render_freq"] = 0
        args["save_data"] = True
        clear_cache_freq = args["clear_cache_freq"]

        def exist_hdf5(idx):
            return os.path.exists(os.path.join(save_path, "data", f"episode{idx}.hdf5"))

        n_eps = min(args["episode_num"], len(seed_list))  # fewer only if phase 1 hit BIMODAL_MAX_TRIES
        # skip_episodes.json {"<idx>": {"seed": ..., "reason": ...}}: episodes whose replay hangs deterministically
        # (28828791 and resume 28866723 stopped at the same frame of the same seed; written by
        # scripts/slurm/robotwin_bimodal_fix.sbatch). They are never rendered, so the shard keeps fewer episodes
        # and the numbering has a gap; downstream code must iterate the HDF5 files, not range(episode_num).
        skip_file = os.path.join(save_path, "skip_episodes.json")
        skip = set()
        if os.path.exists(skip_file):
            with open(skip_file) as f:
                skip = {int(k) for k in json.load(f)}
            print(f"[bimodal] skipping episodes {sorted(skip)} ({skip_file})")
        for episode_idx in range(n_eps):
            if exist_hdf5(episode_idx) or episode_idx in skip:
                continue
            print(f"\033[34mTask name: {args['task_name']}\033[0m")
            TASK_ENV.setup_demo(now_ep_num=episode_idx, seed=seed_list[episode_idx], force_branch=None, **args)
            traj_data = TASK_ENV.load_tran_data(episode_idx)
            args["left_joint_path"] = traj_data["left_joint_path"]
            args["right_joint_path"] = traj_data["right_joint_path"]
            TASK_ENV.set_path_lst(args)
            info_file_path = os.path.join(save_path, "scene_info.json")
            if not os.path.exists(info_file_path):
                with open(info_file_path, "w", encoding="utf-8") as file:
                    json.dump({}, file, ensure_ascii=False)
            with open(info_file_path, "r", encoding="utf-8") as file:
                info_db = json.load(file)
            info = TASK_ENV.play_once()
            info_db[f"episode_{episode_idx}"] = info
            with open(info_file_path, "w", encoding="utf-8") as file:
                json.dump(info_db, file, ensure_ascii=False, indent=4)
            TASK_ENV.close_env(clear_cache=((episode_idx + 1) % clear_cache_freq == 0))
            TASK_ENV.merge_pkl_to_hdf5_video()
            TASK_ENV.remove_data_cache()
            assert TASK_ENV.check_success(), "Collect Error"
        instr_dir = os.path.join(save_path, "instructions")
        all_instr_present = os.path.isdir(instr_dir) and all(
            os.path.exists(os.path.join(instr_dir, f"episode{i}.json")) for i in range(n_eps) if i not in skip)
        if all_instr_present:
            print(f"\033[93m[Instructions] all {args['episode_num']} episode json files already present in "
                  f"{instr_dir} — skipping regeneration\033[0m")
        else:
            command = (f"cd description && bash gen_episode_instructions.sh {args['task_name']} "
                       f"{args['task_config']} {args['language_num']}")
            os.system(command)


if __name__ == "__main__":
    from test_render import Sapien_TEST
    Sapien_TEST()
    import torch.multiprocessing as mp
    mp.set_start_method("spawn", force=True)
    from argparse import ArgumentParser
    parser = ArgumentParser()
    parser.add_argument("task_name", type=str)
    parser.add_argument("task_config", type=str)
    cli = parser.parse_args()
    base.run = run  # main() resolves `run` from its module globals
    base.main(task_name=cli.task_name, task_config=cli.task_config)
