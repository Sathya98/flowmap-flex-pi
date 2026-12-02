"""CPU checks for the bimodal RoboTwin variants (notes/robotwin-bimodal-tasks.md) without the simulator.

- the branch mixin: seed-deterministic coin, forcing keeps the drawn label, probabilities honoured, JSON record;
- every variant source: one draw_branch call, BRANCHES defined, info["info"] keys are object placeholders only;
- the instruction templates: placeholders equal the variant's info keys, no arm / side / order wording;
- the collector helpers (step counter, fallback) and the gate report, on fakes.
"""
import importlib.util
import json
import re
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
RT = ROOT / "third_party" / "RoboTwin"
VARIANTS = {  # task -> placeholders of info["info"]
    "click_bell_either": {"A"},
    "put_two_bottles_dustbin": {"A", "B", "C"},
    "place_empty_cup_sides": {"A", "B"},
    "handover_block_or_direct": set(),
    "move_can_pot_sides": {"A", "B"},
    "blocks_ranking_rgb_anyorder": {"A", "B", "C"},
    # second batch (2026-12-02)
    "place_burger_fries_anyorder": {"A", "B", "C"},
    "place_cans_plasticbox_anyorder": {"A", "B", "C"},
    "place_dual_shoes_anyorder": {"A", "B"},
    "place_a2b_either": {"A", "B"},
    "handover_mic_either": {"A"},
    "stack_bowls_two_anyorder": {"A", "B"},
    "stack_bowls_three_anyorder": {"A"},
    "blocks_ranking_size_anyorder": {"A", "B", "C"},
    "stack_blocks_three_anyorder": {"A", "B", "C"},
}
BANNED = re.compile(r"(?-i:\{[a-z]\})|\bleft\b|\bright\b|\bbeside\b|\bfirst\b|\bthen\b|\bsequential|one by one|"
                    r"\bbefore\b|\bafter\b|\bhand ?over\b|\bpass\b", re.I)
# handover_mic_either: the handover is the goal, so only there "hand over" / "pass" are allowed
BANNED_HANDOVER = re.compile(BANNED.pattern.replace(r"|\bhand ?over\b|\bpass\b", ""), re.I)
BANNED_FOR = {"handover_mic_either": BANNED_HANDOVER}


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bimodal = _load(RT / "envs" / "_bimodal.py", "rt_bimodal")


class _Env(bimodal.BimodalMixin):
    BRANCHES = ("a", "b", "c")

    def __init__(self, force=None):
        self.info = {"info": {}}
        self._init_bimodal(force)


def test_coin_is_a_function_of_the_seed_and_forcing_keeps_the_drawn_label():
    def draw(seed, force=None):
        np.random.seed(seed)
        env = _Env(force)
        return env.draw_branch({"a": 0.2, "b": 0.5, "c": 0.3}, scene={"x": np.float32(0.1)}), env.branch_record

    for seed in range(20):
        lab, rec = draw(seed)
        lab2, rec2 = draw(seed)
        assert lab == lab2 == rec["drawn"] == rec2["drawn"] and not rec["forced"]
        lab_f, rec_f = draw(seed, force="c")
        assert lab_f == "c" and rec_f["forced"] and rec_f["drawn"] == rec["drawn"]
        assert rec_f["p"] == {"a": 0.2, "b": 0.5, "c": 0.3}
    json.dumps(rec)  # record must be serialisable (numpy scalars converted)
    assert isinstance(rec["scene"]["x"], float)


def test_coin_frequencies_match_probabilities():
    np.random.seed(0)
    counts = {"a": 0, "b": 0, "c": 0}
    for _ in range(3000):
        counts[_Env().draw_branch({"a": 0.2, "b": 0.5, "c": 0.3})] += 1
    assert abs(counts["a"] / 3000 - 0.2) < 0.03 and abs(counts["b"] / 3000 - 0.5) < 0.03


def test_bad_force_and_bad_probabilities_raise():
    with pytest.raises(ValueError):
        _Env("zzz")
    with pytest.raises(ValueError):
        _Env().draw_branch({"a": -1, "b": 1, "c": 1})


def test_sigmoid():
    assert bimodal.sigmoid(0) == 0.5 and bimodal.sigmoid(50) > 0.999 and bimodal.sigmoid(-50) < 0.001


@pytest.mark.parametrize("task", sorted(VARIANTS))
def test_variant_source_shape(task):
    src = (RT / "envs" / f"{task}.py").read_text()
    assert f"class {task}(BimodalMixin, Base_Task)" in src
    assert "BRANCHES = " in src and src.count("self.draw_branch(") == 1
    assert "def setup_demo(self, force_branch=None, **kwags)" in src and "self._init_bimodal(force_branch)" in src
    info_line = re.search(r'self\.info\["info"\] = (\{.*?\})\n', src, re.S).group(1)
    keys = set(re.findall(r'"\{([^}]+)\}"', info_line))
    assert keys == VARIANTS[task], (task, keys)
    assert not re.search(r'"\{[a-z]\}"', info_line), "arm placeholders must not be emitted"


@pytest.mark.parametrize("task", sorted(VARIANTS))
def test_instruction_templates(task):
    d = json.load(open(RT / "description" / "task_instruction" / f"{task}.json"))
    assert len(d["seen"]) >= 20 and len(d["unseen"]) >= 6
    for t in d["seen"] + d["unseen"]:
        assert not BANNED_FOR.get(task, BANNED).search(t), (task, t)
        assert set(re.findall(r"\{([^}]+)\}", t)) == VARIANTS[task], (task, t)


def test_step_limits_and_configs():
    import yaml
    lim = yaml.safe_load(open(RT / "task_config" / "_eval_step_limit.yml"))
    for task in VARIANTS:
        assert isinstance(lim.get(task), int) and lim[task] > 0
    for cfg, n, collect in [("bimodal_randomized", 200, True), ("bimodal_clean", 50, True),
                            ("bimodal_probe", 20, False), ("bimodal_probe_render", 5, True)]:
        c = yaml.safe_load(open(RT / "task_config" / f"{cfg}.yml"))
        assert c["episode_num"] == n and c["collect_data"] is collect and c["use_seed"] is False
    assert yaml.safe_load(open(RT / "task_config" / "bimodal_clean.yml"))["domain_randomization"]["cluttered_table"] is False
    assert yaml.safe_load(open(RT / "task_config" / "bimodal_randomized.yml"))["domain_randomization"]["cluttered_table"] is True


def _collector():
    fake = types.ModuleType("collect_data")
    fake.UnStableError = type("UnStableError", (Exception,), {})
    fake.main = lambda **k: None
    fake.run = None
    sys.modules["collect_data"] = fake
    try:
        return _load(RT / "script" / "collect_data_bimodal.py", "rt_collect_bimodal")
    finally:
        sys.modules.pop("collect_data", None)


def test_step_counter_and_fallback():
    col = _collector()

    class Scene:
        def __init__(self):
            self.n = 0

        def step(self):
            self.n += 1

    class Env:
        scene = Scene()
        left_joint_path = [{"position": np.zeros((7, 6))}, {"status": "Fail"}]
        right_joint_path = [{"position": np.zeros((5, 6))}]

    env = Env()
    counter, method = col._install_step_counter(env)
    assert method == "scene.step"
    for _ in range(4):
        env.scene.step()
    assert env.scene.n == 4 and col._episode_steps(env, counter, method) == 4
    assert col._episode_steps(env, counter, None) == 12  # waypoints fallback, both arms
    assert col._install_step_counter(types.SimpleNamespace())[1] is None


def test_gate_report_summary(tmp_path):
    rep = _load(RT / "script" / "bimodal_gate_report.py", "rt_gate_report")
    rows = []
    for i in range(10):
        drawn = "a" if i % 3 else "b"
        ok_b = i != 4
        rows.append({"episode": i, "seed": i, "kept": ok_b, "branch": drawn if ok_b else None, "drawn": drawn,
                     "p": {"a": 0.7, "b": 0.3}, "scene": {},
                     "runs": [{"forced": "a", "ok": True, "steps": 100, "seconds": 3.0, "drawn": drawn, "error": None},
                              {"forced": "b", "ok": ok_b, "steps": 140 if ok_b else None, "seconds": 4.0,
                               "drawn": drawn, "error": None if ok_b else "RuntimeError: plan"}]})
    s = rep.summarise(rows)
    assert s["tries"] == 10 and s["kept"] == 9
    assert s["per_branch"]["a"]["ok_rate"] == 1.0 and s["per_branch"]["b"]["ok_rate"] == 0.9
    assert s["per_branch"]["a"]["mean_steps"] == 100 and s["per_branch"]["b"]["mean_steps"] == 140
    # drawn "b" for i in {0, 3, 6, 9}, "a" otherwise; seed 4 ("a") is not kept
    assert s["realised"] == {"a": 5, "b": 4} and abs(s["gamma"] - 2 * 4 / 9) < 1e-3  # gamma is rounded to 3 dp
    assert s["errors"] == {"RuntimeError": 1}
    assert s["stable"] == 10 and s["pass_rate_stable"] == 0.9
    assert s["per_branch"]["b"]["kinds"] == {"ok": 9, "exception": 1}
    assert s["drawn_all_stable"] == {"a": 6, "b": 4} and s["expected_all_stable"] == {"a": 7.0, "b": 3.0}
    # unstable scenes are left out of every rate; split plan/check failures are classified
    rows.append({"episode": 10, "seed": 10, "kept": False, "runs": [
        {"forced": "a", "ok": False, "steps": None, "seconds": 1.0, "drawn": None, "error": "UnStableError: x"}]})
    rows.append({"episode": 10, "seed": 11, "kept": False, "drawn": "a", "p": {"a": 0.7, "b": 0.3}, "runs": [
        {"forced": "a", "ok": False, "plan_ok": True, "check_ok": False, "steps": 90, "seconds": 2.0,
         "drawn": "a", "error": None}]})
    s = rep.summarise(rows)
    assert s["tries"] == 12 and s["stable"] == 11 and s["per_branch"]["a"]["kinds"] == {"ok": 10, "check_fail": 1}


def test_coin_value_is_recorded_and_decides_the_label():
    for seed in range(30):
        np.random.seed(seed)
        env = _Env()
        lab = env.draw_branch({"a": 0.2, "b": 0.5, "c": 0.3})
        u = env.branch_record["u"]
        assert 0.0 <= u < 1.0 and lab == ("a" if u < 0.2 else "b" if u < 0.7 else "c")


class _PlanEnv(bimodal.BimodalMixin):
    """choose_grasp_pose / planner fakes: contact i plans iff i is in ``reachable``."""
    BRANCHES = ("x", "y")

    def __init__(self, reachable, need_plan=True):
        self.need_plan = need_plan
        self.calls = []
        status = lambda pose: {"status": "Success" if pose[0] in reachable else "Failure"}
        self.robot = types.SimpleNamespace(left_plan_path=status, right_plan_path=status)

    def choose_grasp_pose(self, actor, arm_tag, pre_dis=0.1, contact_point_id=None):
        self.calls.append(contact_point_id)
        i = contact_point_id[0]
        return [i, 0, 0, 1, 0, 0, 0], [i, 0, 0, 1, 0, 0, 0]


def test_first_plannable_contact():
    assert _PlanEnv(reachable={1}).first_plannable_contact(None, "left", [0, 1]) == [1]
    assert _PlanEnv(reachable={0, 1}).first_plannable_contact(None, "right", [0, 1]) == [0]
    assert _PlanEnv(reachable=set()).first_plannable_contact(None, "left", [2, 3]) == [2, 3]
    env = _PlanEnv(reachable=set(), need_plan=False)  # replay phase: no planner queries
    assert env.first_plannable_contact(None, "left", [2, 3]) == [2, 3] and env.calls == []


def test_run_expert_records_plan_check_detail_and_coin():
    col = _collector()

    class Env(bimodal.BimodalMixin):
        BRANCHES = ("a", "b")

        def __init__(self, check):
            self.check = check

        def setup_demo(self, now_ep_num, seed, force_branch=None, **k):
            np.random.seed(seed)
            self.info = {"info": {}}
            self._init_bimodal(force_branch)
            self.plan_success = True

        def play_once(self):
            self.draw_branch({"a": 0.5, "b": 0.5}, scene={"v": np.float64(1.5)})

        def check_success(self):
            return self.check

        def success_detail(self):
            return {"err": np.float32(0.25), "xy": np.array([1.0, 2.0])}

        def close_env(self):
            pass

    ok, rec = col.run_expert(Env(check=False), {}, 0, 7, force_branch="b")
    assert not ok and rec["plan_ok"] is True and rec["check_ok"] is False and rec["branch"] == "b"
    assert rec["detail"] == {"err": 0.25, "xy": [1.0, 2.0]} and 0.0 <= rec["u"] < 1.0
    json.dumps(rec)
    ok, rec = col.run_expert(Env(check=True), {}, 0, 7, force_branch=None)
    assert ok and rec["plan_ok"] and rec["check_ok"]


def test_collection_shards_cover_the_base_configs_with_disjoint_seeds():
    import yaml
    starts = []
    for base, n, total in [("bimodal_randomized", 8, 200), ("bimodal_clean", 2, 50)]:
        ref = yaml.safe_load(open(RT / "task_config" / f"{base}.yml"))
        got = 0
        for k in range(n):
            c = yaml.safe_load(open(RT / "task_config" / f"{base}_s{k}.yml"))
            got += c["episode_num"]
            starts.append(c.pop("seed_start"))
            assert {key: v for key, v in c.items() if key != "episode_num"} == \
                {key: v for key, v in ref.items() if key != "episode_num"}, (base, k)
        assert got == total
    starts.sort()
    gaps = [b - a for a, b in zip(starts, starts[1:])]
    # each shard keeps 25 seeds; 10000 tries is far beyond the worst gate pass rate seen (0.12 in probe 1)
    assert min(gaps) >= 10000 and starts[-1] + 10000 <= 100000  # eval seeds start at 100000 * (1 + seed)


def test_move_records_the_first_failing_call():
    class Base:
        def move(self, action):
            if action == "bad":
                self.plan_success = False
            return self.plan_success

    class Env(bimodal.BimodalMixin, Base):
        BRANCHES = ("a",)

        def play_once(self):
            self.move("ok")
            self.move("bad")  # this line is the failing stage
            self.move("ok")

    env = Env()
    env._init_bimodal()
    env.plan_success = True
    env.play_once()
    src = Path(__file__).read_text().splitlines()
    func, line = env.fail_stage.split(":")
    assert func == "play_once" and "this line is the failing stage" in src[int(line) - 1]
    env._init_bimodal()  # a new seed starts clean
    assert env.fail_stage is None


def _load_variant_with_stubs(task, monkeypatch, utils_ns):
    """Import envs/<task>.py with stub siblings (no simulator): Base_Task = object, utils = ``utils_ns``."""
    pkg = types.ModuleType("stubenvs")
    pkg.__path__ = []
    base = types.ModuleType("stubenvs._base_task")
    base.Base_Task = object
    utils = types.ModuleType("stubenvs.utils")
    utils.__dict__.update(utils_ns)
    sapien = types.ModuleType("sapien")
    sapien.Pose = lambda p, q=None: types.SimpleNamespace(p=np.asarray(p, dtype=float), q=q)
    for name, mod in [("stubenvs", pkg), ("stubenvs._base_task", base), ("stubenvs.utils", utils),
                      ("stubenvs._bimodal", bimodal), ("sapien", sapien)]:
        monkeypatch.setitem(sys.modules, name, mod)
    spec = importlib.util.spec_from_file_location(f"stubenvs.{task}", RT / "envs" / f"{task}.py")
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, f"stubenvs.{task}", mod)
    spec.loader.exec_module(mod)
    return getattr(mod, task)


def test_bottle_placement_keeps_the_near_bottle_off_the_far_path(monkeypatch):
    def rand_pose(xlim, ylim, **k):
        return types.SimpleNamespace(p=np.array([np.random.uniform(*xlim), np.random.uniform(*ylim), 0.74]))

    created = []
    utils_ns = {"np": np, "rand_pose": rand_pose, "ArmTag": str, "Action": tuple,
                "create_actor": lambda *a, **k: created.append((a, k)) or types.SimpleNamespace(pose=a[1] if len(a) > 1 else k.get("pose"))}
    cls = _load_variant_with_stubs("put_two_bottles_dustbin", monkeypatch, utils_ns)
    D = cls.DUSTBIN_XY
    # geometry of the clearance: near bottle on the far bottle's path -> 0; beside it -> its offset
    assert cls.far_path_clearance(D + [0.2, 0.0], D + [0.4, 0.0]) == pytest.approx(0.0)
    assert cls.far_path_clearance(D + [0.4, 0.0], D + [0.2, 0.1]) == pytest.approx(0.1)
    assert cls.far_path_clearance([0.0, 0.0], [0.0, 0.0]) == pytest.approx(0.0)

    class Env(cls):
        def __init__(self):
            pass

        def add_prohibit_area(self, *a, **k):
            pass

        def delay(self, n):
            pass

    Env.scene = None
    xys = []
    for seed in range(40):
        np.random.seed(seed)
        created.clear()
        env = Env()
        env.load_actors()
        bottles = [c[0][1].p[:2] for c in created if c[1].get("modelname") == "114_bottle"]
        assert len(bottles) == 2
        a, b = bottles
        assert np.sum((a - b) ** 2) >= 0.0169
        assert cls.far_path_clearance(a, b) >= cls.MIN_CLEARANCE
        assert max(a[1], b[1]) <= cls.Y_MAX
        xys.append(np.concatenate([a, b]))
    np.random.seed(3)
    created.clear()
    Env().load_actors()
    again = np.concatenate([c[0][1].p[:2] for c in created if c[1].get("modelname") == "114_bottle"])
    assert np.array_equal(again, xys[3])  # a function of the seed
