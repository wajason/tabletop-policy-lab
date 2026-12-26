# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26"]
# ///
"""One entry point for everything in this repository.

    uv run reproduce.py            recompute every result from the recorded episodes             (any computer, no GPU)
    uv run reproduce.py eval       repeat the final evaluation, 256 episodes per task            (Linux, NVIDIA RTX GPU)
    uv run reproduce.py compare    repeat the comparison of the three policy models, both tasks  (Linux, NVIDIA RTX GPU)
    uv run reproduce.py train      everything from scratch: record, verify, train, evaluate      (Linux, NVIDIA RTX GPU)

Add --dry-run to print the commands without running them. An interrupted run continues where it stopped.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
TASKS = {  # task: (evaluation file, policy folder, name in the output)
    "cutlery": ("cutlery_arrangement", "cutlery", "Cutlery arrangement"),
    "sequence": ("toy_color_sequence", "sequence", "Two blocks in order"),
}
MODELS = {"dp": "Diffusion Policy", "act": "ACT", "smolvla": "SmolVLA"}  # policy folders: checkpoints/<task>, <task>_act, <task>_smolvla


# ---- check: recompute the numbers from the logged episodes -------------------------------------------------------
def numbers() -> list[tuple[str, str, str]]:
    """[(section, name, value)], everything computed from results/."""
    sys.path.insert(0, str(ROOT / "scripts/cp"))
    from compare_paired import compare, outcomes
    from evaluation_card import card
    from sequence_report import report as sequence_report
    from stats import wilson

    out: list[tuple[str, str, str]] = []

    def add(section, name, value):
        out.append((section, name, str(value)))

    def share(k, n):
        lo, hi = wilson(k, n)
        return f"{k}/{n} = {100 * k / n + 1e-9:.1f}%  [{100 * lo:.1f}, {100 * hi:.1f}]"

    def log(name):
        o = outcomes(RESULTS / name)
        return sum(o.values()), len(o)

    def paired(section, name, a, b):
        c = compare(outcomes(RESULTS / a), outcomes(RESULTS / b))
        add(section, name, f"{c['a']} -> {c['b']} of {c['n']}, exact McNemar p = {c['p']:.2g}")

    cam = lambda tag: (RESULTS / f"camera/{tag}/trace.npz", RESULTS / f"camera/{tag}/rollout.jsonl")  # noqa: E731
    f = lambda x: f"{x['k']}/{x['n']}"  # noqa: E731

    s = "Final result (simulator of 14 December, seed 42, 256 episodes)"
    for tag, title in (("cutlery", TASKS["cutlery"][2]), ("sequence", TASKS["sequence"][2]), ("pick", "Instructed pick: block released and at rest")):
        if (RESULTS / f"camera/n42_{tag}/rollout.jsonl").exists():
            add(s, title, share(*log(f"camera/n42_{tag}/rollout.jsonl")))
    q = sequence_report(*reversed(cam("n42_sequence"))) if cam("n42_sequence")[1].exists() else {"outcomes": {}, "by_pair": {}, "by_wording": {}}
    s = "Two blocks in order: outcome of the 256 final episodes"
    for k, name in (("wrong_order", "Second block first"), ("third_block", "Block that is not named in the box"), ("not_put_down", "Both in the box, not released or not at rest"),
                    ("only_first", "Only the first block in the box"), ("none_in_box", "No block in the box")):
        if k in q["outcomes"]:
            add(s, name, q["outcomes"][k])
    for k, v in q["by_pair"].items():
        add(s, "Order " + k, share(v["success"], v["runs"]))
    for k, v in q["by_wording"].items():
        add(s, "Blocks referred to by " + k, share(v["success"], v["runs"]))
    s = "Three policy models (simulator of 14 December, seed 7, the same starts for every model)"
    for task, (_, _, title) in TASKS.items():
        if not all((RESULTS / f"camera/n7_{task}_{m}/rollout.jsonl").exists() for m in MODELS):
            continue
        for m, name in MODELS.items():
            add(s, f"{title}: {name}", share(*log(f"camera/n7_{task}_{m}/rollout.jsonl")))
        for m in ("act", "smolvla"):
            paired(s, f"{title}: {MODELS[m]} -> Diffusion Policy", f"camera/n7_{task}_{m}/rollout.jsonl", f"camera/n7_{task}_dp/rollout.jsonl")
    s = "Program that demonstrates two blocks in order"
    k = [json.loads(x)["success"] for x in (RESULTS / "demonstrator/sequence_v6.jsonl").open(encoding="utf-8")]
    add(s, "128 attempts, seed 42041", share(sum(k), len(k)))

    s = "Earlier simulator version of 27 November (seed 42, 256 episodes; the sections below also use it)"
    for task, title in (("cutlery", "Cutlery arrangement"), ("pick", "Instructed pick")):
        add(s, title, share(*log(f"camera/f42_{task}/rollout.jsonl")))

    c, p = card(*cam("f42_cutlery"), RESULTS / "data/cutlery_starts_round1.csv"), card(*cam("f42_pick"))
    s = "Metrics of the final cutlery policy"
    for key, name in (("first_grasp", "First grasp holds"), ("lifted", "Lifted"), ("placed", "Placed")):
        add(s, f"{name}: fork, knife", f"{f(c['fork'][key])}, {f(c['knife'][key])}")
    add(s, "Two pieces grasped at once", f(c["double_pick"]))
    add(s, "Kept while carried", f(c["retained"]))
    add(s, "Fork placement error, median / 95%", f"{c['fork']['error_cm']['median']:.2f} / {c['fork']['error_cm']['p95']:.2f} cm")
    add(s, "Plate moved more than 1 cm / 3 cm", f"{c['plate_cm']['over_1cm']['k']} / {c['plate_cm']['over_3cm']['k']}")
    add(s, "Time of a success, median / 95%", f"{c['seconds']['median']:.2f} / {c['seconds']['p95']:.2f} s")
    s = "Metrics of the final pick policy"
    for key, name in (("right_block_first", "Named block taken first"), ("target_first_grasp", "First grasp holds"), ("target_lifted", "Lifted"),
                      ("target_placed", "Placed in the box"), ("others_untouched", "Other blocks not moved"), ("retained", "Kept while carried")):
        add(s, name, f(p[key]))
    add(s, "Time of a success, median / 95%", f"{p['seconds']['median']:.2f} / {p['seconds']['p95']:.2f} s")

    s = "Success by coverage of the start (cutlery, areas 3 cm wider, seed 7)"
    for tag, starts, name in (("s3_dp_aux_beyond", "round1", "Final policy"), ("t2_cutlery_beyond", "round1", "Second-round policy, same groups")):
        v = card(*cam(tag), RESULTS / f"data/cutlery_starts_{starts}.csv")["coverage"]
        for k in ("in distribution", "joint gap", "outside"):
            add(s, f"{name}: {k}", share(v[k]["k"], v[k]["n"]))

    s = "First against second round of demonstrations (seed 7, same starts)"
    for a, b, name in (("s2_dp_aux_nas8", "t2_cutlery_public", "Cutlery, public areas"), ("s3_dp_aux_beyond", "t2_cutlery_beyond", "Cutlery, areas 3 cm wider"),
                       ("s2_pick_lang_nas8", "t2_pick_lang2", "Instructed pick"), ("s1_pick_nolang", "s1_pick_lang", "Pick, without -> with the text")):
        paired(s, name, f"camera/{a}/rollout.jsonl", f"camera/{b}/rollout.jsonl")

    s = "Demonstrations decide (object positions as input, seed 7, 256 episodes)"
    for n, name in (("b0", "Original demonstrator and configuration"), ("b1", "Original demonstrator, wider area"), ("k2", "Demonstrator v4"), ("n2", "v5"), ("n2d", "v5, hand pushed"),
                    ("n3", "v6, first version"), ("n5", "v6"), ("n5d", "v6, hand pushed"), ("n6", "v6b"), ("n6d", "v6b, hand pushed (used for the images)")):
        add(s, name, share(*log(f"lowdim/cutlery_{n}.jsonl")))
    s = "The program that demonstrates (256 attempts on starts that no decision used: wider area, public area)"
    for v, name in (("v1", "v1, the original"), ("v2", "v2"), ("v3", "v3"), ("v4", "v4"), ("v5", "v5"), ("v6", "v6"), ("v6b", "v6b (used)")):
        k = [sum(json.loads(x)["success"] for x in (RESULTS / f"demonstrator/{v}_{a}.jsonl").open(encoding="utf-8")) for a in ("wide", "public")]
        add(s, name, f"{100 * k[0] / 256 + 1e-9:.1f}%, {100 * k[1] / 256 + 1e-9:.1f}%")

    s = "Checks of the final data v6b (object positions as input, seed 7, 256 episodes)"
    for n, name in (("first100", "First 100 of the 400 episodes"), ("first200", "First 200 episodes"), ("s2000", "All 400, second training seed"), ("putdown8", "Stricter criterion: put down and released"),
                    ("putdown4", "Stricter criterion, 4 steps per inference"), ("putdown2", "Stricter criterion, 2 steps per inference")):
        add(s, name, share(*log(f"lowdim/cutlery_n6d_{n}.jsonl")))
    paired(s, "8 -> 2 steps per inference", "lowdim/cutlery_n6d_steps8.jsonl", "lowdim/cutlery_n6d_steps2.jsonl")
    covered = json.loads((RESULTS / "data/beyond_start_covered.json").read_text(encoding="utf-8"))
    for n, name in (("k2", "v4"), ("n6d", "v6b")):
        ok = [e["status"] == "succeeded" for e in map(json.loads, (RESULTS / f"lowdim/cutlery_{n}_beyond.jsonl").open(encoding="utf-8")) if e["type"] == "episode"]
        for c, where in ((1, "inside"), (0, "outside")):
            x = [a for a, b in zip(ok, covered[n]) if b == c]
            add(s, f"{name}, areas 3 cm wider: {where} the coverage", share(sum(x), len(x)))

    s = "Does the pick policy read the text? (object positions as input, seed 7)"
    add(s, "Without the text", share(*log("lowdim/pick_cp4.jsonl")))
    add(s, "With the text, embedding x sqrt(384)", share(*log("lowdim/pick_cp4lang.jsonl")))
    add(s, "With the text, unit length", share(*log("lowdim/pick_cp4lang1.jsonl")))
    add(s, "The same, stricter criterion: released and at rest in the box for 1 s", share(*log("lowdim/pick_cp4lang1_putdown.jsonl")))

    s = "Where each block was the target (same coverage on all other axes)"
    for n, name in (("gap1", "Nearest row only"), ("gap2", "Nearest two rows"), ("full", "Whole area")):
        add(s, name, share(*log(f"lowdim/pick_target_{n}.jsonl")))
    paired(s, "Nearest row -> whole area", "lowdim/pick_target_gap1.jsonl", "lowdim/pick_target_full.jsonl")
    if (RESULTS / "lowdim/cutlery_pair_full.jsonl").exists():
        s = "Fork and knife close together: recorded or not (other coverage equal)"
        sys.path.insert(0, str(ROOT / "scripts/cp"))
        from joint_gap_result import summary

        for name, value in summary(RESULTS / "lowdim"):
            add(s, name, value)

    s = "Only the text of a recorded picture is changed (offline)"
    for n, name in (("round1", "First-round policy"), ("final", "Final policy")):
        g = json.loads((RESULTS / f"data/instruction_changed_{n}.json").read_text(encoding="utf-8"))
        add(s, f"{name}: hand moves to the new block", "{}/{}".format(*g["all"]["towards_named"]) + f"; all six in {g['by_episode']['all_shifts_right']} of {g['episodes']} episodes")

    s = "Sentences that were never trained (choice of the block, offline)"
    g = json.loads((RESULTS / "data/unseen_instructions.json").read_text(encoding="utf-8"))["groups"]
    for k, name in (("known", "The six trained sentences"), ("sentence", "New sentences, trained words"), ("synonym", "Synonyms"), ("mention", "Two blocks mentioned")):
        add(s, name, f"{g[k]['right']}/{g[k]['n']} = {100 * g[k]['share']:.1f}%")
    return out


def check(write: bool = False) -> int:
    rows = numbers()
    path = RESULTS / "expected.json"
    if write:
        path.write_text(json.dumps([list(r) for r in rows], indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    expected = {(a, b): v for a, b, v in json.loads(path.read_text(encoding="utf-8"))}
    section, wrong = None, 0
    for a, b, v in rows:
        if a != section:
            print(f"\n{a}")
            section = a
        same = expected.pop((a, b), None) == v
        wrong += not same
        print(f"  {'ok ' if same else 'DIFFERENT'} {b:52s} {v}")
    wrong += len(expected)
    print(f"\n{len(rows)} results recomputed from the recorded episodes; " + ("all agree with results/expected.json." if not wrong else f"{wrong} DIFFER from results/expected.json."))
    return int(wrong > 0)


# ---- eval, train: these need the simulator ---------------------------------------------------------------------
class Runner:
    def __init__(self, dry: bool):
        self.dry = dry

    def __call__(self, *cmd, env: dict | None = None) -> None:
        import os

        print("\n>>> " + " ".join([f"{k}={v}" for k, v in (env or {}).items()] + [str(c) if " " not in str(c) else f'"{c}"' for c in cmd]), flush=True)
        if not self.dry and (code := subprocess.run([str(c) for c in cmd], cwd=ROOT, env=os.environ | (env or {})).returncode):
            sys.exit(f"\nThis step failed (exit code {code}). Fix the cause shown above and run the same command again; finished steps are skipped.")


def machine(run: Runner) -> float:
    """Stop early, with a clear message, on a machine that cannot render. Returns the GPU memory in GB."""
    problems, memory = [], 0.0
    if platform.system() != "Linux":
        problems.append("this step needs Linux (Ubuntu 22.04 or 24.04)")
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout.splitlines()[0]
        name, driver, mib = (x.strip() for x in q.split(","))
        memory = float(mib) / 1024
        print(f"GPU: {name}, driver {driver}, {memory:.0f} GB")
        if not 570 <= int(driver.split(".")[0]) < 590:
            problems.append(f"NVIDIA driver {driver}: Isaac Sim 5.1 needs version 570 or 580")
        if not any(x in name for x in ("RTX", "L4", "A10", "A40")) or any(x in name for x in ("A100", "H100", "V100")):
            problems.append(f"{name} has no RT cores, so it cannot render the cameras (use an RTX card or an L40S)")
        if memory < 10:
            problems.append(f"{memory:.0f} GB of GPU memory; at least 10 GB are needed")
    except (OSError, subprocess.CalledProcessError, IndexError):
        problems.append("no NVIDIA GPU found (nvidia-smi does not run)")
    if problems:
        print("\nThis computer cannot run the simulator with cameras:\n  - " + "\n  - ".join(problems) + "\n`uv run reproduce.py` (without a word behind it) works on every computer.")
        if not run.dry:
            sys.exit(1)
    return memory


def simulator(run: Runner) -> None:
    if not (ROOT / ".venv-sim/.installed").exists():
        print("\nFirst use: installing the simulator (about 20 GB, once).")
        run("bash", "rtx/run.sh", "setup")


def policies(run: Runner, names: list[str]) -> dict[str, Path]:
    """The folders of the trained policies; unpacks checkpoints.zip if it was put next to this file."""
    need = {n: ROOT / "checkpoints" / n for n in names}
    if all((d / "model.safetensors").exists() for d in need.values()):
        return need
    archive = next((p for p in (ROOT / "checkpoints.zip", ROOT / "checkpoints/checkpoints.zip", Path.home() / "Downloads/checkpoints.zip") if p.exists()), None)
    if archive:
        print(f"unpacking {archive}")
        with zipfile.ZipFile(archive) as z:
            z.extractall(ROOT)
        return need
    message = "The trained policies are not in Git.\nPut checkpoints.zip, which is shared separately, into this folder:\n  " + str(ROOT)
    print("\n" + message)
    if not run.dry:
        sys.exit(1)
    return need


def folder_of(task: str, model: str) -> str:
    return TASKS[task][1] + ("" if model == "dp" else f"_{model}")


def outcomes_of(path: Path) -> list[bool]:
    e = [json.loads(x) for x in path.open(encoding="utf-8")]
    return [x["status"] == "succeeded" for x in e if x["type"] == "episode"]


def evaluate(run: Runner, folders: dict[tuple[str, str], Path], prefix: str, seed: int, episodes: int) -> None:
    """Evaluate every (task, model) and compare it with the recorded result of the same seed."""
    for (task, model), folder in folders.items():
        run("bash", "rtx/run.sh", "eval", TASKS[task][0], folder, f"{prefix}{seed}_{task}_{model}", seed, episodes, env={"NUM_ENVS": "16"})
    if run.dry:
        return
    sys.path.insert(0, str(ROOT / "scripts/cp"))
    from stats import wilson

    print("\nResult")
    for task, model in folders:
        ok = outcomes_of(ROOT / f"outputs/rtx/eval/{prefix}{seed}_{task}_{model}/rollout.jsonl")
        log = RESULTS / "camera" / (f"n42_{task}" if seed == 42 else f"n7_{task}_{model}") / "rollout.jsonl"
        if not log.exists():
            print(f"  {TASKS[task][2]:20s} {MODELS[model]:17s} {sum(ok)}/{len(ok)}   no recorded result")
            continue
        old = outcomes_of(log)
        lo, hi = (100 * x for x in wilson(sum(old), len(old)))
        rate = 100 * sum(ok) / len(ok) if ok else float("nan")
        print(f"  {TASKS[task][2]:20s} {MODELS[model]:17s} {sum(ok)}/{len(ok)} = {rate:.1f}%   recorded: {sum(old)}/{len(old)}, 95% interval {lo:.1f} to {hi:.1f}%   "
              + ("agrees" if lo <= rate <= hi + 1e-9 else "outside the interval"))
    print("The physics on the GPU is not identical bit by bit, so a repeated run can differ by a few episodes.")


SETTINGS = {  # model: (instruction as two sentence vectors in the data, options, environment of experiments/image/train.sh)
    "dp": (True, ["--policy.down_dims=[256,512,1024]"], {"AUX": "0.1", "ENC_PARTS": "16"}),
    "act": (True, [], {"POLICY": "act", "AUX": "0.1", "NAS": "25"}),
    "smolvla": (False, [], {"POLICY": "smolvla", "RECIPE": "lerobot"}),  # reads the text itself
}
STEPS = {("cutlery", "dp"): "60000", ("cutlery", "act"): "7500", ("cutlery", "smolvla"): "3000",  # our cutlery SmolVLA: the checkpoint of step 2,500
         ("sequence", "dp"): "60000", ("sequence", "act"): "30000", ("sequence", "smolvla"): "10000"}


def train(run: Runner) -> None:
    memory = machine(run)
    simulator(run)
    n = 4 if memory >= 40 else 2  # recorders side by side, 8 GB each
    run("make", "install-gen")
    run("bash", "rtx/run.sh", "record_parallel", "cutlery_arrangement", "cutlery_img", 376, n, 16)
    run("bash", "rtx/run.sh", "record_parallel", "toy_color_sequence", "sequence_img", 376, n, 16, 47, 12000)
    run("bash", "experiments/image/prepare.sh", "cutlery_arrangement", "cutlery_img")
    run("bash", "experiments/image/prepare.sh", "toy_color_sequence", "sequence_img")
    if run.dry or not (ROOT / "datasets/local/sequence_img_text/meta/text_embedding.npz").exists():
        run("uv", "run", "python", "scripts/cp/add_text_embedding.py", "datasets/local/sequence_img", "datasets/local/sequence_img_text", "--clauses", 2)
    # training reads every frame many times: keep them in memory if there is room, else on the disk
    shm = Path("/dev/shm")
    frames = shm / "cp_frames" if shm.exists() and shutil.disk_usage(shm).free > 80e9 else ROOT / "outputs/frames"
    folders = {}
    for task in TASKS:
        for model, (text, options, env) in SETTINGS.items():
            job, data = folder_of(task, model), "cutlery_img" if task == "cutlery" else "sequence_img_text" if text else "sequence_img"
            folders[task, model] = ROOT / f"outputs/train/{job}/checkpoints/last/pretrained_model"
            done = ROOT / f"outputs/image/{job}/run.log"
            if run.dry or not (done.exists() and f"done {job}" in done.read_text(encoding="utf-8")):
                run("bash", "experiments/image/train.sh", data, job, *options, env={"STEPS": STEPS.get((task, model), ""), **env, "RESUME": "1", "FRAME_CACHE": str(frames)})
    evaluate(run, folders, "retrained", 7, 128)
    evaluate(run, {k: v for k, v in folders.items() if k[1] == "dp"}, "retrained", 42, 256)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", nargs="?", default="check", choices=["check", "eval", "compare", "train"])
    ap.add_argument("--dry-run", action="store_true", help="print the commands only")
    ap.add_argument("--write-expected", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.what == "check":
        return check(a.write_expected)
    if not a.dry_run and shutil.which("uv") is None:
        sys.exit("uv is missing. Install it with:  curl -LsSf https://astral.sh/uv/install.sh | sh")
    run = Runner(a.dry_run)
    if a.what in ("eval", "compare"):
        machine(run)
        pairs = [(t, m) for t in TASKS for m in (MODELS if a.what == "compare" else ["dp"])]
        found = policies(run, [folder_of(*x) for x in pairs])
        simulator(run)
        evaluate(run, {x: found[folder_of(*x)] for x in pairs}, "again", *((7, 128) if a.what == "compare" else (42, 256)))
    else:
        train(run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
