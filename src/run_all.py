"""Run a plan of experiments over several seeds; resumable, and parallel over GPUs.

    python src/run_all.py --plan full --seeds 42 --data_dir data --out_dir runs

* Each run is a separate process (GPU memory is fully released between runs).
* With several GPUs (e.g. Kaggle "GPU T4 x2") one run is executed per GPU at the
  same time; a hybrid run starts only after its supervised parent has finished.
* Finished runs (result JSON present) are skipped, so after a time-out simply run
  the same command again.
* The console output of every run (including any traceback) is written to
  <out_dir>/logs/<exp>_seed<seed>.console.txt.

Plans are defined in experiments.py and listed in priority order.
"""
import argparse
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from experiments import PLANS, parent_of  # noqa: E402


def detect_gpus() -> int:
    try:
        import torch
        return torch.cuda.device_count()
    except Exception:  # noqa: BLE001
        return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default="core", choices=sorted(PLANS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--out_dir", default="runs")
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--lanes", type=int, default=0,
                    help="parallel runs; default = number of GPUs (at least 1)")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    n_gpu = detect_gpus()
    lanes = args.lanes or max(1, n_gpu)
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_experiment.py")
    os.makedirs(os.path.join(args.out_dir, "logs"), exist_ok=True)

    def path(kind, exp, seed):
        ext = "json" if kind == "results" else "pt"
        return os.path.join(args.out_dir, kind, f"{exp}_seed{seed}.{ext}")

    # ---- job list: (seed, exp) in priority order, parents inserted before children
    jobs = []
    for seed in args.seeds:
        for e in PLANS[args.plan]:
            p = parent_of(e)
            if p and (seed, p) not in jobs:
                jobs.append((seed, p))
            if (seed, e) not in jobs:
                jobs.append((seed, e))

    def children(job):
        return [j for j in jobs if j[0] == job[0] and parent_of(j[1]) == job[1]]

    # ---- decide what actually has to run
    pending, done, failed = [], set(), set()
    for j in jobs:
        seed, e = j
        has_res, has_ckpt = os.path.exists(path("results", e, seed)), os.path.exists(path("checkpoints", e, seed))
        needed_by_child = any(not os.path.exists(path("results", c, s)) for s, c in children(j))
        if has_res and not (needed_by_child and not has_ckpt):
            done.add(j)
        else:
            pending.append(j)
    print(f"plan={args.plan} seeds={args.seeds} lanes={lanes} (GPUs found: {n_gpu}) | "
          f"to run: {len(pending)}, already done: {len(done)}", flush=True)

    running = {}  # lane -> (job, Popen, t0, console file)
    t_all = time.time()
    while pending or running:
        # start runnable jobs on free lanes
        for lane in range(lanes):
            if lane in running:
                continue
            for j in list(pending):
                parent = parent_of(j[1])
                pjob = (j[0], parent) if parent else None
                if pjob in failed:
                    pending.remove(j)
                    failed.add(j)
                    print(f"[skip] {j[1]} seed {j[0]}: parent {parent} failed", flush=True)
                    continue
                if pjob is not None and pjob not in done:
                    continue  # parent still pending or running
                pending.remove(j)
                seed, e = j
                cmd = [sys.executable, script, "--exp", e, "--seed", str(seed), "--data_dir", args.data_dir,
                       "--out_dir", args.out_dir, "--num_workers", str(args.num_workers)]
                if os.path.exists(path("results", e, seed)):
                    cmd.append("--force")  # result exists but checkpoint is needed by a child
                if args.smoke:
                    cmd.append("--smoke")
                env = dict(os.environ)
                if n_gpu:
                    env["CUDA_VISIBLE_DEVICES"] = str(lane % n_gpu)
                con = open(os.path.join(args.out_dir, "logs", f"{e}_seed{seed}.console.txt"), "w", encoding="utf-8")
                proc = subprocess.Popen(cmd, stdout=con, stderr=subprocess.STDOUT, env=env)
                running[lane] = (j, proc, time.time(), con)
                where = f"GPU {lane % n_gpu}" if n_gpu else f"lane {lane}"
                print(f"[start] {e} seed {seed} on {where}", flush=True)
                break
        # collect finished jobs
        for lane, (j, proc, t0, con) in list(running.items()):
            rc = proc.poll()
            if rc is None:
                continue
            con.close()
            del running[lane]
            ok = rc == 0 and os.path.exists(path("results", j[1], j[0]))
            (done if ok else failed).add(j)
            print(f"[{'done' if ok else 'FAILED'}] {j[1]} seed {j[0]}: exit {rc}, {(time.time() - t0) / 60:.1f} min "
                  f"| elapsed {(time.time() - t_all) / 60:.0f} min | left {len(pending) + len(running)}", flush=True)
            if not ok:
                tail = open(os.path.join(args.out_dir, "logs", f"{j[1]}_seed{j[0]}.console.txt"),
                            encoding="utf-8", errors="replace").read()[-2500:]
                print("    last output:\n" + "\n".join("    " + x for x in tail.splitlines()), flush=True)
        time.sleep(2)

    failed_list = sorted(failed)
    print("FAILED:" if failed_list else "All runs finished.", failed_list or "",
          f"(total {(time.time() - t_all) / 60:.0f} min)", flush=True)
    sys.exit(1 if failed_list else 0)


if __name__ == "__main__":
    main()
