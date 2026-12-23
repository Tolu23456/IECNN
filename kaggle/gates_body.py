# Synthetic gates G3 for all three tasks on Kaggle CPU (tiny model; fast).
import shutil
STEPS = int(os.environ.get("GATE_STEPS", "300"))
SEED = int(os.environ.get("GATE_SEED", "0"))
for task in ("pattern", "copy", "repair"):
    run([
        sys.executable, "scripts/run_synthetic_gate.py",
        "--task", task, "--work-dir", "/tmp/iecnn_work/runs/gates",
        "--steps", str(STEPS), "--seed", str(SEED),
        "--max-compounds", "0",
        "--variants", "full,r1,plain_average,no_cost,no_bid_loss,shared_dots,baseline",
    ], check=False)
    base = f"/tmp/iecnn_work/runs/gates/{task}"
    src = os.path.join(base, "gate_summary.json")
    if os.path.exists(src):
        shutil.copy2(src, f"/kaggle/working/results/gate_{task}_s{SEED}.json")
    rdir = os.path.join(base, "runs")
    if os.path.isdir(rdir):
        for f in os.listdir(rdir):
            if f.endswith(".metrics.json"):
                shutil.copy2(os.path.join(rdir, f), f"/kaggle/working/results/gate_{task}_s{SEED}_{f}")
print("GATES_DONE", flush=True)
