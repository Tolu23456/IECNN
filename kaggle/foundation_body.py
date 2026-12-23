# Stage 1: full test suite + end-to-end tiny synthetic gate on one task.
import shutil
os.makedirs("/kaggle/working/results", exist_ok=True)

rc = run([sys.executable, "-m", "pytest", "-q"], check=False)
print("PYTEST_RC", rc, flush=True)
run([sys.executable, "scripts/smoke_reference.py"], check=False)
run([
    sys.executable, "scripts/run_synthetic_gate.py",
    "--task", "copy", "--work-dir", "runs/stage1",
    "--steps", "30", "--seed", "0",
    "--variants", "full,r1,plain_average,no_cost,no_bid_loss,shared_dots,baseline",
], check=False)
for name in ("gate_summary.json",):
    p = os.path.join(ROOT, "runs/stage1/copy", name)
    if os.path.exists(p):
        shutil.copy2(p, "/kaggle/working/results/stage1_copy_" + name)
for f in os.listdir(os.path.join(ROOT, "runs/stage1/copy/runs")):
    if f.endswith(".metrics.json") or f.endswith(".summary.json"):
        shutil.copy2(
            os.path.join(ROOT, "runs/stage1/copy/runs", f),
            "/kaggle/working/results/stage1_copy_" + f,
        )
print("STAGE1_DONE", flush=True)
