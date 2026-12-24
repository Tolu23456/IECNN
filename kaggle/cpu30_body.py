# CPU30: full pytest suite + ETS/C2 parity smoke after fixture weight fix.
import os
os.makedirs("/kaggle/working/results", exist_ok=True)
rc = run([sys.executable, "-m", "pytest", "-q"], check=False)
print("PYTEST_RC", rc, flush=True)
smoke = os.path.join(ROOT, "scripts", "ets_smoke.py")
if os.path.exists(smoke):
    rc3 = run([sys.executable, smoke], check=False)
    print("ETS_SMOKE_RC", rc3, flush=True)
print("CPU30_DONE", flush=True)
