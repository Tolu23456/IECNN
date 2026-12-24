# CPU28: full pytest suite + ETS/C2 parity smoke + closed-form diff diagnostic.
import os

os.makedirs("/kaggle/working/results", exist_ok=True)
rc = run([sys.executable, "-m", "pytest", "-q"], check=False)
print("PYTEST_RC", rc, flush=True)

diag = r'''
import importlib.util, sys, torch
sys.path.insert(0, "src")
spec = importlib.util.spec_from_file_location("ets_tests", "tests/test_ets_settlement.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
T = mod.TestEraseThenSettle
t = T()
ids, mask = t._fixture()
eps = 1e-12
print("ROUND_DIAG", flush=True)
for mode in ("scalar", "vector"):
    for eta in (0.0, 0.5):
        m = t._model(ets_mode=mode, ets_eta_init=eta)
        out = m(ids, mask)
        p, u, c = t._round1_expected(out, eta, mode)
        print("DIAG", mode, eta,
              "p_maxdiff", float((out["final_beliefs"] - p).abs().max()),
              "u_maxdiff", float((out["support"] - u).abs().max()),
              "c_maxdiff", float((out["conflict"] - c).abs().max()),
              "W0", [round(float(x), 4) for x in out["histories"][0]["write_mask_st"].sum(dim=1).flatten()],
              "W1", [round(float(x), 4) for x in out["histories"][1]["write_mask_st"].sum(dim=1).flatten()],
              flush=True)
'''
open(os.path.join(ROOT, "scripts", "ets_diag.py"), "w").write(diag)
rc2 = run([sys.executable, "scripts/ets_diag.py"], check=False)
print("ETS_DIAG_RC", rc2, flush=True)
smoke = os.path.join(ROOT, "scripts", "ets_smoke.py")
if os.path.exists(smoke):
    rc3 = run([sys.executable, smoke], check=False)
    print("ETS_SMOKE_RC", rc3, flush=True)
print("CPU28_DONE", flush=True)
