import time, torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "", flush=True)
if torch.cuda.is_available():
    x = torch.randn(1024, 1024, device="cuda")
    t0 = time.time()
    for _ in range(20):
        y = x @ x
    torch.cuda.synchronize()
    print("matmul20_sec", round(time.time() - t0, 4), flush=True)
print("GPU_PROBE_DONE", flush=True)
