# Fresh TPU probe: confirm TPU v5e-8 + torch_xla works now, and verify the
# updated IECNN (order-aware prefix, batched write mask, vectorized batches)
# executes forward/backward/optimizer under XLA with no CPU sync in the model.
import os, subprocess, time

print("=== ENV", flush=True)
for k in ("TPU_NAME", "TPU_WORKER_ID", "TPU_WORKER_HOSTNAMES",
          "XRT_TPU_CONFIG", "COLAB_TPU_ADDR", "PJRT_DEVICE"):
    print(f"  {k}={os.environ.get(k)!r}", flush=True)
print("  python", sys.version.split()[0], flush=True)
for p in ("/dev/accel0", "/dev/accel1", "/dev/vfio"):
    print(f"  {p}: exists={os.path.exists(p)}", flush=True)
print(subprocess.run(["bash", "-lc", "nproc; free -g | head -2"],
                     capture_output=True, text=True).stdout, flush=True)
print("=== TORCH", torch.__version__, "cuda", torch.cuda.is_available(), flush=True)

try:
    import torch_xla
    import torch_xla.core.xla_model as xm
    import torch_xla.runtime as xr
    print("torch_xla", getattr(torch_xla, "__version__", "?"), flush=True)
except Exception as e:  # noqa: BLE001
    print("torch_xla import FAILED:", type(e).__name__, e, flush=True)
    raise SystemExit(2)

try:
    t_init = time.time()
    dev = xm.xla_device()
    print("xla_device", dev, "init_sec", round(time.time() - t_init, 2), flush=True)
    print("global_device_count", xr.global_device_count(),
          "local", xr.local_device_count(), "world", xr.world_size(), flush=True)

    # real compute + explicit sync
    a = torch.ones(1024, 1024, device=dev)
    t0 = time.time()
    v = float((a @ a).sum().cpu())
    print(f"matmul ok sum={v:.1f} sync_sec={time.time()-t0:.3f}", flush=True)

    # Small IECNN from the bundled working tree on XLA.
    from iecnn.torch_model import IECNN, IECNNConfig, _batched_write_mask
    from iecnn.losses import LossWeights, iecnn_loss
    from iecnn.train import make_batch_tensor

    cfg = IECNNConfig(vocab_size=64, num_dots=4, block_size=4, prefix_window=12,
                      max_rounds=4, writes_per_dot=1, embed_dim=12, hidden_dim=36,
                      support_threshold=0.4, conflict_threshold=0.35,
                      change_threshold=0.15, stable_rounds=2,
                      prefix_mode="tagged", extra_write_threshold=0.0, seed=0)
    model = IECNN(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    loss_cfg = LossWeights()
    B = 16
    tokens_t = torch.randint(0, 64, (4096,), dtype=torch.long).to(dev)
    starts = torch.randint(0, 4096 - cfg.block_size + 1, (B,), dtype=torch.long)
    # try on-device generator, fall back to CPU generator
    try:
        g = torch.Generator(device=dev).manual_seed(0)
        _ = torch.randint(0, 10, (2,), device=dev, generator=g)
        starts = torch.randint(0, 4096 - cfg.block_size + 1, (B,), device=dev, generator=g)
        print("xla_generator=ok", flush=True)
    except Exception as e:  # noqa: BLE001
        print("xla_generator=FAILED", type(e).__name__, str(e)[:200], flush=True)

    # Test vectorized batch builder and write mask on XLA.
    prefix, mask, targets = make_batch_tensor(tokens_t, starts, cfg.prefix_window, cfg.block_size)
    bid = torch.sigmoid(torch.randn(4, 4, 4, device=dev))
    unres = torch.tensor([[True, True, True, False]] * 4, device=dev)
    w = _batched_write_mask(bid, unres, 1)
    print("batch_tensor_and_write_mask ok", float(w.sum().cpu()), flush=True)

    t0 = time.time()
    out = model(prefix, mask)
    loss, parts = iecnn_loss(out, targets, loss_cfg)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    xm.optimizer_step(opt)
    torch_xla.sync()
    print("one_step_ok loss", round(float(loss.cpu()), 4),
          "sec", round(time.time() - t0, 3), flush=True)

    # Time a few optimizer steps (compile/warmup included separately).
    t0 = time.time()
    for i in range(5):
        prefix, mask, targets = make_batch_tensor(
            tokens_t, starts, cfg.prefix_window, cfg.block_size)
        out = model(prefix, mask)
        loss, parts = iecnn_loss(out, targets, loss_cfg)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        xm.optimizer_step(opt)
    torch_xla.sync()
    dt = time.time() - t0
    print(f"iecnn_5step_sec {dt:.3f} per_step_ms {dt/5*1000:.1f} "
          f"last_loss {float(loss.cpu()):.4f}", flush=True)
    print("=== TPU OK", flush=True)
except Exception as e:  # noqa: BLE001
    import traceback
    traceback.print_exc()
    print("=== TPU NOT USABLE:", type(e).__name__, e, flush=True)
