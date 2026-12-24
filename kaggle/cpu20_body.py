# CPU20: debug per-dot teacher/next parity under dot context.
debug = r'''
import torch
from iecnn.torch_model import IECNN, IECNNConfig
V, K, W = 7, 3, 5
base = dict(
    vocab_size=V, num_dots=1, block_size=K, prefix_window=W,
    max_rounds=2, writes_per_dot=K, embed_dim=4, hidden_dim=4,
    joint_mode="chain", chain_lags=0, chain_attn=True,
    chain_attn_layers=1, chain_attn_heads=1, chain_attn_ff=8, seed=5,
)
pd_cfg = IECNNConfig(
    **{**base, "num_dots": 2, "writes_per_dot": 2,
       "chain_attn_per_dot": True, "chain_attn_dot_ctx": True}
)
pd_model = IECNN(pd_cfg)
with torch.no_grad():
    pd_model.chain_attn_module.dot_ctx_gate.fill_(0.3)
    pd_model.chain_attn_module.dot_ctx_stat_basis.normal_(std=0.1)
ids = torch.tensor([[0, 0, 1, 2, 3], [0, 1, 2, 3, 4]], dtype=torch.long)
mask = torch.tensor([[0.0, 0.0, 1.0, 1.0, 1.0], [0.0, 1.0, 1.0, 1.0, 1.0]])
tgt = torch.tensor([[2, 3, 4], [4, 5, 6]], dtype=torch.long)
pd_out = pd_model(ids, mask)
pd_module = pd_model.chain_attn_module
pd_teacher = pd_module.teacher_logits(pd_out["joint"], tgt, W, K)
pd_next = pd_module.next_logits(pd_out["joint"], tgt[:, : K - 1])
d = (pd_teacher[:, K - 1, :] - pd_next).abs()
print("MAXDIFF", float(d.max()), "MEANDIFF", float(d.mean()), flush=True)
# Also compare explicit manual projection from forward_per_dot vs _teacher_hidden.
seq = torch.cat([ids, tgt[:, :-1]], dim=1)
valid = torch.cat([mask.bool(), torch.ones((2, K - 1), dtype=torch.bool)], dim=1)
ctx = pd_module._dot_spot_context(pd_out["joint"], K)
print("CTX", ctx, flush=True)
manual = pd_module.forward_per_dot(
    seq, valid, pd_out["joint"]["attn_token_embs"],
    out_slice=slice(W - 1, W - 1 + K), spot_context=ctx,
).mean(dim=0)
d2 = (pd_teacher - manual).abs()
print("TEACHER_VS_MANUAL", float(d2.max()), flush=True)
'''
open(os.path.join(ROOT, "scripts", "debug_per_dot.py"), "w").write(debug)
rc = run([sys.executable, "scripts/debug_per_dot.py"], check=False)
print("DEBUG_RC", rc, flush=True)
