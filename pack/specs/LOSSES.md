# Objective

L = L_block + a*L_claim + b*L_conf + c*L_bid + d*L_cost  (docs/learning.md)
Start: a=0.25, b=0.2, c=0.2, d=0.01, tau=0.25.

Rules:
- Only L_block defines the reported bpb.
- Log each term and the gradient norm it sends to each dot.
- If a dot's claim count or gradient norm stays near zero for 500 steps, report dot collapse.
- Any extra loss needs an on/off ablation.
