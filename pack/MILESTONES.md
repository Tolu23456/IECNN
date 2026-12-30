# Milestones
| ID | Name | Prompts | Exit check | If it fails |
|---|---|---|---|---|
| M0 | Reproduce | P00-P02 | 3.2123 and 2.9718 reproduced within seed noise; tests green | fix before anything else |
| M1 | Honest diagnosis | P03-P05 | noise, readout-only, N sweep, per-spot and per-round tables | rerun |
| M2 | Fast harness | P06-P07 | one-command compare; speed up measured | continue, note cost |
| M3 | Dots matter | E01-E02 | N=4 beats N=1 by >= 0.03 | do E08 and E09 before others |
| M4 | Prefix fixed | E03-E04, E07 | first-spot gap under 0.15 at 5k | try combinations, review |
| M5 | Settlement matters | E05-E06, E10 | settlement beats plain average by >= 0.03 | redesign merge; see X04 |
| M6 | Beat at 5k | P20 | 3 seeds below 2.9878 mean, ablations hold | back to largest gap |
| M7 | Beat at 20k + equal time | P21-P22 | all TARGET boxes on validation | report honestly |
| M8 | Final test and report | P23 | test run once, report written | no retuning |

No dates on purpose: quota and results set the pace. Milestones are evidence, not deadlines.
