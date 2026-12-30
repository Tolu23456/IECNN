# How the finished model should think

Priority order: (1) settle over rounds, (2) specialise and check each other, (3) know when unsure,
(4) handle new words through UBM, (5) longer memory. 4 and 5 start after G4-open.

## One prediction, step by step
1. **Read.** Each dot reads the known prefix from its own angle (recent letters, word shape, wider topic).
2. **Propose.** Each dot gives a belief over tokens, a confidence, and a bid saying how much it should be heard.
3. **Write.** Only selected claims enter the workspace. Every spot gets at least one.
4. **Settle.** Agreement sharpens the draft. Conflict lowers support. A strong draft resists change.
5. **Reconsider.** Dots see the draft and the conflict and may correct it, especially where it is unsettled.
6. **Commit.** Stop when stable, or at Rmax. Output the belief, not just the top token.

## Behaviour we can measure
| Wanted | Measure |
|---|---|
| Rounds help | bpb after round 1 vs round Rmax |
| Specialists | share of wins by dot per context type (letters, markup, digits, spaces) |
| Real checking | how often a later round changes a wrong top token to right, and right to wrong |
| Honest doubt | expected calibration error; accuracy of settled vs unsettled spots |
| Hard cases take longer | rounds used vs target surprise |

## Never
- Dots never see the target at or after the position they predict.
- A dot never receives a diversity score just for being different; usefulness must earn it.
