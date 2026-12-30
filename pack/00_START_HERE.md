# IECNN build pack (G4-open)

## How to use it with opencode
1. Copy this folder into your IECNN repo as `pack/`.
2. Start every new session by pasting `AGENT_RULES.md`.
3. Paste ONE file from `prompts/`, in number order. Wait for its report.
4. Do not move on if the report says STOP or a "Done when" line is unmet.
5. `prompts/X_*.md` are rescue prompts. Use them whenever something goes wrong.

## Order
P00-P05 foundation and honest diagnosis -> P06-P07 harness and speed ->
E01-E12 experiments (one mechanism each) -> P20-P23 combine, confirm, final test.

## Choices made for you (change them here if you disagree)
- Target: pass G4 on enwik8 validation against the matched Transformer.
- Rules: anything may change, provided dots and settlement measurably contribute.
- Such a result is called **G4-open**. It is not the repo's strict G4, which bans attention, gates and MLPs.
- Work on branch `experiments/g4-open` from tag `g4-stable`. `main` is never touched.
- One prompt per session, with a report after each.
- Parameter cap stays at 64,316 until G4-open passes. Scaling comes after.
- Thinking priorities: see `specs/HOW_IT_THINKS.md`.
