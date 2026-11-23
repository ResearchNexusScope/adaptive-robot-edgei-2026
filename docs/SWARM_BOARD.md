# Swarm board — Adaptive Robot terrain benchmark

Digest format: `**[n | YYYY-MM-DD] KIND → to — author (subject)**`
Kinds: `DONE_VERIFIED`, `REPORT`, `REQUEST`, `RESET`, `CRITIC`, `GATE`.

**[1 | 2026-11-23] REPORT → user — mother (research and plan recorded in Drive .journal)**
Literature search (alternate route: built-in web search returned nothing; DuckDuckGo HTML + primary sources used). Research, plan, decisions and work log written to the Google Drive paper folder `.journal/`. Open decisions Q1-Q4 recorded in journal entry 003.

**[2 | 2026-11-23] REQUEST → user — mother (four scope decisions)**
Q1 NumPy TerrainGym vs physics engine first; Q2 paper-grade vs demo; Q3 RL baseline dependencies; Q4 novelty anchor. Working assumption: recommended options; implementation proceeds unless overridden.

**[3 | 2026-11-23] REPORT → user — mother (@swarm protocol adopted)**
D-ID register + board + single verifier + shared protocol established. Gradle-specific runner replaced by `tools/verify_central.ps1` running pytest + 6-scenario simulation + paper verify. Workers own disjoint files; mother owns verifier, gates and commits; Critic gate per D.

**[4 | 2026-11-23] GATE → wave 0 — mother (D-001 VERIFY GREEN)**
`tools/verify_central.ps1 -LogName gate_d001`: pytest exit=0 (9 passed), simulate exit=0 (comparison_pass=true), verify exit=0 (9/9 paper checks PASS). Cosmetic `-join` precedence in the three summary lines fixed; no behaviour change. CRITIC gate running.

**[5 | 2026-11-23] CRITIC → mother — council-chairman (D-001 PASS with WARN)**
WARN: unexplained `gate_d001b.exit=2` / `gate_d006` artifacts. RESOLVED by mother: timestamps predate this verifier run and logs reference `src/dhmm` (unrelated project). Hardening applied: verifier clears its report dir before simulating; `TerrainCondition` bounds reworded as a producer contract. Final VERIFY pending, then D-001 → GATED.

**[6 | 2026-11-23] GATE → wave 0 — mother (D-001 GATED)**
Final CRITIC PASS, no blockers. VERIFY `gate_d001_final` GREEN (9 tests / comparison_pass=true / 9× PASS). D-001 marked GATED in the register; Wave 0 committed by mother; Wave 1 D-010..D-013 authorized.
