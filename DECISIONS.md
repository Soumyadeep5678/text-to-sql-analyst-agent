# Design decisions

**Why compare two frameworks instead of just building a crew?**
Multi-agent systems cost more calls, tokens and latency. Whether a critic agent pays for itself
is an empirical question, so the project answers it with an ablation on the same questions.

**Why keep everything else identical?**
Both pipelines get the same schema doc and business definitions (`schema.py`), the same
model and temperature, the same guard and read-only DB (`SQLRunner`), and the same repair budget
(`MAX_SQL_ATTEMPTS`). The only variable is the architecture.

**Why CrewAI *Flows* rather than a hierarchical Crew?**
Flows make control flow explicit (routers, retry loops, a hard attempt cap), so cost is bounded
and every run's path is visible in `trace`. A hierarchical manager agent decides its own steps,
which makes cost and behaviour harder to predict and to test.

**Why a deterministic claim check, not an LLM judge, for the analyst?**
"Every number in the answer appears in the result" is checkable with code. Code is free,
fast and never wrong about it; an LLM judge is reserved for things code can't check.

**Why two security layers?**
The guard can have parser bugs; the database layer can be misconfigured. Each is measured
alone (25/25 each) so a regression in one can't hide behind the other.

**Why SQLite and synthetic data?**
Zero setup for reviewers, and a fixed seed makes gold answers reproducible. The guard and
authorizer patterns carry over to Postgres (read-only role + `default_transaction_read_only`).

**Why execution accuracy instead of exact SQL match?**
Many different SQL strings are correct. Comparing result rows is the convention used by Spider
and BIRD, with leniency for extra columns and row order where the question doesn't require it.
