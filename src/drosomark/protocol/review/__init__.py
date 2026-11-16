"""Proposal review: decide each candidate clip from a detector's proposals, then spot-check the
decisions with an exact bound per group.

- `vocabulary`: decisions (accept, reject, uncertain) and verdicts, from the label classes.
- `candidates`: the candidate table, the seeded orders, the blinded keys and the proposals reader.
- `editing`: what a click does to the marks, what a decision may write, who placed each mark.
- `ledger`: the decisions ledger and the spot-check log, written atomically under a lock.
- `audit`: the spot-check strata, their order and their per-group bounds.
- `training`: which decided clips train, and the export.
- `pointer`: an optional pointer to interval-band energy no mark covers.
- `project`: a project read as a whole, shared by the app and the command line.
"""
