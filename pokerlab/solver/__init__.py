"""Game-theory solvers.

* ``tree``           — a two-player zero-sum game, expanded into an explicit tree
* ``cfr``            — counterfactual regret minimization (CFR, CFR+, linear CFR)
* ``best_response``  — exact best responses, expected values and exploitability
* ``games``          — Kuhn and Leduc poker, small games whose equilibria are known,
                       used to prove the solver correct before it touches hold'em
* ``ranges``         — hand ranges over the 1326 hold'em combos
* ``postflop``       — vectorized range-vs-range solver for heads-up turn/river spots
* ``preflop``        — heads-up preflop solver over the 169 hand classes
"""
