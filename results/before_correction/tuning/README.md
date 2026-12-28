Settings were chosen on 20 validation targets (never the test set), scored with XFOIL.
Median miss of the top-2 ranked designs / of unranked samples; "valid" = passes the geometry checks.

| beta | consistency weight | valid | diversity (RMS, chords) | unranked: Cl miss, Cd miss | ranked: Cl miss, Cd miss |
|---|---|---|---|---|---|
| 0.02 | 0.3 | 92 % | 0.0137 | 0.022, 11.4 % | 0.017, 2.6 % |
| 0.05 | 0.3 | 93 % | 0.0127 | 0.033, 8.3 % | 0.015, 3.1 % |
| **0.05** | **1.0** | 89 % | 0.0128 | 0.031, 5.8 % | 0.018, 3.8 % |
| 0.15 | 1.0 | 91 % | 0.0105 | 0.023, 5.2 % | 0.014, 2.8 % |

After ranking the four are too close to separate with 20 targets. The bold row was picked because it
halves the unranked drag miss without losing the diversity that the last row gives up.
