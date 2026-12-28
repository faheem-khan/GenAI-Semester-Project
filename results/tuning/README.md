Four settings compared on 60 validation targets (never the test set), two training runs each, checked in XFOIL. Written by `src/02b_tune.py`.
A miss is the median distance from the target. The bold row has the highest hit rate over all designs and is the one used.

| beta | consistency weight | valid | diversity (RMS, chords) | unranked: hit rate, Cl miss, Cd miss | ranked: hit rate, Cl miss, Cd miss | all designs: hit rate |
|---|---|---|---|---|---|---|
| 0.02 | 0.3 | 92 % | 0.0143 | 45 %, 0.024, 9.2 % | 88 %, 0.008, 2.6 % | 66 % |
| 0.05 | 0.3 | 93 % | 0.0132 | 57 %, 0.023, 7.1 % | 90 %, 0.008, 2.5 % | 74 % |
| 0.05 | 1 | 93 % | 0.0130 | 68 %, 0.021, 5.0 % | 87 %, 0.010, 2.4 % | 78 % |
| **0.15** | **1** | 95 % | 0.0109 | 71 %, 0.020, 4.7 % | 85 %, 0.014, 2.8 % | 78 % |
