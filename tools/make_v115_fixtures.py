"""Write the v1.15 design-of-experiments datasets used for validation; tools/v115_fixtures.R computes the reference
results with R (agricolae 1.3.8, stats::aov with Error strata, multcomp, car) into tests/fixtures/v115/r_results.json."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import data.samples as s  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tests", "fixtures", "v115")
os.makedirs(OUT, exist_ok=True)
for name in ("crd", "rcbd", "latin", "factorial", "split", "strip", "multienv"):
    getattr(s, f"doe_{name}_demo")().to_csv(os.path.join(OUT, f"{name}.csv"), index=False)

rng = np.random.default_rng(1150)
rows = []                                           # split-split plot: 3 blocks × 2 A × 3 B × 3 C
for b in range(1, 4):
    bo = rng.normal(0, 0.3)
    for a in ("a1", "a2"):
        ea = rng.normal(0, 0.25)
        for bb in ("b1", "b2", "b3"):
            eb = rng.normal(0, 0.2)
            for c in ("c1", "c2", "c3"):
                y = 10 + (a == "a2") * 0.8 + {"b1": 0, "b2": 0.5, "b3": 0.9}[bb] + {"c1": 0, "c2": 0.3, "c3": -0.4}[c] + \
                    (a == "a2") * (c == "c3") * 0.6 + bo + ea + eb + rng.normal(0, 0.15)
                rows.append({"block": b, "A": a, "B": bb, "C": c, "y": round(y, 4)})
pd.DataFrame(rows).to_csv(os.path.join(OUT, "splitsplit.csv"), index=False)
rows = []                                           # nested: 4 sires, 3 dams within each sire, 3 lambs per dam
for si in range(1, 5):
    se = rng.normal(0, 1.2)
    for da in range(1, 4):
        de = rng.normal(0, 0.8)
        for k in range(3):
            rows.append({"sire": f"S{si}", "dam": f"D{da}", "weaning_kg": round(22 + se + de + rng.normal(0, 1.0), 3)})
pd.DataFrame(rows).to_csv(os.path.join(OUT, "nested.csv"), index=False)
rows = []                                           # split plot in CRD: 3 main × 4 replicates (pots), 3 sub
for m in ("M1", "M2", "M3"):
    for r in range(1, 5):
        e = rng.normal(0, 0.4)
        for sb in ("S1", "S2", "S3"):
            rows.append({"rep": r, "main": m, "sub": sb, "y": round(20 + {"M1": 0, "M2": 1.1, "M3": 1.6}[m] + {"S1": 0, "S2": 0.7, "S3": 1.0}[sb] + e + rng.normal(0, 0.3), 4)})
pd.DataFrame(rows).to_csv(os.path.join(OUT, "split_crd.csv"), index=False)
rows = []                                           # unbalanced one-way (Tukey-Kramer, Duncan with harmonic n)
for t, n, mu in (("T1", 4, 10.0), ("T2", 5, 11.4), ("T3", 3, 12.1), ("T4", 6, 10.6), ("T5", 4, 13.0)):
    for i in range(n):
        rows.append({"trt": t, "y": round(mu + rng.normal(0, 0.9), 4)})
pd.DataFrame(rows).to_csv(os.path.join(OUT, "unbalanced.csv"), index=False)
print("written to", OUT)
