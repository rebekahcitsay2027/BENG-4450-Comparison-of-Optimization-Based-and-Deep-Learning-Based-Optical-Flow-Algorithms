import pandas as pd
from scipy import stats
d = pd.read_csv("results/dice.csv")
p = d.pivot_table(index=["patient", "label"], columns="method", values="dice")
for lab in ["LV", "MYO", "RV"]:
    x = p.xs(lab, level="label")
    for a, b in [("flownets_ft", "tvl1"), ("flownets_sup", "tvl1"), ("flownets_ft", "none"), ("tvl1", "none")]:
        t = stats.ttest_rel(x[a], x[b])
        print(f"{lab:3s} {a:13s} vs {b:5s}: mean diff {x[a].mean()-x[b].mean():+.4f}  p={t.pvalue:.3g}")