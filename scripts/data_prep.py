"""Usage: python scripts/data_prep.py /path/to/astra_methodology_review"""
import sys
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from scipy.stats import chi2

root = Path(sys.argv[1])
out = Path(__file__).resolve().parents[1] / "tables"
out.mkdir(exist_ok=True)
manifest = [(str(f.relative_to(root)), f.stat().st_size, hashlib.sha256(f.read_bytes()).hexdigest())
            for f in sorted(root.rglob("*")) if f.is_file()]
pd.DataFrame(manifest, columns=["original_path","bytes","sha256"]).to_csv(out/"inventory.csv",index=False)
project = root / "entrepreneurial_study"
df = pd.read_excel(next((project/"data/raw").glob("*.xlsx")))
df.columns = df.columns.str.replace(" ", "")
blocks = {s:[f"{s}{i}" for i in range(1,k+1)] for s,k in
          [("COG",5),("REG",5),("NORM",6),("INTENT",6)]}
items = sum(blocks.values(), [])
assert df[items].isin(range(1,7)).all().all() and df.Moderator.isin([1,2]).all()
df["excel_row"] = df.index + 2
x = df[items].to_numpy()
z = x - x.mean(axis=0)
df["D2"] = np.sum(z * np.linalg.solve(np.cov(x.T), z.T).T, axis=1)
df["excluded"] = df.D2 > chi2.ppf(.999,len(items))
df["edu"] = df.Moderator.map({1:"Yes",2:"No"})
for sample, subset in [("full",df),("clean",df.loc[~df.excluded])]:
    prior = pd.read_csv(project/f"data/processed/analysis_ready_{sample}.csv")
    short = [s[0] + ''.join(filter(str.isdigit,s)) for s in items]
    np.testing.assert_array_equal(subset[items].values,prior[short].values)
    np.testing.assert_array_equal(subset.Moderator, prior.MOD)
    np.testing.assert_allclose(subset.D2,prior.Mahalanobis_sq)
blocks["NORM6items"] = blocks["NORM"]
blocks["NORM"] = blocks["NORM"][:5]
rows=[]
for key, cols in blocks.items():
    df[key]=df[cols].mean(axis=1)
    for samp,sub in [("all",df),("analytic",df[~df.excluded])]:
        for group,d in [("both",sub),*sub.groupby("edu")]:
            a=d[cols]; k=len(cols)
            alpha=k/(k-1)*(1-a.var().sum()/a.sum(axis=1).var())
            rows.append((samp,group,key,len(d),k,d[key].mean(),d[key].std(),d[key].median(),d[key].min(),d[key].max(),alpha))
pd.DataFrame(rows,columns="sample group scale n items mean sd median min max alpha".split()).to_csv(out/"descriptives_reliability.csv",index=False)
df.to_csv(out/"responses.csv",index=False)
df.loc[df.excluded,["excel_row","edu","D2"]].to_csv(out/"excluded_rows.csv",index=False)
d=df.loc[~df.excluded]
d[blocks["INTENT"]].corr().to_csv(out/"intention_item_correlations.csv")
d[list(blocks)].corr().to_csv(out/"observed_composite_correlations.csv")
d.groupby("edu")[items].agg(["min","max","nunique"]).T.to_csv(out/"item_range_by_group.csv")
# Preserve the archived descriptive table's statistics and final-model item sets.
statistics={}
for scale in ["INTENT","COG","REG","NORM"]:
    k=len(blocks[scale]); values=d[scale]
    counts=d[blocks[scale]].sum(axis=1).value_counts()
    modes=sorted(counts[counts==counts.max()].index)
    statistics[scale]=[len(values),values.isna().sum(),values.mean(),values.sem(),
                       values.median(),", ".join(f"{s/k:.4f}" for s in modes),
                       values.std(),values.var(),values.min(),values.max(),values.max()-values.min()]
pd.DataFrame(statistics,index=["N valid","N missing","Mean","SE mean","Median","Mode(s)",
    "SD","Variance","Minimum","Maximum","Range"]).rename_axis("Statistic").to_csv(out/"final_descriptive_table.csv")
