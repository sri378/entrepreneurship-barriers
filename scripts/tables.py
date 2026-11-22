"""Produce the manuscript workbook from audited CSVs; keep provenance per worksheet."""
from pathlib import Path
import pandas as pd
import numpy as np
from openpyxl.styles import Font,PatternFill,Alignment
from openpyxl.utils import get_column_letter
root=Path(__file__).resolve().parents[1]
out=root/"tables"
def read(name,**kwargs):return pd.read_csv(out/(name+".csv"),**kwargs)
book={}
def add(title,source,data):
    book[title]=(source,data)
add("Resolution map","Supervisor comments and manuscript locations",pd.read_csv(root/"supervisor_resolutions.tsv",sep="\t"))
add("A1 profile","Secondary (pack), except exposure counts",read("A1_profile"))
add("A2 study level","Secondary (pack), no demographic microdata",read("A2_module_by_level"))
add("A3 exclusions","Excel; original workbook row includes header",read("excluded_rows"))
desc=read("descriptives_reliability")
add("A4 descriptives","Excel; analytic/full and group membership explicit",desc)
add("A4 final table","Original descriptive-table statistics, recomputed on 283 and final item set",read("final_descriptive_table"))
add("A5 intention coding","Pearson correlations of six as-coded items in N=283",read("intention_item_correlations").rename(columns={"Unnamed: 0":"item"}))
load=read("crosscheck_loadings")
add("B1 loadings","Independent ordinal DWLS and original lavaan estimates",load)
rel=read("crosscheck_reliability")
rel["alpha"]=[desc.query('sample=="analytic" and group=="both"').set_index("scale").loc[
    "NORM6items" if k=="NORM" and n==22 else k,"alpha"] for n,k in zip(rel["items"],rel.construct)]
rel["sqrt_AVE"]=rel.AVE**.5
add("B2 reliability","Excel raw alpha and ordinal response-scale CR/AVE",rel)
for n in [21,22]:
    for key,label in [("fl","FL"),("htmt","HTMT")]:
        add(f"B3 {label} {n}", "Excel ordinal model; arithmetic HTMT or latent correlations with sqrt(AVE) diagonal",
        read(f"crosscheck_{key}_{n}").rename(columns={"Unnamed: 0":"construct"}))
paths=pd.concat([read("crosscheck_paths_"+str(n)).assign(items=n) for n in [21,22]],ignore_index=True)
add("B4 removal paths","Independent ordinal pooled fits",paths.rename(columns={"Unnamed: 0":"barrier"}))
add("B5 archived fit","Original lavaan unscaled columns; last column recomputed from rounded chi-square",read("archived_fit_family_audit"))
add("B6 group fit","Archived lavaan unscaled; two-group measurement constrained, structural paths free",read("archived_group_fit"))
add("B7 pooled paths","Archived primary lavaan SEM, N=283. Legacy Beta column is unstandardised.",read("archived_pooled_paths"))
add("C1 scaled fit","Independent mean/variance-adjusted reproduction. Confirm in native R.",read("independent_scaled_fit"))
add("C1 invariance changes","Independent adjusted difference approximation; R script uses native Satorra test",read("independent_invariance_changes"))
add("C2 primary paths","Archived R/lavaan estimates and intervals on b; 1=Yes, 2=No",read("archived_group_paths"))
add("C2 paths and beta CI","Independent reconstruction using original latent scaling",read("independent_original_scale_paths"))
add("C2 marker contrasts","Independent marker units, Yes minus No and Wald tests",read("independent_wald"))
wald=read("independent_legacy_wald")
wald["Bonferroni_p"]=np.where(wald.barrier=="joint",np.nan,np.minimum(1,wald.p*3))
add("C3 original scale Wald","Independent reconstruction of original scale; joint Wald distinct from joint LRT",wald)
add("C3 archived cognitive","Original R/lavaan Wald test; compare with reconstruction",read("archived_cognitive_wald"))
add("C3 archived joint","Original R/lavaan Satorra scaled difference test",read("archived_joint_difference_test"))
add("D1 holdout","Unseen respondents; train-only fit and inner tuning",read("prediction_holdout"))
cv=read("prediction_folds").query("fold>0").groupby(["cohort","model"])[["rmse","mae","r2"]].agg(["mean","std"])
cv.columns=["_".join(c) for c in cv.columns]
add("D1 repeated CV","Fold means and SD, 5 outer folds x 3 repetitions",cv.reset_index())
add("D2 permutation","Increase in test-fold RMSE, average and SD",read("permutation_summary"))
add("D2 SHAP","Exact interventional SHAP on 20% holdout; signed correlation for direction",read("shap_holdout"))
add("D3 overfitting","1,000-tree full-depth RF, default leaf size",read("untuned_overfit"))
add("D4 selected settings","0 indicates holdout model; 1–15 indicate outer folds",read("prediction_tuning"))
with pd.ExcelWriter(root/"Corrected_tables.xlsx",engine="openpyxl") as w:
    index=pd.DataFrame([(k,v[0]) for k,v in book.items()],columns=["Worksheet","Provenance and interpretation"])
    for title,data in [("Read first",index),*((k,v[1]) for k,v in book.items())]:
        data.to_excel(w,sheet_name=title,index=False)
        sh=w.sheets[title]; sh.freeze_panes="B2"; sh.auto_filter.ref=sh.dimensions
        for cell in sh[1]:
            cell.fill=PatternFill("solid",fgColor="174B55"); cell.font=Font(color="FFFFFF",bold=True)
        for col in sh.columns:
            width=max(11,min(86,max(len(str(c.value or "")) for c in col)+2))
            sh.column_dimensions[get_column_letter(col[0].column)].width=width
            for c in col[1:]:
                c.alignment=Alignment(vertical="top",wrap_text=True)
                if isinstance(c.value,float): c.number_format="0.0000" if abs(c.value)>=.0001 or c.value==0 else "0.00E+00"
        if title in ["Resolution map","Read first"]:
            for i in range(2,sh.max_row+1):sh.row_dimensions[i].height=62 if title=="Resolution map" else 30
