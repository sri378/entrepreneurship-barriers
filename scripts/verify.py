"""Check the independent fit against the original lavaan outputs and downstream totals."""
from pathlib import Path
import numpy as np
import pandas as pd
t=Path(__file__).resolve().parents[1]/"tables"
def data(name):return pd.read_csv(t/(name+".csv"))
x=data("responses")
assert len(x)==292 and x.excluded.sum()==9
assert x.loc[~x.excluded].edu.value_counts().to_dict()=={"Yes":169,"No":114}
assert not x[[c for c in x if c[-1].isdigit() and c.startswith(("COG","REG","NORM","INTENT"))]].duplicated().any()
l=data("crosscheck_loadings").query("items==21")
np.testing.assert_allclose(l.ordinal_DWLS_loading,l.archived_lavaan_loading,atol=.00002)
f=data("independent_scaled_fit").query('sample=="analytic"').set_index("model")
old=data("archived_fit_family_audit").set_index("Model")
assert list(f.df)==[183,366,429,446]
np.testing.assert_allclose(f.loc[["pooled","metric"],"chisq"],old.loc[["CFA_Refined","MG_Free"],"chisq"],atol=.001)
p=data("independent_original_scale_paths").query('sample=="analytic"')
q=data("archived_group_paths")
np.testing.assert_allclose(p.b,q.est,atol=.00003)
np.testing.assert_allclose(p.beta,q["std.all"],atol=.00002)
np.testing.assert_allclose(p.se,q.se,atol=.0003)
assert max(abs(data("independent_legacy_wald").query('sample=="analytic" and barrier=="COG"').Wald-6.629))<.01
r=data("independent_restricted_fits").query('sample=="analytic" and barrier=="joint"').iloc[0]
assert abs(r.restricted_chisq-870.7483)<.001
evals=data("prediction_folds")
assert len(evals)==96 and (evals.groupby(["cohort","fold"]).model.nunique()==3).all()
assert np.all(evals.train+evals.test==evals.cohort.map({"screened":283,"all":292}))
assert not data("shap_holdout").isna().any().any()
print("PASS: screening, row uniqueness, group counts, CFA, group paths, SEs, fit, Wald, restricted fits and prediction folds.")
