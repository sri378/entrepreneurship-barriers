"""Repeated nested CV and fixed holdout. Row means need no estimated preprocessing."""
import itertools
import math
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error,root_mean_squared_error,r2_score
from sklearn.model_selection import GridSearchCV,KFold,RepeatedKFold,train_test_split

out=Path(__file__).resolve().parents[1]/"tables"
features=["COG","REG","NORM"]
df=pd.read_csv(out/"responses.csv")
metrics=[]; imps=[]; shap_rows=[]; tuning=[]
def explain(model,bg,test):
    """Exact marginal interventional Shapley values, empirical training background."""
    n,p=test.shape
    values={}
    for size in range(p+1):
        for subset in itertools.combinations(range(p),size):
            hybrid=np.broadcast_to(bg,(n,*bg.shape)).copy()
            for j in subset:
                hybrid[:,:,j]=test[:,j,None]
            values[frozenset(subset)]=model.predict(hybrid.reshape(-1,p)).reshape(n,-1).mean(1)
    phi=np.zeros_like(test)
    for subset,v in values.items():
        for j in set(range(p))-subset:
            phi[:,j]+=(values[subset|{j}]-v)/(p*math.comb(p-1,len(subset)))
    np.testing.assert_allclose(phi.sum(1)+values[frozenset()],model.predict(test),atol=1e-10)
    return phi
for cohort,d in [("all",df),("screened",df[~df.excluded])]:
    X=d[features].to_numpy(); y=d.INTENT.to_numpy()
    hold=train_test_split(np.arange(len(d)),test_size=.2,random_state=42)
    cv=RepeatedKFold(n_splits=5,n_repeats=3,random_state=7)
    for fold,(tr,te) in enumerate([hold,*cv.split(X)]):
        search=GridSearchCV(RandomForestRegressor(n_estimators=120,random_state=42),
                 {"max_depth":[3,None],"min_samples_leaf":[5,15],"max_features":[1,3]},
                 cv=KFold(n_splits=5 if fold==0 else 3,shuffle=True,random_state=13),
                 scoring="neg_root_mean_squared_error",n_jobs=2).fit(X[tr],y[tr])
        rf=search.best_estimator_
        tuning.append(dict(cohort=cohort,fold=fold,**search.best_params_))
        for name,model in [("RF",rf),("OLS",LinearRegression().fit(X[tr],y[tr])),
                           ("mean",DummyRegressor().fit(X[tr],y[tr]))]:
            pred=model.predict(X[te])
            metrics.append([cohort,fold,len(tr),len(te),name,root_mean_squared_error(y[te],pred),
                            mean_absolute_error(y[te],pred),r2_score(y[te],pred)])
        imp=permutation_importance(rf,X[te],y[te],scoring="neg_root_mean_squared_error",n_repeats=20,random_state=fold)
        for feat,v in zip(features,imp.importances_mean):
            imps.append([cohort,fold,feat,v])
        if fold==0:
            phi=explain(rf,X[tr],X[te])
            for j,feat in enumerate(features):
                shap_rows.append([cohort,feat,np.abs(phi[:,j]).mean(),np.corrcoef(X[te,j],phi[:,j])[0,1]])
metrics=pd.DataFrame(metrics,columns="cohort fold train test model rmse mae r2".split())
metrics.to_csv(out/"prediction_folds.csv",index=False)
metrics[metrics.fold>0].groupby(["cohort","model"])[["rmse","mae","r2"]].agg(["mean","std"]).to_csv(out/"prediction_nested.csv")
metrics[metrics.fold==0].to_csv(out/"prediction_holdout.csv",index=False)
pd.DataFrame(tuning).to_csv(out/"prediction_tuning.csv",index=False)
imp=pd.DataFrame(imps,columns=["cohort","fold","feature","rmse_increase"])
imp.to_csv(out/"permutation_folds.csv",index=False)
imp[imp.fold>0].groupby(["cohort","feature"]).rmse_increase.agg(["mean","std"]).to_csv(out/"permutation_summary.csv")
pd.DataFrame(shap_rows,columns=["cohort","feature","mean_abs_SHAP","correlation_with_feature"]).to_csv(out/"shap_holdout.csv",index=False)
overfit=[]
for cohort,d in [("all",df),("screened",df[~df.excluded])]:
    tr,te=train_test_split(np.arange(len(d)),test_size=.2,random_state=42)
    X=d[features].to_numpy(); y=d.INTENT.to_numpy()
    model=RandomForestRegressor(n_estimators=1000,random_state=42).fit(X[tr],y[tr])
    overfit.append([cohort,model.score(X[tr],y[tr]),model.score(X[te],y[te])])
pd.DataFrame(overfit,columns=["cohort","train_R2","holdout_R2"]).to_csv(out/"untuned_overfit.csv",index=False)
