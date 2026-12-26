"""Reproduce the numerical study and the ML experiment; generates the public site."""
import argparse, hashlib, io, json, math, urllib.request, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from sklearn.model_selection import train_test_split, KFold, GridSearchCV, cross_val_score, learning_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import TransformedTargetRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from sklearn.neural_network import MLPRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, balanced_accuracy_score, confusion_matrix
from sklearn.inspection import permutation_importance
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
import sklearn, scipy, contextlib, sys

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'/'Data_for_UCI_named.csv'; DOCS=ROOT/'figures'
URL='https://archive.ics.uci.edu/static/public/471/electrical+grid+stability+simulated+data.zip'
SEED=42

def numerical():
    E,X,P,Q=1.,.4,-.8,-.3
    tol=1e-10; x0=np.array([0.,1.]); limit=100
    def f(x):
        d,v=x
        return np.array([E*v*np.sin(d)/X-P,(v*v-E*v*np.cos(d))/X-Q])
    def jac(x):
        d,v=x
        return np.array([[E*v*np.cos(d)/X,E*np.sin(d)/X],[E*v*np.sin(d)/X,(2*v-E*np.cos(d))/X]])
    out={}; histories={}
    for name in ['Newton–Raphson','Broyden']:
        x=x0.copy(); B=jac(x); hist=[float(np.linalg.norm(f(x),np.inf))]
        for _ in range(limit):
            if hist[-1]<=tol: break
            J=jac(x) if name=='Newton–Raphson' else B
            s=np.linalg.solve(J,-f(x)); y=f(x+s)-f(x)
            if name=='Broyden': B=B+np.outer(y-B@s,s)/(s@s)
            x=x+s; hist.append(float(np.linalg.norm(f(x),np.inf)))
        assert hist[-1]<=tol, name
        out[name]={'voltage_pu':float(x[1]),'angle_rad':float(x[0]),'angle_deg':float(np.degrees(x[0])), 'iterations_count':len(hist)-1,'residual_pu':hist[-1]}
        histories[name]=hist
    # Eliminate angle: u=V^2. Select high-voltage branch by bracketing above vertex.
    def poly(u): return (u-X*Q)**2+(X*P)**2-E*E*u
    vertex=(E*E+2*X*Q)/2
    u=brentq(poly,vertex,2,xtol=1e-14); v=math.sqrt(u)
    d=math.atan2(X*P,u-X*Q)
    for row in out.values():
        row['voltage_check_abs_pu']=abs(row['voltage_pu']-v)
        row['angle_check_abs_rad']=abs(row['angle_rad']-d)
    result={'inputs':{'source_voltage_pu':E,'line_reactance_pu':X,'net_active_power_pu':P,'net_reactive_power_pu':Q,'initial_angle_rad':float(x0[0]),'initial_voltage_pu':float(x0[1]),'tolerance_pu':tol,'iteration_limit_count':limit},'solvers':out,'independent_check':{'voltage_pu':v,'angle_rad':d,'angle_deg':math.degrees(d),'residual_pu':float(np.linalg.norm(f([d,v]),np.inf))},'residual_history_pu':histories}
    h = 1e-6
    fd_checks = {}
    for label, state in [("Initial guess", x0), ("Verified solution", np.array([d, v]))]:
        J_exact = jac(state)
        J_fd = np.column_stack([
            (f(state + h*e) - f(state - h*e))/(2*h)
            for e in np.eye(2)
        ])
        errors = np.max(np.abs(J_exact - J_fd), axis=0)
        fd_checks[label] = {
            "max_angle_column_error_pu_per_rad": float(errors[0]),
            "max_voltage_column_error_pu_per_pu": float(errors[1])
        }
        assert np.all(errors < 1e-6), "Jacobian verification failed"
    result["finite_difference_check"] = {
        "angle_step_rad": h,
        "voltage_step_pu": h,
        "checks": fd_checks
    }
    result["iteration_table"] = [
        {"iteration_count": i, **{
            name: history[i] if i < len(history) else None
            for name, history in histories.items()
        }}
        for i in range(max(map(len, histories.values())))
    ]
    DOCS.mkdir(exist_ok=True)
    return result

def load():
    if not DATA.exists():
        DATA.parent.mkdir(exist_ok=True)
        with urllib.request.urlopen(URL,timeout=60) as r: raw=r.read()
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            name=next(n for n in z.namelist() if n.endswith('Data_for_UCI_named.csv'))
            DATA.write_bytes(z.read(name))
    return pd.read_csv(DATA)

def model_specs():
    def scaled(est): return TransformedTargetRegressor(regressor=make_pipeline(StandardScaler(),est),transformer=StandardScaler())
    return {
      'Kernel Ridge Regression':(scaled(KernelRidge(kernel='rbf')),{'regressor__kernelridge__alpha':[.01,.1],'regressor__kernelridge__gamma':[.02,.1]}),
      'Extra Trees Regression':(make_pipeline(ExtraTreesRegressor(random_state=SEED,n_estimators=200,n_jobs=2)),{'extratreesregressor__max_features':[.7,1.0],'extratreesregressor__min_samples_leaf':[1,3]}),
      'Multilayer Perceptron':(scaled(MLPRegressor(random_state=SEED,early_stopping=True,max_iter=600,n_iter_no_change=25)),{'regressor__mlpregressor__hidden_layer_sizes':[(64,32),(128,64)],'regressor__mlpregressor__alpha':[.0001,.001]}),
      'Histogram Gradient Boosting':(make_pipeline(HistGradientBoostingRegressor(random_state=SEED,max_iter=400,min_samples_leaf=20,l2_regularization=.1,early_stopping=False)),{'histgradientboostingregressor__learning_rate':[.05,.1],'histgradientboostingregressor__max_leaf_nodes':[15,31]}),
      'Gaussian Process Regression':(scaled(GaussianProcessRegressor(kernel=Matern(nu=2.5,length_scale_bounds='fixed'),optimizer=None,random_state=SEED)),{'regressor__gaussianprocessregressor__kernel__length_scale':[2.,5.],'regressor__gaussianprocessregressor__alpha':[.001,.03]})}

def ml():
    raw=load(); cols=[f'tau{i}' for i in range(1,5)]+[f'p{i}' for i in range(2,5)]+[f'g{i}' for i in range(1,5)]
    assert set(cols+['stab','stabf','p1'])<=set(raw.columns)
    assert not raw[cols+['stab']].isna().any().any()
    assert np.allclose(raw.p1,-raw[['p2','p3','p4']].sum(axis=1),atol=1e-7)
    assert np.array_equal(raw.stab.gt(0).to_numpy(),raw.stabf.eq('unstable').to_numpy())
    assert len(raw)==10000, 'Expected the original 10,000-row UCI dataset'
    # If duplicate feature vectors exist, remove all duplicated vectors except first;
    # verify that there are no contradictory targets before doing so.
    assert raw.groupby(cols,dropna=False).stab.nunique().max()==1
    df=raw.drop_duplicates(subset=cols).copy(); X=df[cols]; y=df.stab
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=SEED,stratify=y.gt(0))
    cv=KFold(n_splits=5,shuffle=True,random_state=SEED)
    specs=model_specs()
    models={}; rows={}; preds={}; near_cut=.01
    def evaluate(model):
        p=model.predict(Xte); tr=model.predict(Xtr); near=np.abs(yte)<=near_cut
        tn,fp,fn,tp=confusion_matrix(yte>0,p>0,labels=[False,True]).ravel()
        return {'MAE_s^-1':float(mean_absolute_error(yte,p)),'RMSE_s^-1':float(np.sqrt(mean_squared_error(yte,p))),'R2_dimensionless':float(r2_score(yte,p)),'train_MAE_s^-1':float(mean_absolute_error(ytr,tr)),'near_boundary_MAE_s^-1':float(mean_absolute_error(yte[near],p[near])) if near.any() else None,'balanced_accuracy_dimensionless':float(balanced_accuracy_score(yte>0,p>0)),'false_stable_count':int(fn),'unstable_recall_dimensionless':float(tp/(tp+fn))},p

    base = DummyRegressor(strategy="mean")
    dummy_cv = -cross_val_score(
        base, Xtr, ytr, cv=cv,
        scoring="neg_mean_absolute_error"
    )
    base.fit(Xtr, ytr)

    for name, (est, grid) in specs.items():
        print("Fitting", name, flush=True)

        search = GridSearchCV(
            est, grid, scoring="neg_mean_absolute_error",
            cv=cv, n_jobs=1, refit=True, error_score="raise"
        )

        search.fit(Xtr, ytr)
        models[name] = search.best_estimator_
        idx = search.best_index_

        rows[name] = {
            "CV_MAE_s^-1": float(-search.best_score_),
            "CV_MAE_std_s^-1": float(search.cv_results_["std_test_score"][idx]),
            "best_parameters": search.best_params_,
            "candidate_count": len(search.cv_results_["params"])
        }

    best = min(rows, key=lambda k: rows[k]["CV_MAE_s^-1"])

    print("Calculating learning curve", flush=True)

    sizes, train_scores, valid_scores = learning_curve(
        models[best], Xtr, ytr,
        train_sizes=[.2, .4, .6, .8, 1.0],
        cv=cv,
        scoring="neg_mean_absolute_error",
        shuffle=True,
        random_state=SEED,
        n_jobs=1,
        error_score="raise"
    )

    train_errors = -train_scores
    valid_errors = -valid_scores

    learning_diagnostics = [
        {
            "training_count": int(size),
            "training_MAE_s^-1": float(tr.mean()),
            "validation_MAE_s^-1": float(va.mean()),
            "validation_sd_s^-1": float(va.std()),
            "gap_s^-1": float(va.mean() - tr.mean())
        }
        for size, tr, va in zip(sizes, train_errors, valid_errors)
    ]

    fig, ax = plt.subplots()
    ax.plot(sizes, train_errors.mean(axis=1), "o-", label="Training MAE")
    ax.plot(sizes, valid_errors.mean(axis=1), "o-", label="Validation MAE")
    ax.fill_between(
        sizes,
        valid_errors.mean(axis=1) - valid_errors.std(axis=1),
        valid_errors.mean(axis=1) + valid_errors.std(axis=1),
        alpha=.15
    )
    ax.set(xlabel="Training observations (count)", ylabel="MAE (s^-1)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(DOCS/"learning_curve.png", dpi=150)
    plt.close(fig)

    print("Evaluating the fixed models on held-out data", flush=True)

    baseline, _ = evaluate(base)
    baseline["CV_MAE_s^-1"] = float(dummy_cv.mean())
    baseline["CV_MAE_std_s^-1"] = float(dummy_cv.std())

    for name, model in models.items():
        row, prediction = evaluate(model)
        rows[name].update(row)
        rows[name]["generalization_gap_s^-1"] = (
            row["MAE_s^-1"] - row["train_MAE_s^-1"]
        )
        rows[name]["baseline_improvement_percent"] = (
            100*(1-row["MAE_s^-1"]/baseline["MAE_s^-1"])
        )
        preds[name] = prediction

    test_best = min(rows, key=lambda k: rows[k]["MAE_s^-1"])

    residual = np.asarray(preds[best]) - np.asarray(yte)

    residual_diagnostics = {
        "mean_error_s^-1": float(residual.mean()),
        "median_error_s^-1": float(np.median(residual)),
        "error_sd_s^-1": float(residual.std()),
        "error_5th_percentile_s^-1": float(np.percentile(residual, 5)),
        "error_95th_percentile_s^-1": float(np.percentile(residual, 95)),
        "correlation_with_predictions_dimensionless": float(
            np.corrcoef(preds[best], residual)[0,1]
        )
    }

    fig, ax = plt.subplots()
    ax.scatter(preds[best], residual, s=8, alpha=.3)
    ax.axhline(0, color="black", linestyle="--")
    ax.set(xlabel="Predicted stability (s^-1)", ylabel="Prediction error (s^-1)")
    fig.tight_layout()
    fig.savefig(DOCS/"residual_analysis.png", dpi=150)
    plt.close(fig)

    imp=permutation_importance(models[best],Xte,yte,scoring='neg_mean_absolute_error',n_repeats=5,random_state=SEED,n_jobs=1)
    importance={k:float(v) for k,v in sorted(zip(cols,imp.importances_mean),key=lambda z:-z[1])}
    plot_predictions(yte,preds)
    fig,ax=plt.subplots(); ax.barh(list(importance)[::-1],list(importance.values())[::-1]); ax.set_ylabel('Feature'); ax.set_xlabel('Increase in MAE after permutation (s⁻¹)'); fig.tight_layout(); fig.savefig(DOCS/'importance.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5)); bins=np.linspace(min((p-yte).min() for p in preds.values()),max((p-yte).max() for p in preds.values()),36)
    for k,p in preds.items(): ax.hist(p-yte,bins=bins,histtype='step',linewidth=1.5,label=k)
    ax.set(xlabel='Prediction error (s⁻¹)',ylabel='Samples (count)'); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(DOCS/'residuals.png',dpi=150); plt.close(fig)
    return {'data':{'raw_rows_count':len(raw),'raw_columns_count':len(raw.columns),'duplicate_rows_count':int(raw.duplicated().sum()),'removed_feature_duplicates_count':len(raw)-len(df),'missing_cells_count':int(raw.isna().sum().sum()),'feature_count':len(cols),'features':cols,'train_count':len(Xtr),'test_count':len(Xte),'near_boundary_count':int((np.abs(yte)<=near_cut).sum()),'near_boundary_threshold_s^-1':near_cut,'seed_dimensionless':SEED,'folds_count':5,'sha256':hashlib.sha256(DATA.read_bytes()).hexdigest()},'baseline_reference_only':baseline,'learning_curve_diagnostics':learning_diagnostics,'residual_diagnostics':residual_diagnostics,'models':rows,'selected_by_CV_MAE':best,'lowest_test_MAE':test_best,'permutation_importance_s^-1':importance,'eda':{c:{'min':float(df[c].min()),'max':float(df[c].max()),'mean':float(df[c].mean()),'correlation_with_stab':float(df[c].corr(y))} for c in cols+['stab']}}


def plot_predictions(yte,preds):
    from matplotlib.ticker import MaxNLocator
    fig,axes=plt.subplots(2,3,figsize=(13,8),sharex=True,sharey=True); axes=axes.ravel()
    lo=min(yte.min(),*(v.min() for v in preds.values())); hi=max(yte.max(),*(v.max() for v in preds.values()))
    for ax,(name,p) in zip(axes,preds.items()):
        ax.scatter(yte,p,s=7,alpha=.35); ax.plot([lo,hi],[lo,hi],'k--'); ax.set(title=name,xlabel='Actual stability (s⁻¹)',ylabel='Predicted stability (s⁻¹)'); ax.xaxis.set_major_locator(MaxNLocator(5)); ax.yaxis.set_major_locator(MaxNLocator(5)); ax.label_outer()
    axes[-1].axis('off'); fig.tight_layout(); fig.savefig(DOCS/'predictions.png',dpi=150); plt.close(fig)


METRICS=[('CV_MAE_s^-1','Validation MAE (s⁻¹)',min),('MAE_s^-1','Test MAE (s⁻¹)',min),('RMSE_s^-1','Test RMSE (s⁻¹)',min),('R2_dimensionless','Standard test R² (dimensionless)',max),('CV_MAE_std_s^-1','CV MAE standard deviation (s⁻¹)',min),('near_boundary_MAE_s^-1','Near-boundary MAE (s⁻¹)',min),('false_stable_count','False-stable predictions (count)',min),('balanced_accuracy_dimensionless','Balanced accuracy (dimensionless)',max),('train_MAE_s^-1','Training MAE (s⁻¹)',None),('generalization_gap_s^-1','Test minus training MAE (s⁻¹)',None),('baseline_improvement_percent','Improvement over baseline (%)',max)]

# Presentation formatting only; all values still come from the saved experiment.
LABELS = {
    'source_voltage_pu': 'Source voltage E (p.u.)',
    'line_reactance_pu': 'Line reactance X (p.u.)',
    'net_active_power_pu': 'Specified active power P (p.u.)',
    'net_reactive_power_pu': 'Specified reactive power Q (p.u.)',
    'initial_angle_rad': 'Initial phase angle (rad)',
    'initial_voltage_pu': 'Initial voltage (p.u.)',
    'tolerance_pu': 'Convergence tolerance (p.u.)',
    'iteration_limit_count': 'Iteration limit (count)',
    'voltage_pu': 'Receiving voltage (p.u.)',
    'angle_rad': 'Phase angle (rad)',
    'angle_deg': 'Phase angle (°)',
    'iterations_count': 'Iterations (count)',
    'residual_pu': 'Final residual (p.u.)',
    'voltage_check_abs_pu': 'Absolute voltage difference vs. Brent (p.u.)',
    'angle_check_abs_rad': 'Absolute angle difference vs. Brent (rad)',
    'max_angle_column_error_pu_per_rad': 'Maximum angle-column error (p.u./rad)',
    'max_voltage_column_error_pu_per_pu': 'Maximum voltage-column error (p.u./p.u.)',
    'raw_rows_count': 'Dataset rows (count)',
    'raw_columns_count': 'Dataset columns (count)',
    'duplicate_rows_count': 'Duplicate rows (count)',
    'removed_feature_duplicates_count': 'Removed feature duplicates (count)',
    'missing_cells_count': 'Missing cells (count)',
    'feature_count': 'Input features (count)',
    'features': 'Input variables',
    'train_count': 'Training samples (count)',
    'test_count': 'Test samples (count)',
    'near_boundary_count': 'Near-boundary test samples (count)',
    'near_boundary_threshold_s^-1': 'Near-boundary threshold (s⁻¹)',
    'seed_dimensionless': 'Random seed (dimensionless)',
    'folds_count': 'Cross-validation folds (count)',
    'sha256': 'Recorded experiment CSV SHA-256 (raw file bytes)',
    'candidate_count': 'Hyperparameter candidates (count)',
    'MAE_s^-1': 'Test MAE (s⁻¹)',
    'RMSE_s^-1': 'Test RMSE (s⁻¹)',
    'R2_dimensionless': 'Standard test R² (dimensionless)',
    'test_R2_OS_dimensionless': 'Test R²_OS vs training-mean dummy (dimensionless)',
    'train_MAE_s^-1': 'Training MAE (s⁻¹)',
    'near_boundary_MAE_s^-1': 'Near-boundary MAE (s⁻¹)',
    'balanced_accuracy_dimensionless': 'Balanced accuracy (dimensionless)',
    'false_stable_count': 'False-stable predictions (count)',
    'unstable_recall_dimensionless': 'Unstable recall (dimensionless)',
    'CV_MAE_s^-1': 'CV mean MAE (s⁻¹)',
    'CV_MAE_std_s^-1': 'CV MAE standard deviation (s⁻¹)',
    'mean_error_s^-1': 'Mean prediction error (s⁻¹)',
    'median_error_s^-1': 'Median prediction error (s⁻¹)',
    'error_sd_s^-1': 'Prediction error standard deviation (s⁻¹)',
    'error_5th_percentile_s^-1': '5th percentile (s⁻¹)',
    'error_95th_percentile_s^-1': '95th percentile (s⁻¹)',
    'correlation_with_predictions_dimensionless': 'Correlation with predictions (dimensionless)',
    'alpha': 'Regularization α (dimensionless)',
    'gamma': 'RBF kernel γ (dimensionless)',
    'max_features': 'Maximum feature fraction (dimensionless)',
    'min_samples_leaf': 'Minimum leaf samples (count)',
    'hidden_layer_sizes': 'Hidden-layer neurons (counts)',
    'learning_rate': 'Boosting learning rate (dimensionless)',
    'max_leaf_nodes': 'Maximum leaf nodes per tree (count)',
    'length_scale': 'Matérn length scale (standardized-input units; dimensionless)',
    'noise_alpha': 'Gaussian Process diagonal noise variance α (standardized-target units squared; dimensionless)',
    'maximum_boosting_iterations_count': 'Maximum boosting iterations (count)',
    'minimum_leaf_samples_count': 'Minimum leaf samples (count)',
    'l2_regularization_dimensionless': 'L2 regularization (dimensionless)',
    'early_stopping': 'Early stopping enabled',
    'Matern_nu_dimensionless': 'Matérn smoothness ν (dimensionless)',
    'kernel_optimizer': 'Internal kernel optimizer',
    'number_of_trees_count': 'Trees (count)',
    'maximum_training_iterations_count': 'Maximum training iterations (count)',
    'patience_count': 'Early-stopping patience (count)',
}

def fmt(v):
    if v is None: return 'N/A'
    if isinstance(v,bool): return 'Yes' if v else 'No'
    if isinstance(v,float):
        val=f'{v:.9g}'
        if 'e' in val:
            mantissa, exponent=val.split('e')
            exp=str(int(exponent)).translate(str.maketrans('-0123456789','⁻⁰¹²³⁴⁵⁶⁷⁸⁹'))
            return mantissa.replace('-', '−') + ' × 10' + exp
        return val.replace('-', '−')
    if isinstance(v,int): return f'{v:,}'
    if isinstance(v,(list,tuple)): return ', '.join(fmt(x) for x in v)
    return str(v)

def eda_fmt(value):
    """Display EDA quantities to four decimal places; retain full precision in JSON."""
    return f'{value:.4f}'.replace('-', '−')

def metric_fmt(key, val):
    # R² is dimensionless, not a percentage. Keep the sign and small nonzero values visible.
    if key in ('R2_dimensionless', 'test_R2_OS_dimensionless'):
        return f'{val:.10f}'.rstrip('0').rstrip('.').replace('-', '−')
    return fmt(val)

def dummy_r2_audit(r):
    """Recompute the mean baseline on the original split, without retraining ML models."""
    m = r['machine_learning']
    data = m['data']
    if not DATA.is_file():
        raise FileNotFoundError('The repository CSV is needed for the baseline audit.')
    raw_bytes = DATA.read_bytes()
    lf_bytes = raw_bytes.replace(b'\r\n', b'\n')
    crlf_bytes = lf_bytes.replace(b'\n', b'\r\n')
    lf_hash = hashlib.sha256(lf_bytes).hexdigest()
    crlf_hash = hashlib.sha256(crlf_bytes).hexdigest()
    assert data['sha256'] in (lf_hash, crlf_hash), 'Dataset content differs from the saved experiment'
    df = pd.read_csv(DATA).drop_duplicates(subset=data['features'])
    X, y = df[data['features']], df.stab
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=data['test_count'], random_state=data['seed_dimensionless'],
        stratify=y.gt(0))
    assert len(ytr) == data['train_count'] and len(yte) == data['test_count']
    baseline = DummyRegressor(strategy='mean').fit(Xtr, ytr)
    yhat = baseline.predict(Xte)
    y_test = np.asarray(yte)
    sse = float(np.sum((y_test - yhat)**2))
    sst = float(np.sum((y_test - y_test.mean())**2))
    ratio = sse / sst
    test_r2 = 1.0 - ratio
    sklearn_r2 = float(r2_score(yte, yhat))
    train_r2 = float(r2_score(ytr, baseline.predict(Xtr)))
    saved = m['baseline_reference_only']
    assert math.isclose(test_r2, sklearn_r2, rel_tol=1e-8, abs_tol=1e-12)
    assert math.isclose(test_r2, saved['R2_dimensionless'], rel_tol=1e-7, abs_tol=1e-10)
    assert math.isclose(float(mean_absolute_error(yte, yhat)), saved['MAE_s^-1'],
                        rel_tol=1e-8, abs_tol=1e-10)
    return {
        'training_target_mean_s^-1': float(ytr.mean()),
        'test_target_mean_s^-1': float(yte.mean()),
        'test_SSE_s^-2': sse,
        'test_SST_s^-2': sst,
        'SSE_over_SST_dimensionless': ratio,
        'training_R2_dimensionless': train_r2,
        'test_R2_dimensionless': test_r2,
        'test_MAE_s^-1': float(mean_absolute_error(yte, yhat)),
        'train_stable_count':int((ytr<=0).sum()),'train_unstable_count':int((ytr>0).sum()),
        'test_stable_count':int((yte<=0).sum()),'test_unstable_count':int((yte>0).sum()),
        'test_near_boundary_count':int((np.abs(yte)<=data['near_boundary_threshold_s^-1']).sum()),
        'dataset_LF_SHA256': lf_hash,
        'dataset_CRLF_SHA256': crlf_hash,
    }

def mse_skill_score(model, baseline):
    # Same test observations and units; RMSE squared gives MSE.
    # Held-out benchmark-relative R²_OS (MSE skill), not sklearn's test-mean R².
    return 1.0 - (model['RMSE_s^-1']/baseline['RMSE_s^-1'])**2

def numerical_evidence(n):
    """Recompute numerical checks from inputs and the saved solution."""
    p=n['inputs']
    E,X,P,Q=(p[k] for k in ('source_voltage_pu','line_reactance_pu','net_active_power_pu','net_reactive_power_pu'))
    d0,v0=p['initial_angle_rad'],p['initial_voltage_pu']
    def powers(d,v): return np.array([E*v*np.sin(d)/X,(v*v-E*v*np.cos(d))/X])
    f0=powers(d0,v0)-np.array([P,Q])
    jac=np.array([[E*v0*np.cos(d0)/X,E*np.sin(d0)/X],[E*v0*np.sin(d0)/X,(2*v0-E*np.cos(d0))/X]])
    step=np.linalg.solve(jac,-f0)
    d,v=n['independent_check']['angle_rad'],n['independent_check']['voltage_pu']
    recovered=powers(d,v)
    vertex=(E*E+2*X*Q)/2
    upper=2.0
    def poly(u): return (u-X*Q)**2+(X*P)**2-E*E*u
    return {
        'initial_active_mismatch_pu':float(f0[0]),'initial_reactive_mismatch_pu':float(f0[1]),
        'initial_analytic_J':jac.tolist(),'first_angle_correction_rad':float(step[0]),'first_voltage_correction_pu':float(step[1]),
        'first_angle_rad':float(d0+step[0]),'first_voltage_pu':float(v0+step[1]),
        'first_residual_pu':float(np.max(np.abs(powers(d0+step[0],v0+step[1])-np.array([P,Q])))),
        'Brent_lower_u_pu_squared':vertex,'Brent_upper_u_pu_squared':upper,
        'Brent_lower_polynomial_pu_squared':float(poly(vertex)),'Brent_upper_polynomial_pu_squared':float(poly(upper)),
        'Brent_u_solution_pu_squared':v*v,
        'recovered_active_power_pu':float(recovered[0]),'recovered_reactive_power_pu':float(recovered[1]),
        'voltage_drop_pu':E-v,'voltage_drop_percent_of_source':100*(E-v)/E
    }

def enrich_results(r):
    """Materialise derived report metrics; raw model predictions and standard R² are unchanged."""
    r['numerical']['worked_evidence']=numerical_evidence(r['numerical'])
    m=r.get('machine_learning')
    if m:
        base=m['baseline_reference_only']
        for row in [base,*m['models'].values()]:
            row['test_R2_OS_dimensionless']=mse_skill_score(row,base)
        m['metric_definitions']={
            'test_R2_OS_dimensionless':'1 - SSE_model/SSE_training_mean_dummy on the same test samples; primary table and comparison graph; also MSE skill.',
            'R2_dimensionless':'Conventional sklearn test-mean R² = 1 - SSE_model/SST_test; secondary report for learned models; raw dummy value may be negative.',
            'MAE_s^-1':'Mean absolute error in original target units; training-only CV MAE selects the model.',
            'RMSE_s^-1':'Root mean squared error in original target units.'
        }
    return r

def plot_summary_figures(r):
    """Recreate convergence and comparison figures exclusively from recorded numerical metrics."""
    DOCS.mkdir(exist_ok=True)
    n=r['numerical']; hist=n['residual_history_pu']; tol=n['inputs']['tolerance_pu']
    fig,ax=plt.subplots(figsize=(8.3,4.6))
    for (name,vals),color,marker in zip(hist.items(),['#147d92','#db7b24'],['o','s']):
        ax.semilogy(range(len(vals)),vals,marker+'-',color=color,label=name,linewidth=2,markersize=5)
        ax.annotate(f'{len(vals)-1} updates', (len(vals)-1,vals[-1]),xytext=(-14,-18 if name=='Broyden' else 12),textcoords='offset points',ha='right',color=color,fontsize=10)
    ax.axhline(tol,color='#444444',ls='--',label=f'Stopping tolerance = {tol:.0e} p.u.')
    ax.set(xlabel='Iteration (update count)',ylabel='Maximum absolute power mismatch (p.u.)',title='Power-flow solver convergence')
    ax.set_xticks(range(max(map(len,hist.values())))); ax.grid(alpha=.22,which='major'); ax.legend(loc='upper right'); fig.tight_layout(); fig.savefig(DOCS/'convergence.png',dpi=170); plt.close(fig)
    m=r.get('machine_learning')
    if not m: return
    rows={'Dummy mean':m['baseline_reference_only'],**m['models']}
    names=list(rows)
    display=['Dummy mean','Kernel Ridge','Extra Trees','MLP','Histogram Gradient Boosting','Gaussian Process']
    colors=['#9ca6ac' if name=='Dummy mean' else '#147d92' if name==m['selected_by_CV_MAE'] else '#71879a' for name in names]
    y=np.arange(len(names))
    fig,(a,b)=plt.subplots(1,2,figsize=(13,5.3),sharey=True,gridspec_kw={'width_ratios':[1.05,1]})
    for ax,key,fmt,label,xmax in [(a,'MAE_s^-1','%.5f','Test MAE (s⁻¹, lower is better)',max(row['MAE_s^-1'] for row in rows.values())*1.22),(b,'test_R2_OS_dimensionless','%.5f','Test R²_OS (dimensionless, higher is better)',1.0)]:
        bars=ax.barh(y,[row[key] for row in rows.values()],color=colors,height=.66)
        if key=='test_R2_OS_dimensionless':
            for patch,row in zip(bars,rows.values()):
                v=row[key]
                if v>0.12: ax.text(v-.018,patch.get_y()+patch.get_height()/2,fmt%v,ha='right',va='center',fontsize=9,color='white',fontweight='bold')
                else: ax.text(v+.012,patch.get_y()+patch.get_height()/2,fmt%v,ha='left',va='center',fontsize=9,color='black')
        else: ax.bar_label(bars,fmt=fmt,padding=4,fontsize=9)
        ax.set_xlim(min(0,min(row[key] for row in rows.values())*1.1),xmax); ax.set_xlabel(label); ax.grid(axis='x',alpha=.18); ax.set_axisbelow(True)
    a.set_yticks(y,display); a.invert_yaxis()
    b.axvline(1,color='#444444',linestyle=':',linewidth=1)
    fig.suptitle('Same test observations | Dummy benchmark in grey | CV-selected model in teal',fontsize=13)
    fig.tight_layout(rect=[0,0,1,.94]); fig.savefig(DOCS/'mae.png',dpi=170); plt.close(fig)

def report_summary(r):
    m = r.get('machine_learning')
    if not m:
        return {'numerical_worked_evidence':numerical_evidence(r['numerical'])}
    base = m['baseline_reference_only']
    rows=m['models']
    cv_order=sorted(rows,key=lambda k:rows[k]['CV_MAE_s^-1'])
    best,runner=cv_order[:2]
    test_order=sorted(rows,key=lambda k:rows[k]['MAE_s^-1'])
    lc=m['learning_curve_diagnostics']
    audit=dummy_r2_audit(r)
    w=rows[best]
    return {
        'selected_model_score_calculation':{'test_count':m['data']['test_count'],'model_test_RMSE_s^-1':w['RMSE_s^-1'],'model_test_SSE_s^-2':m['data']['test_count']*w['RMSE_s^-1']**2,'dummy_test_SSE_s^-2':audit['test_SSE_s^-2'],'test_mean_SST_s^-2':audit['test_SST_s^-2'],'test_R2_OS_dimensionless':w['test_R2_OS_dimensionless'],'standard_test_R2_dimensionless':w['R2_dimensionless']},
        'numerical_worked_evidence':numerical_evidence(r['numerical']),
        'model_count':len(rows),
        'test_R2_OS_vs_training_mean_dummy_dimensionless':{
            name:row['test_R2_OS_dimensionless']
            for name,row in {'Dummy mean':base, **rows}.items()
        },
        'dummy_R2_dimensionless': base['R2_dimensionless'],
        'dummy_R2_decimal': f"{base['R2_dimensionless']:.10f}",
        'dummy_R2_independent_audit': audit,
        'CV_rank':cv_order, 'test_MAE_rank':test_order,
        'search_grids': {name:grid for name,(_,grid) in model_specs().items()},
        'random_seed_locations': ['train_test_split','shuffled KFold','ExtraTreesRegressor','MLPRegressor','HistGradientBoostingRegressor','GaussianProcessRegressor (optimizer disabled)','learning_curve shuffle','permutation_importance'],
        'number_of_permutation_repeats_count':5,
        'CV_runner_up_minus_winner_MAE_s^-1':rows[runner]['CV_MAE_s^-1']-rows[best]['CV_MAE_s^-1'],
        'validation_MAE_change_s^-1':lc[-1]['validation_MAE_s^-1']-lc[0]['validation_MAE_s^-1'],
        'learning_curve_gap_change_s^-1':lc[-1]['gap_s^-1']-lc[0]['gap_s^-1'],
        'fixed_model_settings': {
            'Kernel Ridge Regression': {'kernel':'RBF'},
            'Extra Trees Regression': {'number_of_trees_count':200},
            'Multilayer Perceptron': {'activation':'ReLU','optimizer':'Adam','maximum_training_iterations_count':600,'early_stopping':True,'patience_count':25},
            'Histogram Gradient Boosting': {'maximum_boosting_iterations_count':400,'minimum_leaf_samples_count':20,'l2_regularization_dimensionless':0.1,'early_stopping':False},
            'Gaussian Process Regression': {'Matern_nu_dimensionless':2.5,'kernel_optimizer':'None (grid-selected)'},
        },
        'required_package_versions': dict(line.strip().split('==', 1)
            for line in (ROOT/'requirements.txt').read_text(encoding='utf-8').splitlines()
            if '==' in line),
    }

def display_label(k):
    return LABELS.get(k, k)

def kv(d, value_heading='Value'):
    return '| Quantity | '+value_heading+' |\n|---|---:|\n'+''.join(f'| {display_label(k)} | {metric_fmt(k,v)} |\n' for k,v in d.items())

def reorder_sections(body, order):
    import re
    parts=re.split(r'(?m)(?=^## )',body)
    sections={part.splitlines()[0][3:]:part for part in parts if part.startswith('## ')}
    if set(sections) != set(order):
        return body
    return '\n\n'.join(sections[name].rstrip() for name in order)+'\n'

def page(name,title,body,experiment=None):
    captions = {
        "convergence": "Each point is the maximum absolute mismatch from the iteration table. The dashed line is the stopping tolerance; both curves cross it, Newton first. The labels show the count of actual state updates.",
        "mae": "Held-out MAE for all trained models; the shortest bar indicates the smallest observed error.",
        "predictions": "Actual-versus-predicted stability for every trained model; points near the diagonal indicate closer predictions.",
        "residuals": "The prediction error distributions show how the models differ on a common set of histogram bins.",
        "importance": "The larger the increase in MAE after shuffling, the more the selected model relies on that feature.",
        "learning_curve": "Training and validation errors for the CV-selected estimator at increasing sample sizes.",
        "residual_analysis": "Predicted-versus-actual error of the CV-selected model; the horizontal line marks zero error."
    }


    if experiment:
        m=experiment
        rmse=min(m['models'],key=lambda k:m['models'][k]['RMSE_s^-1'])
        winner=m['lowest_test_MAE']
        best=m['selected_by_CV_MAE']
        lc=m['learning_curve_diagnostics']
        start,end=lc[0],lc[-1]
        top=max(m['permutation_importance_s^-1'],key=m['permutation_importance_s^-1'].get)
        captions.update({
          'mae':f"Both panels use the same held-out comparison table, including the dummy. The left panel shows MAE; {winner} has the lowest observed error. The right panel shows benchmark-relative test R²_OS; the dummy is exactly zero, all five regressors lie in the unit interval, and higher is better. Teal identifies {best}, selected using training CV only.",
          'predictions':f"Horizontal axis: actual stab; vertical axis: predicted stab, both in s⁻¹. Each point is a held-out prediction. The diagonal means exact prediction; departures show error. {rmse} has the lowest test RMSE, not necessarily the lowest MAE.",
          'residuals':f"Horizontal axis: predicted minus actual stab (s⁻¹); vertical axis: test observations per bin (count). All models use the same bins; {rmse} has the lowest test RMSE, which reflects large errors more strongly than MAE.",
          'importance':f"{top} has the greatest measured permutation importance for {best}; predictive dependence is not causation.",
          'learning_curve':f"For {best}, mean validation MAE changes from {fmt(start['validation_MAE_s^-1'])} to {fmt(end['validation_MAE_s^-1'])} s⁻¹ as training observations increase.",
          'residual_analysis':f"Mean error for {best} is {fmt(m['residual_diagnostics']['mean_error_s^-1'])} s⁻¹; the horizontal line is zero error.",
        })

    if name == 'index.md':
        body = """## Project purpose

Electrical-grid studies must answer both operating-point and stability questions. This project uses numerical computation and supervised machine learning to investigate them separately.

<div class="explain-grid">
<div><strong>Numerical question</strong><p>What voltage and phase angle satisfy specified active and reactive power in a lossless AC network? Compare nonlinear solvers using equal inputs and a common residual tolerance.</p></div>
<div><strong>Prediction question</strong><p>Can reaction delays, normalized power and control coefficients predict the continuous simulated stability margin? Compare regression models using training-only cross-validation and the same held-out observations.</p></div>
<div><strong>Engineering interpretation</strong><p>Calculate a valid operating point, quantify prediction error, and assess sign mistakes near the stability boundary. Neither study alone establishes the security of a real grid.</p></div>
</div>

""" + body
        body=body.replace('- [Numerical study](numerical.html)\n- [Dataset and model comparison](model.html)\n- [Presentation](presentation.html)\n- [Code and reproducibility](code.html)', '''<div class="project-grid">
<a class="project-card" href="numerical.html"><strong>Numerical study</strong><span>AC power flow, solver convergence and independent verification.</span></a>
<a class="project-card" href="model.html"><strong>Dataset and model comparison</strong><span>Five regression models, their errors and diagnostic evidence.</span></a>
<a class="project-card" href="presentation.html"><strong>Presentation</strong><span>Course slides and original walkthrough.</span></a>
<a class="project-card" href="code.html"><strong>Code and reproducibility</strong><span>Run commands, source references and AI-use disclosure.</span></a>
</div>''')
    lines = []
    for line in body.splitlines():
        lines.append(line)
        for figure, caption in captions.items():
            if f"(figures/{figure}.png)" in line:
                lines.extend(["", f"*Figure: {caption}*", ""])
    body = "\n".join(lines)

    if name == "code.md":
        before, _, rest = body.partition("\n## AI use\n")
        ai, _, software = rest.partition("\n## Software versions\n")
        body = before.rstrip() + "\n\n## Software versions\n" + software.strip() + "\n\n## AI use\n" + ai.strip()
    nav='[Home](index.html) · [Numerical](numerical.html) · [Model](model.html) · [Presentation](presentation.html) · [Code](code.html)'.strip()
    if name in ('numerical.md','model.md'):
        links = {
            'numerical.md': [('Problem and equations','problem-and-equations'),('Inputs','inputs'),('Solver algorithms','solver-algorithms'),('Worked first iteration','worked-first-iteration-and-power-check'),('Iteration history','iteration-history'),('Solver comparison','solver-comparison'),('Newton–Raphson','newtonraphson'),('Broyden','broyden'),('Independent verification','independent-verification'),('Jacobian check','finite-difference-jacobian-check'),('Physical interpretation','physical-interpretation')],
            'model.md': [('Data and task','data-and-task'),('Dataset audit','dataset-audit'),('Exploratory statistics','exploratory-statistics'),('EDA and validation decisions','eda-decisions-and-validation-protocol'),('Models and validation','models-and-validation'),('Selected hyperparameters','selected-hyperparameters'),('Unified model comparison','unified-model-comparison'),('Understanding the metrics','understanding-the-metrics'),('Mean baseline','mean-baseline'),('Learning curve','learning-curve'),('Residual analysis','quantitative-residual-analysis'),('Permutation importance','permutation-importance-for-the-cv-selected-model'),('Conclusion','discussion-and-conclusion')]
        }[name]
        nav += '\n\n<div class="jump-links"><strong>On this page</strong>' + ''.join(f'<a href="#{anchor}">{label}</a>' for label,anchor in links) + '</div>' 
    (ROOT/name).write_text(f'---\nlayout: default\ntitle: "{title}"\n---\n\n# {title}\n\n{nav}\n\n{body}\n',encoding='utf-8')

def site(r):
    n=r['numerical']; m=r.get('machine_learning'); a=n['solvers']['Newton–Raphson']; b=n['solvers']['Broyden']
    ml_abstract='Machine learning results are pending. Run the complete experiment before submission.' if not m else f"The expanded study compares Kernel Ridge, Extra Trees, Multilayer Perceptron, Histogram Gradient Boosting and Gaussian Process regressors on the UCI electrical grid stability data. Training-only cross-validation selects {m['selected_by_CV_MAE']}; the lowest observed held-out MAE belongs to {m['lowest_test_MAE']} ({fmt(m['models'][m['lowest_test_MAE']]['MAE_s^-1'])} s⁻¹). The primary comparison uses benchmark-relative R²_OS against the training-mean dummy; conventional R² is shown separately for the learned models, with the exact dummy value in the baseline audit. Model selection uses CV MAE, not either R² definition. Simulated data cannot establish real-world reliability."
    page('index.md','Smart Grid Stability Prediction and Nonlinear Numerical Analysis',f"## Numerical abstract\nA lossless AC power-flow operating point is calculated from specified active and reactive power injections using Newton–Raphson and Broyden, with an independent Brent check. This study is separate from the data-driven dynamic stability analysis. Newton obtains a receiving-end voltage of {fmt(a['voltage_pu'])} p.u. and phase angle {fmt(a['angle_rad'])} rad.\n\n## Machine learning abstract\n{ml_abstract}\n\n## How the two studies are connected\nBoth studies concern computational analysis of electrical grids. The numerical study calculates a steady-state operating point from physical equations. The machine-learning study estimates a simulated dynamic-stability indicator from features. They answer different questions: the numerical voltage is not an input to the regressors, and numerical convergence is not evidence of dynamic stability.\n\n**How to read this project:**\n\n- [Numerical study](numerical.html): start with the physical equations and inputs, follow the worked first update, and compare the convergence and verification evidence.\n- [Model study](model.html): start with the dataset and exploratory statistics, follow the training and cross-validation protocol, and compare the held-out results.\n- [Reproducibility](code.html): trace the results to Python, the included dataset, tables and figures.\n\n## Project pages\n- [Numerical study](numerical.html)\n- [Dataset and model comparison](model.html)\n- [Presentation](presentation.html)\n- [Code and reproducibility](code.html)")
    solver_comparison = '\n## Solver comparison\n\n| Result | Newton–Raphson | Broyden |\n|---|---:|---:|\n'
    for key in ('voltage_pu','angle_deg','iterations_count','residual_pu','voltage_check_abs_pu'):
        solver_comparison += f'| {display_label(key)} | {fmt(a[key])} | {fmt(b[key])} |\n'
    solver_comparison += '\nBoth methods satisfy the same residual tolerance and agree with Brent’s independent result. Newton requires fewer iterations and reaches a smaller final residual in this experiment. Execution time was not measured, so this does not establish faster wall-clock performance.\n'
    page('numerical.md','Nonlinear AC power flow',"""## Problem and equations
A source bus with voltage E∠0 supplies a constant-power receiving bus V∠δ through a lossless line of reactance X. **Question:** Find V and δ that satisfy the specified active and reactive power injections. This is a steady-state power-flow calculation, separate from the machine-learning dataset's dynamic stability simulations.

<div class="explain-grid">
<div><strong>Source bus</strong><p>Its voltage magnitude and reference angle are specified.</p></div>
<div><strong>Transmission line</strong><p>Its reactance couples active and reactive power to the voltage state.</p></div>
<div><strong>Receiving bus</strong><p>The power injections are specified; voltage and angle must be solved simultaneously.</p></div>
</div>

### Variables and sign convention

| Symbol | Meaning | Unit |
|---|---|---|
| E | Source voltage magnitude (specified) | p.u. |
| X | Lossless line reactance (specified) | p.u. |
| P, Q | Specified net active and reactive power injections | p.u. |
| V | Receiving-bus voltage magnitude (unknown) | p.u. |
| δ | Receiving-bus phase angle (unknown) | rad |
| F₁, F₂ | Active and reactive power mismatches | p.u. |

Negative injection represents consumption. Per-unit (p.u.) expresses a dimensionless ratio to a base quantity; absolute volts or watts cannot be inferred when the bases are unspecified.

### Governing equations

<div class="equation-block">
  <div class="equation-label">Calculated power injections</div>
  <div class="equation-line">P<sub>calc</sub> = <span class="fraction"><span>EV sin(δ)</span><span>X</span></span></div>
  <div class="equation-line">Q<sub>calc</sub> = <span class="fraction"><span>V² − EV cos(δ)</span><span>X</span></span></div>
  <div class="equation-label">Residual equations to solve</div>
  <div class="equation-line">F₁ = P<sub>calc</sub> − P = 0</div>
  <div class="equation-line">F₂ = Q<sub>calc</sub> − Q = 0</div>
</div>

The state is x = (δ, V)ᵀ and the mismatch vector is F = (F₁, F₂)ᵀ. The goal is to make both residuals sufficiently small.

### Analytical Jacobian

Each entry is a partial derivative of one residual with respect to one state variable.

| Residual | ∂F / ∂δ (p.u./rad) | ∂F / ∂V (p.u./p.u.) |
|---|---|---|
| F₁ | EV cos(δ)/X | E sin(δ)/X |
| F₂ | EV sin(δ)/X | (2V − E cos(δ))/X |

The derivative matrix tells the solver how the residuals change when the angle or voltage changes.

## Inputs
"""+kv(n['inputs'])+"""
## Solver algorithms

Both methods use the same input data, initial state and stopping tolerance. Their difference is how the Jacobian is updated.

### Newton–Raphson procedure

1. Evaluate F(xₖ) and the analytical Jacobian J(xₖ).
2. Solve the linear system for the correction Δxₖ.
3. Add the correction to the state and reevaluate F.
4. Stop when the residual criterion is satisfied; otherwise recompute J and repeat.

<div class="equation-block">
  <div class="equation-label">Newton correction and state update</div>
  <div class="equation-line">J(xₖ) Δxₖ = −F(xₖ)</div>
  <div class="equation-line">xₖ₊₁ = xₖ + Δxₖ</div>
</div>

### Broyden procedure

1. Initialize B using the same analytical Jacobian.
2. Solve B Δxₖ = −F(xₖ), then update x.
3. Let s = Δxₖ and y = F(xₖ₊₁) − F(xₖ).
4. Apply the rank-one update to the approximate Jacobian and repeat if needed.

<div class="equation-block">
  <div class="equation-label">Broyden correction and rank-one update</div>
  <div class="equation-line">Bₖ Δxₖ = −F(xₖ)</div>
  <div class="equation-line">Bₖ₊₁ = Bₖ + <span class="fraction"><span>(y − Bₖs)sᵀ</span><span>sᵀs</span></span></div>
</div>

<div class="callout">
  <strong>Shared stopping rule</strong>
  <div class="equation-line">max(abs(F₁), abs(F₂)) ≤ ε</div>
  <p>ε is the specified tolerance in the input table. Iteration counts are state updates, not residual evaluations.</p>
</div>
"""+solver_comparison+'\n## Newton–Raphson\n'+kv(a)+'\n## Broyden\n'+kv(b)+"""\n## Independent verification\nThe independent Brent verification reduces the two-variable nonlinear system to a scalar equation.

<div class="equation-block">
  <div class="equation-label">Rearrange the power equations</div>
  <div class="equation-line">EV sin(δ) = XP</div>
  <div class="equation-line">EV cos(δ) = V² − XQ</div>
  <div class="equation-label">Square, add, and set u = V²</div>
  <div class="equation-line">(u − XQ)² + (XP)² − E²u = 0</div>
  <div class="equation-label">Recover the state from the high-voltage root</div>
  <div class="equation-line">V = √u</div>
  <div class="equation-line">δ = atan2(XP, u − XQ)</div>
</div>

Brent's bracketed scalar solver finds the high-voltage root independently of the Jacobian iterations. Substitute the recovered voltage and angle into the original residual equations. The absolute angle and voltage differences from this check are reported in each solver table; agreeing on a root does not prove that it is unique or dynamically stable.\n\n"""+kv(n['independent_check'])+'\n![Residual convergence](figures/convergence.png)\n\nNewton uses fewer iterations in this particular experiment; Broyden updates its Jacobian approximation rather than recomputing it. Convergence does not prove dynamic stability. Both methods are local solvers and the initial guess matters.')

    ev=numerical_evidence(n)
    extra = "\n## Worked first iteration and power check\n"
    extra += "Both algorithms start from the same exact Jacobian; therefore they take the same initial correction. The values below are recomputed, not illustrative estimates. In the Jacobian, columns correspond to angle (p.u./rad) and voltage (p.u./p.u.).\n\n"
    extra += f'''<div class="equation-block">
  <div class="equation-label">Insert the initial guess into the residual equations</div>
  <div class="equation-line">F(x₀) = ({fmt(ev['initial_active_mismatch_pu'])}, {fmt(ev['initial_reactive_mismatch_pu'])})ᵀ p.u.</div>
  <div class="equation-label">Solve J(x₀) Δx₀ = −F(x₀)</div>
  <div class="equation-line">Δδ = {fmt(-ev['initial_active_mismatch_pu'])} / {fmt(ev['initial_analytic_J'][0][0])} = {fmt(ev['first_angle_correction_rad'])} rad</div>
  <div class="equation-line">ΔV = {fmt(-ev['initial_reactive_mismatch_pu'])} / {fmt(ev['initial_analytic_J'][1][1])} = {fmt(ev['first_voltage_correction_pu'])} p.u.</div>
  <div class="equation-label">Add the corrections and evaluate the new residual</div>
  <div class="equation-line">δ = {fmt(n['inputs']['initial_angle_rad'])} + ({fmt(ev['first_angle_correction_rad'])}) = {fmt(ev['first_angle_rad'])} rad</div>
  <div class="equation-line">V = {fmt(n['inputs']['initial_voltage_pu'])} + ({fmt(ev['first_voltage_correction_pu'])}) = {fmt(ev['first_voltage_pu'])} p.u.</div>
  <div class="equation-line">max(abs(F₁), abs(F₂)) = {fmt(ev['first_residual_pu'])} p.u.</div>
</div>

These component-wise divisions apply to the diagonal Jacobian at this specific initial state; subsequent corrections solve the general coupled system.

'''
    extra += kv({'Initial F1 (p.u.)':ev['initial_active_mismatch_pu'],'Initial F2 (p.u.)':ev['initial_reactive_mismatch_pu'],'Initial J, row F1':ev['initial_analytic_J'][0],'Initial J, row F2':ev['initial_analytic_J'][1],'First angle correction (rad)':ev['first_angle_correction_rad'],'First voltage correction (p.u.)':ev['first_voltage_correction_pu'],'Updated angle (rad)':ev['first_angle_rad'],'Updated voltage (p.u.)':ev['first_voltage_pu'],'Residual after first update (p.u.)':ev['first_residual_pu']})
    extra += "\nAfter this shared update, Newton recomputes the analytical Jacobian and Broyden uses its rank-one update. That explains why their later residuals differ. Near a regular solution Newton can converge quadratically; Broyden can converge superlinearly under appropriate assumptions. Iteration count alone is not a wall-clock benchmark.\n"
    extra += "\n### Independent Brent bracket and substitution\n"
    extra += "The scalar polynomial is evaluated at both bracket endpoints before the root is recovered. These values verify the high-voltage branch bracket and the final power balance.\n\n"
    extra += kv({'Brent lower u (p.u.²)':ev['Brent_lower_u_pu_squared'],'Brent upper u (p.u.²)':ev['Brent_upper_u_pu_squared'],'Polynomial at lower endpoint (dimensionless)':ev['Brent_lower_polynomial_pu_squared'],'Polynomial at upper endpoint (dimensionless)':ev['Brent_upper_polynomial_pu_squared'],'Brent solution u = V² (p.u.²)':ev['Brent_u_solution_pu_squared'],'Recovered P (p.u.)':ev['recovered_active_power_pu'],'Recovered Q (p.u.)':ev['recovered_reactive_power_pu'],'Voltage drop from source (p.u.)':ev['voltage_drop_pu'],'Voltage drop relative to source (%)':ev['voltage_drop_percent_of_source']})
    extra += "\nThe computed P and Q match the specified injections in the input table. The voltage drop is a steady-state consequence of this assumed operating point, not a classification of grid stability.\n"
    extra += "\n## Finite-difference Jacobian check\n"
    extra += "The analytical Jacobian is independently checked by perturbing one state component at a time. Here eⱼ is the coordinate unit vector and h is the perturbation in that component's units.\n\n<div class=\"equation-block\"><div class=\"equation-label\">Centered finite-difference approximation</div><div class=\"equation-line\">J[:, j] ≈ <span class=\"fraction\"><span>F(x + heⱼ) − F(x − heⱼ)</span><span>2h</span></span></div></div>\n\n"
    fd = n["finite_difference_check"]
    extra += kv({"Angle perturbation (rad)": fd["angle_step_rad"], "Voltage perturbation (p.u.)": fd["voltage_step_pu"]})
    for label, values in fd["checks"].items():
        extra += "\n### " + label + "\n" + kv(values)

    extra += "\n## Iteration history\n"
    extra += "| Iteration (count) | Newton residual (p.u.) | Broyden residual (p.u.) |\n|---|---:|---:|\n"

    for row in n["iteration_table"]:
        extra += "| " + " | ".join(fmt(v) for v in row.values()) + " |\n"

    extra += "\n## Physical interpretation\n"
    extra += "The receiving-end voltage is below the source voltage, indicating a substantial voltage drop. The negative phase angle indicates that the receiving-end voltage lags the source voltage. The model assumes a lossless line and constant power demand; it does not establish dynamic stability.\n"

    with (ROOT / "numerical.md").open("a", encoding="utf-8") as file:
        file.write(extra)
    # Keep the existing page and subsection anchors while arranging execution order.
    numerical_path=ROOT/'numerical.md'
    content=numerical_path.read_text(encoding='utf-8')
    prefix, numerical_body=content.split('## Problem and equations',1)
    numerical_body='## Problem and equations'+numerical_body
    import re
    chart=re.search(r'!\[Residual convergence\]\(figures/convergence\.png\)\n\n\*Figure: [^\n]+\*', numerical_body)
    if chart:
        chart_text=chart.group()
        numerical_body=numerical_body.replace(chart_text,'')
        numerical_body=numerical_body.replace('## Physical interpretation',chart_text+'\n\n## Physical interpretation')
    bracket=re.search(r'(?ms)^### Independent Brent bracket and substitution\n.*?(?=^## )', numerical_body)
    if bracket:
        bracket_text=bracket.group().rstrip()
        numerical_body=numerical_body.replace(bracket.group(),'')
        numerical_body=numerical_body.replace('## Worked first iteration and power check',bracket_text+'\n\n## Worked first iteration and power check')
    numerical_body=reorder_sections(numerical_body, ['Problem and equations','Inputs','Solver algorithms','Worked first iteration and power check','Iteration history','Solver comparison','Newton–Raphson','Broyden','Independent verification','Finite-difference Jacobian check','Physical interpretation'])
    numerical_path.write_text(prefix+numerical_body,encoding='utf-8')

    body='''## Data and task
Arzamasov, V. (2018). [Electrical Grid Stability Simulated Data](https://doi.org/10.24432/C5PG66). UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The data describe a simulated four-node grid, not field measurements.

**Engineering question:** Can a supervised regression model estimate the simulated grid's local stability margin from operating and control parameters? The dataset represents a star-shaped network with a central generator and peripheral loads under decentralized smart-grid control.

| Variable group | Physical meaning | Unit and treatment |
|---|---|---|
| tau1–tau4 | Participant reaction delays | s; input |
| p2–p4 | Normalized nominal consumer power; negative for consumption | s⁻²; input, not watts |
| g1–g4 | Control coefficients proportional to price elasticity | s⁻¹; input, not raw dimensionless elasticity |
| p1 | Generator power balances consumer power | s⁻²; excluded as redundant |
| stab | Maximum real part of characteristic roots used for local stability analysis | s⁻¹; continuous regression target |
| stabf | Stability category derived from stab | categorical; excluded to prevent target leakage |

The units are those of the underlying normalized delayed-control model, see [the companion study, Table II](https://dbis.ipd.kit.edu/download/DSGC_simulations.pdf), not direct SI measurements of electrical power.

**Target interpretation:** Negative stab indicates local asymptotic stability, positive stab indicates linear instability, and zero is the stability boundary. At exactly zero, linearized analysis alone does not establish asymptotic stability. The code uses the sign test stab > 0 to label instability. Regression predicts the continuous value, including its distance to the boundary, rather than only a binary category.

The original CSV is retained under its attribution licence; all preprocessing occurs in memory.

## Models and validation
### Kernel Ridge — smooth similarity

KRR combines similarity to training observations with a regularization penalty. The RBF (radial basis function) kernel assigns higher similarity to nearby standardized inputs.

<div class="equation-block"><div class="equation-label">RBF similarity and fitted prediction (standardized coordinates)</div><div class="equation-line">k(x, x′) = exp(−γ‖x − x′‖²)</div><div class="equation-line">ŷ(x) = k(x, X)(K + αI)⁻¹y</div><div class="equation-note">X and y denote the standardized training inputs and target; K is the kernel matrix. α controls regularization, γ controls the similarity radius.</div></div>

### Extra Trees — independent randomized trees

Each regression tree learns feature partitions using randomized split thresholds. Averaging the trees reduces dependence on any single tree.

<div class="equation-block"><div class="equation-label">Ensemble prediction</div><div class="equation-line">ŷ(x) = <span class="fraction"><span>Σ hₜ(x)</span><span>T</span></span></div><div class="equation-note">hₜ is one fitted tree and T is the number of trees. Maximum feature fraction and minimum leaf size control the search and complexity.</div></div>

### Multilayer Perceptron — nonlinear neural network

Hidden layers combine weighted inputs and nonlinear ReLU activations; the regression output is linear. Adam adjusts weights during training; L2 regularization and early stopping help control overfitting.

<div class="equation-block"><div class="equation-label">Hidden-layer transformation</div><div class="equation-line">hₗ = ReLU(Wₗ hₗ₋₁ + bₗ)</div><div class="equation-note">W and b are learned weights and biases; ReLU replaces negative activations with zero. The selected architecture and regularization appear below.</div></div>

### Histogram Gradient Boosting — sequential error correction

Histogram binning reduces the cost of split search. New trees are trained sequentially to correct the loss gradient (the residual for squared loss), unlike independently randomized Extra Trees.

<div class="equation-block"><div class="equation-label">Boosting update</div><div class="equation-line">Fₘ(x) = Fₘ₋₁(x) + η hₘ(x)</div><div class="equation-note">η is the learning rate; hₘ is the latest tree. The maximum leaf count controls tree complexity.</div></div>

### Gaussian Process — covariance-based regression

GPR uses a Gaussian process prior on the latent target function. The Matérn kernel describes covariance between standardized input vectors. The candidate length scale and diagonal noise variance are selected by training-only CV; the internal kernel optimizer is disabled.

<div class="equation-block"><div class="equation-label">Posterior mean prediction (standardized coordinates)</div><div class="equation-line">ŷ(x) = k(x, X)(K + αI)⁻¹y</div><div class="equation-note">The expression represents a linear solve, not an explicit inverse. The implementation uses a Cholesky solve. This work assesses point prediction, not calibrated uncertainty.</div></div>

### Dummy mean — benchmark reference

Predict the training-target mean for every test sample. This intentionally simple reference has no tuned settings; its benchmark-relative R²_OS is zero by definition.

KRR, MLP and GPR scale both input features and the target within each fit; predictions are inverse-transformed before scoring in the original target unit. Extra Trees and HGB use pipelines without scaling. The split is stratified by the target sign; the CV splitter is shuffled KFold (not stratified KFold). Each candidate uses the same training folds and mean absolute error. Hyperparameters are selected by the lowest mean CV MAE, never by test MAE. After the search, the best settings are refitted on the training data and the test predictions are evaluated. See [run.py](run.py) for complete search grids and fixed settings.


### How the approaches differ

| Method | Core prediction rule | What it can learn / practical limitation |
|---|---|---|
| Kernel Ridge | k(x,X)(K + αI)⁻¹y | Smooth similarity-based response; dense kernel matrix |
| Extra Trees | Average of randomized tree predictions | Nonlinear interactions; piecewise predictions and variance |
| Multilayer Perceptron | Composition of affine layers and nonlinear activations | Distributed nonlinear features; tuning and optimization sensitivity |
| Histogram Gradient Boosting | F_new(x) = F_old(x) + η h(x) | Sequential error correction; tree complexity and shrinkage matter |
| Gaussian Process | k(x,X)(K + αI)⁻¹y in standardized coordinates | Probabilistic covariance model with Matérn kernel; dense training and kernel assumptions |

KRR and GPR intentionally share related kernel-matrix algebra, but KRR solves a regularized regression objective while GPR defines a prior and posterior distribution. GPR is used here for its posterior mean only; predictive uncertainty was not validated. HGB is a supervised tree-ensemble model, not an additional standalone gradient-descent numerical experiment.

'''
    if m:
        audit=report_summary(r)['dummy_R2_independent_audit']
        body+='## Dataset audit\n'+kv({k:v for k,v in m['data'].items() if k!='sha256'})+'\n'
        data=m['data']
        body+=f"""<div class="explain-grid">
  <div><strong>Completeness</strong><p>{fmt(data['missing_cells_count'])} missing cells. No missing-value imputation was needed.</p></div>
  <div><strong>Uniqueness</strong><p>{fmt(data['duplicate_rows_count'])} duplicate rows; {fmt(data['removed_feature_duplicates_count'])} repeated feature rows removed. All retained observations are used in the split.</p></div>
  <div><strong>Data integrity</strong><p>Verified against the recorded experiment dataset. The same observations are used for the baseline and all model comparisons.</p></div>
</div>

**Why this matters:** These checks establish data completeness, uniqueness and consistency before comparing models. They do not prove that the simulated data represent real electrical grids. [Technical integrity check and file fingerprints](code.html#dataset-integrity-verification) are available for reproduction.

"""
        body+='\n**Split balance (recomputed from the included CSV):**\n\n'
        body+='| Split | Non-positive stab (count) | Positive stab (count) |\n|---|---:|---:|\n'
        body+=f"| Training | {fmt(audit['train_stable_count'])} | {fmt(audit['train_unstable_count'])} |\n| Test | {fmt(audit['test_stable_count'])} | {fmt(audit['test_unstable_count'])} |\n"
        body+='\nThe target sign is used only to stratify the random split and evaluate sign-based diagnostics; stabf is excluded from the features.\n'
        body += '''
## Exploratory statistics

Exploratory data analysis (EDA) describes the data before interpreting model results. This table reports the observed range, average and linear relationship between each retained variable and the target, stab. It helps check units and input scales, identify weak linear relationships and motivate nonlinear modelling. It is **not** a table of model accuracy, predictions or feature importance.

<div class="explain-grid">
  <div><strong>Min and max</strong><p>Smallest and largest observed values, in the variable's own unit.</p></div>
  <div><strong>Mean</strong><p>Arithmetic average of the retained observations. It describes the centre of the observed values.</p></div>
  <div><strong>Pearson r</strong><p>Signed, dimensionless linear association with stab: positive indicates a tendency to increase together; negative indicates an opposite tendency; near zero indicates little linear association.</p></div>
</div>

<div class="equation-block">
  <div class="equation-label">Pearson correlation of a feature x with target y = stab</div>
  <div class="equation-line">r = <span class="fraction"><span>Σ (xᵢ − x̄)(yᵢ − ȳ)</span><span>√[Σ(xᵢ − x̄)² · Σ(yᵢ − ȳ)²]</span></span></div>
  <div class="equation-note">−1 ≤ r ≤ +1. This is a correlation coefficient, not the predictive R² score.</div>
</div>

The values below are rounded to four decimal places for legibility. Full-precision results are printed by the script and retained in [results.json](results.json) under machine_learning.eda.

| Variable | Unit | Min | Max | Mean | Pearson r with stab (dimensionless) |
|---|---|---:|---:|---:|---:|
'''
        for c,d in m['eda'].items():
            unit='s' if c.startswith('tau') else 's⁻²' if c.startswith('p') else 's⁻¹'
            label='**stab (target)**' if c=='stab' else c
            body+='| '+' | '.join([label,unit,*[eda_fmt(d[k]) for k in ('min','max','mean','correlation_with_stab')]])+' |\n'
        eda=m['eda']
        reaction=[eda[c]['correlation_with_stab'] for c in eda if c.startswith('tau')]
        elasticity=[eda[c]['correlation_with_stab'] for c in eda if c.startswith('g')]
        power=[abs(eda[c]['correlation_with_stab']) for c in eda if c.startswith('p')]
        top=max(m['data']['features'],key=lambda c:abs(eda[c]['correlation_with_stab']))
        body+=f'''
### How to interpret this table

- **Reaction delays (tau):** Pearson correlations range from {eda_fmt(min(reaction))} to {eda_fmt(max(reaction))}. In this dataset, larger delays tend to accompany higher stab, but the association is not strong enough to predict stability alone.
- **Control coefficients (g):** correlations range from {eda_fmt(min(elasticity))} to {eda_fmt(max(elasticity))}; {top} has the largest absolute feature correlation ({eda_fmt(eda[top]['correlation_with_stab'])}).
- **Power parameters (p):** the largest absolute correlation is {eda_fmt(max(power))}. This suggests weak individual linear association, not that power is physically irrelevant or has no nonlinear interactions.
- **Target (stab):** its correlation with itself is {eda_fmt(eda['stab']['correlation_with_stab'])} by definition. It is included for descriptive context only and never used as an input feature.

<div class="callout"><strong>Why retain the power features?</strong><p>Pearson r detects linear association only. A variable with small r may still help a nonlinear model through interactions. The EDA is descriptive across the retained dataset, not a fitted transformation or a test-based feature-selection rule. Only p1 (redundancy) and stabf (target leakage) are excluded. The later permutation-importance figure measures a different quantity: increase in model MAE after shuffling one fitted input.</p></div>
'''

        body+='\n## Held-out and validation comparison\n| Metric | '+' | '.join(m['models'])+' |\n|---|'+'---:|'*len(m['models'])+'\n'
        for key,label,direction in METRICS:
            values=[v[key] for v in m['models'].values()]
            best=direction(values) if direction else None
            body+='| '+label+' | '+' | '.join('**'+metric_fmt(key,v)+'**' if best is not None and v==best else metric_fmt(key,v) for v in values)+' |\n'
        body+='\nBold entries mark the best observed value among trained models for metrics with a preferred direction.\n' 
        body+='\n## Selected hyperparameters\n'
        for name,v in m['models'].items():
            params={key.split('__')[-1]: value for key,value in v['best_parameters'].items()}
            if name=='Gaussian Process Regression' and 'alpha' in params:
                params['noise_alpha']=params.pop('alpha')
            body+=f'\n### {name}\n'+kv({'candidate_count':v['candidate_count'],**params})
        body+='\n**Search grids (training CV only):**\n\n| Model | Parameter | Candidate values |\n|---|---|---|\n'
        for name,(_,grid) in model_specs().items():
            for key,values in grid.items():
                param=key.split('__')[-1]
                if name=='Gaussian Process Regression' and param=='alpha': param='noise_alpha'
                displayed='; '.join('('+fmt(x)+')' if isinstance(x,tuple) else fmt(x) for x in values)
                body+=f'| {name} | {display_label(param)} | {displayed} |\n'
        settings=report_summary(r)['fixed_model_settings']
        body+='\nFixed settings for all methods (not tuned on the test set):\n'
        for name, values in settings.items():
            body+=f'\n**{name}**\n'+kv(values)
        base=m['baseline_reference_only']
        baseline_display={k:v for k,v in base.items() if k!='R2_dimensionless'}
        baseline_display['test_R2_OS_dimensionless']=base['test_R2_OS_dimensionless']
        body+='\n## Mean baseline\n'+kv(baseline_display)
        body+="\n**The baseline reference score is zero.** The dummy predicts only the training-target mean. The benchmark-relative R²_OS compares every model with that same fitted dummy on the same test observations, so the dummy has exactly zero improvement over itself. No labels from the test set are used to fit the dummy.\n\n"
        audit=report_summary(r)['dummy_R2_independent_audit']
        body+="### Independent numerical check of the reference definition\n"
        body+="The following values are recomputed directly from the repository CSV using the original split and the mean-only dummy. No complex model is retrained and no test data is used for fitting.\n\n"
        body+="| Quantity | Value |\n|---|---:|\n"
        for key,label in [
            ('training_target_mean_s^-1','Training mean (s⁻¹)'),
            ('test_target_mean_s^-1','Test mean (s⁻¹)'),
            ('test_SSE_s^-2','Test SSE (s⁻²)'),
            ('test_SST_s^-2','Test SST (s⁻²)'),
            ('SSE_over_SST_dimensionless','SSE/SST (dimensionless)'),
            ('training_R2_dimensionless','Dummy **training** R² (dimensionless)'), ('test_R2_dimensionless','Dummy conventional **test** R² (dimensionless; audit only)')]:
            val=audit[key]
            shown=(f'{val:.10f}'.rstrip('0').rstrip('.').replace('-', '−') if 'R2' in key or 'SSE_over' in key else f'{val:.12g}')
            body+=f'| {label} | {shown} |\n'
        body+="\nThe standard scikit-learn test R² for a constant fitted on the training mean can be slightly negative because the held-out mean differs from the training mean (SSE exceeds SST). For the training-mean dummy, SSE_dummy = SST_test + n_test × (mean_train − mean_test)². Hence its conventional R² is non-positive; its benchmark-relative R²_OS equals zero by definition. That raw standard score is intentionally retained unchanged in [results.json](results.json) and the [console audit](console_output.txt); it is not the benchmark-relative R²_OS used in the unified comparison. No score is clipped and no test sample, split, seed, or prediction has been changed. A negative standard R² does not imply worse performance than random guessing. Run `python run.py --site-only` to print both definitions and `python verify_outputs.py --check-site` to verify the pages.\n\n"
        body+="Under the sign rule, the dummy predicts every test case as unstable. Its zero false-stable count and perfect unstable recall are misleading in isolation: it fails to distinguish the stable class. Its balanced accuracy is at the chance reference level.\n"
        body+='\n## Evidence-based comparison\n'
        body+=f"Selected by training-only CV: **{m['selected_by_CV_MAE']}**. Lowest observed test MAE: **{m['lowest_test_MAE']}**. A different test winner is possible; do not retune using the test set.\n\n"
        for key,label,direction in METRICS:
            vals={k:v[key] for k,v in m['models'].items() if v[key] is not None}
            if direction and vals:
                val=direction(vals.values()); leaders=', '.join(k for k,v in vals.items() if v==val)
                body+=f'- **{label}:** {leaders} — {metric_fmt(key,val)} (best observed among trained models).\n'
        summary=report_summary(r)
        cv_order=summary['CV_rank']; best,runner=cv_order[:2]
        cv_delta=summary['CV_runner_up_minus_winner_MAE_s^-1']
        body+=f"\n**Selection strength:** {best} has the smallest mean CV MAE; {runner} is next. Their difference is {fmt(cv_delta)} s⁻¹. Fold standard deviations are descriptive, not a paired significance test; the observed winner is not necessarily universally superior.\n"
        body+='\n**Model-specific interpretation (observed evidence, not a causal proof):**\n'
        explanations={
            'Kernel Ridge Regression':'Its RBF similarity and regularization favor smooth relationships.',
            'Extra Trees Regression':'Independent randomized partitions can fit complex interactions but may generalize poorly if leaves are too small.',
            'Multilayer Perceptron':'Hidden activations can represent nonlinear joint effects of time delays and control parameters.',
            'Histogram Gradient Boosting':'Sequential residual correction can reduce bias; shrinkage and leaf constraints help limit overfitting.',
            'Gaussian Process Regression':'Matérn covariance models nearby inputs as related; the selected length scale and noise variance control smoothness and regularization.',
        }
        for name,row in m['models'].items():
            body+=f"- **{name}:** test MAE {fmt(row['MAE_s^-1'])} s⁻¹; test minus training MAE {fmt(row['generalization_gap_s^-1'])} s⁻¹. {explanations[name]}\n"
        body+='\nThe primary ranking is by CV MAE, not R², balanced accuracy, or a visual impression from the figures. The diagnosis of why methods differ is a plausible interpretation of the model structures, not an ablation proof.\n\n'
        body+='\n'.join(f'![{x}](figures/{x}.png)\n' for x in ['predictions','residuals','importance'])+'\n## Permutation importance for the CV-selected model\n'+kv(m['permutation_importance_s^-1'], 'MAE increase (s⁻¹)')+'\nImportance is the mean change in test MAE after shuffling one feature while holding the fitted model fixed. Larger positive values suggest greater predictive dependence. If a permutation importance is negative, shuffling slightly reduced measured error in that finite sample; this would not establish a harmful physical effect. In this expanded run, the power-parameter importances are close to zero, while reaction delays and elasticity-related coefficients have substantially larger measured importance. Correlated or redundant inputs can also affect the estimates. No causal interpretation is justified.'
        rows=m['models']; chosen=m['selected_by_CV_MAE']; row=rows[chosen]
        near=min(rows,key=lambda k:rows[k]['near_boundary_MAE_s^-1'])
        min_false=min(row['false_stable_count'] for row in rows.values()); unsafe=', '.join(name for name,row in rows.items() if row['false_stable_count']==min_false)
        top_r2=max(rows,key=lambda k:rows[k]['R2_dimensionless'])
        body += f"\n## Discussion and conclusion\n\n**Chosen model:** {chosen} minimizes mean training-only cross-validation MAE ({fmt(row['CV_MAE_s^-1'])} s⁻¹). Its test MAE is {fmt(row['MAE_s^-1'])} s⁻¹, test RMSE is {fmt(row['RMSE_s^-1'])} s⁻¹, and standard test R² is {metric_fmt('R2_dimensionless',row['R2_dimensionless'])} (dimensionless). Its MAE reduction versus the dummy is {fmt(row['baseline_improvement_percent'])}%. The lowest observed test MAE belongs to {m['lowest_test_MAE']}; the highest standard test R² belongs to {top_r2}. MAE weighs absolute errors equally, whereas RMSE and R² use squared errors. Different winners are therefore possible. These are observed results on the same split, not independent validation.\n\n**Engineering trade-off:** {near} achieves the smallest near-boundary MAE ({fmt(rows[near]['near_boundary_MAE_s^-1'])} s⁻¹), whereas the minimum false-stable count ({fmt(min_false)}) is attained by {unsafe}. The selected model produces {fmt(row['false_stable_count'])} false-stable predictions (count), so prediction error can still reverse the stability sign. No model is established as safe for autonomous real-world decisions.\n\n**Limitations:** The dataset is simulated and covers one model of grid topology and control. The five-model comparison extends the original study after feedback, so the original held-out sample was already observed; it is not a new independent test. New model choices and grids were fixed before running this extension; selection remains CV-only. Exact kernel training is computationally expensive. Generalization requires fresh simulation scenarios and real-system validation.\n\n"
        body += "\n## EDA decisions and validation protocol\n\n"
        dat=m['data']
        body += f'''### Training and evaluation workflow

1. **Inspect and clean.** Check missing cells and duplicate feature vectors; no imputation was needed.
2. **Define the inputs and target.** Exclude p1 because power balance makes it redundant; exclude stabf because it is derived from stab. Retain the remaining {fmt(dat['feature_count'])} features and continuous target stab.
3. **Hold out the test data.** Use the original sign-stratified random split: {fmt(dat['train_count'])} training observations and {fmt(dat['test_count'])} test observations, random seed {fmt(dat['seed_dimensionless'])} (dimensionless).
4. **Tune inside training data only.** Use {fmt(dat['folds_count'])} shuffled KFold folds. KRR, MLP and GPR scale inputs and target within each fit; Extra Trees and HGB do not require scaling. Evaluate every candidate by mean CV MAE.
5. **Refit and evaluate.** Refit selected settings on the full training set, then calculate held-out MAE, RMSE, both R² definitions and sign-based diagnostics on the same test observations.
6. **Interpret.** Inspect learning curve, residuals and permutation importance for the CV-selected model. Do not retune based on the test results.

The exploratory statistics describe the full retained dataset; they are not a fitted transformation or a model-selection score. Cross-validation standard deviation describes fold-to-fold variability, not a confidence interval.

The instructor requested an expanded comparison after the original presentation. The original three model grids and dataset split are unchanged; the new model grids were fixed before the expanded run. All five models were refit under the same protocol. The original test outcomes had already been observed; the reused holdout is not a new independent test.
'''


        body += "\n## Unified model comparison\n"
        body += "The table is the central evidence for model choice. Every predictor uses the same split and folds; the dummy has no tuned hyperparameters. The shared comparison uses benchmark-relative R²_OS. Conventional test R² for the five learned models is reported separately below. The chart below visualizes test MAE and R²_OS.\n\n"
        body += "| Model | CV mean MAE ↓ (s⁻¹) | CV SD (s⁻¹) | Test MAE ↓ (s⁻¹) | Test RMSE ↓ (s⁻¹) | Test R²_OS vs dummy ↑ (dimensionless) |\n|---|---:|---:|---:|---:|---:|\n"

        all_models = {"Dummy mean": m["baseline_reference_only"], **m["models"]}

        for name, values in all_models.items():
            body += "| " + " | ".join([
                ('**'+name+'**' if name==m['selected_by_CV_MAE'] else name),
                ('**'+fmt(values["CV_MAE_s^-1"])+'**' if name==m['selected_by_CV_MAE'] else fmt(values["CV_MAE_s^-1"])),
                fmt(values["CV_MAE_std_s^-1"]),
                ('**'+fmt(values["MAE_s^-1"])+'**' if name==m['lowest_test_MAE'] else fmt(values["MAE_s^-1"])),
                fmt(values["RMSE_s^-1"]),
                metric_fmt('test_R2_OS_dimensionless',values['test_R2_OS_dimensionless'])
            ]) + " |\n"

        best_rmse=min(m['models'],key=lambda k:m['models'][k]['RMSE_s^-1'])
        best_cv=m['selected_by_CV_MAE']
        body += f"\n<div class=\"callout\"><strong>Which model is best?</strong><p>{best_cv} is selected by the lowest mean CV MAE ({fmt(m['models'][best_cv]['CV_MAE_s^-1'])} s⁻¹) and the lowest observed test MAE belongs to {m['lowest_test_MAE']} ({fmt(m['models'][m['lowest_test_MAE']]['MAE_s^-1'])} s⁻¹). {best_rmse} has the smallest test RMSE ({fmt(m['models'][best_rmse]['RMSE_s^-1'])} s⁻¹) and highest standard test R² ({metric_fmt('R2_dimensionless',m['models'][best_rmse]['R2_dimensionless'])}). Different metrics weight errors differently. Choose by training CV, not by the test ranking.</p></div>\n"
        body+='\n![mae](figures/mae.png)\n' 
        body += "\n**Selected settings (from the same training-only search):**\n\n| Model | Best settings |\n|---|---|\n| Dummy mean | Training-target mean; no tuning |\n"
        for name,v in m['models'].items():
            params={k.split('__')[-1]:x for k,x in v['best_parameters'].items()}
            if name=='Gaussian Process Regression' and 'alpha' in params:params['noise_alpha']=params.pop('alpha')
            body+=f"| {name} | "+'; '.join(f"{display_label(k)} = {fmt(x)}" for k,x in params.items())+" |\n"
        body += """\nThis is the primary comparison table: every row uses the same split and CV folds. Down arrows mean lower is better; up arrows mean higher is better. Bold CV mean MAE identifies the chosen model. Exact unrounded results remain in [results.json](results.json).

**Test R²_OS (benchmark-relative out-of-sample R²):** The unified table uses the test squared error of the training-mean dummy as a common denominator. This answers how much each model improves on a feasible reference predictor. The dummy is exactly zero by definition, and all five fitted models achieve scores between zero and one in this experiment. The score is not universally bounded below: a worse model could score below zero. It is mathematically the MSE skill score, and is distinct from the standard scikit-learn test R². See [13] in the [references](code.html#references) for the model-comparison definition.

**Standard test R²:** The standard score uses the test-target mean in its denominator; it is distinct from R²_OS. All trained regressors have positive standard test R² in this experiment. The mean dummy's exact conventional test result is reported in the baseline audit, without clipping or substituting the test mean as its prediction. It reflects the different training and test means, not a calculation error or random-guess benchmark. See the [baseline audit](#mean-baseline). Neither R² is a classification accuracy.

## Understanding the metrics

Let y denote an actual target value, ŷ its prediction, n the count of evaluated samples and ȳ the evaluation-set mean.

<div class="equation-block">
  <div class="equation-label">Mean absolute error (MAE, s⁻¹) — primary model-selection metric</div>
  <div class="equation-line">MAE = <span class="fraction"><span>Σ abs(ŷᵢ − yᵢ)</span><span>n</span></span></div>
  <div class="equation-label">Root mean squared error (RMSE, s⁻¹)</div>
  <div class="equation-line">RMSE = √[Σ(ŷᵢ − yᵢ)² / n]</div>
  <div class="equation-label">Standard test coefficient of determination (dimensionless)</div>
  <div class="equation-line">R² = 1 − <span class="fraction"><span>Σ(ŷᵢ − yᵢ)²</span><span>Σ(yᵢ − ȳ)²</span></span></div>
  <div class="equation-label">Benchmark-relative test R²_OS (dimensionless)</div>
  <div class="equation-line">R²<sub>OS</sub> = 1 − <span class="fraction"><span>SSE<sub>model</sub></span><span>SSE<sub>training-mean dummy</sub></span></span></div>
</div>

| Metric | Definition | Interpretation |
|---|---|---|
| MAE (s⁻¹) | Σ abs(ŷ − y) / n | Average size of absolute prediction errors; lower is better. Primary selection metric. |
| RMSE (s⁻¹) | √(Σ(ŷ − y)² / n) | Penalizes larger errors more strongly; lower is better. |
| Standard test R² (dimensionless) | 1 − SSE/SST, where SSE = Σ(ŷ − y)² and SST = Σ(y − ȳ)² | Relative squared-error fit; higher is better. A perfect prediction gives 1; 0 matches the evaluation-set mean reference in squared error; a larger SSE than SST gives a negative value. Not classification accuracy. |
| Test R²_OS (dimensionless) | 1 − model test SSE / dummy test SSE (equivalently 1 − model test MSE / dummy test MSE) | Held-out squared-error reduction relative to the fitted training-mean dummy. Dummy = 0; perfect prediction = 1; a worse model could score below zero. Also called MSE skill. |
| CV mean MAE / SD (s⁻¹) | Mean and population standard deviation of the fold MAEs | Mean is the selection metric; SD indicates variability across folds. |
| Near-boundary MAE (s⁻¹) | MAE restricted to actual targets whose absolute value is within the stated threshold | Small errors near the stability boundary matter because they may reverse the predicted sign. |
| Balanced accuracy (dimensionless) | Average of stable-class recall and unstable-class recall | Sign-based secondary classification diagnostic, not the regression training objective. |
| False-stable count | Actual unstable (y > 0), predicted non-positive (ŷ ≤ 0) | An unsafe sign error; assess together with both class recalls. |
| Baseline improvement (%) | 100 × (1 − model test MAE / dummy test MAE) | Relative reduction in MAE, not percent accuracy. |

**When is the range 0–1 guaranteed?** For ordinary least squares with an intercept, evaluated on the same nonconstant training data used for fitting, the residual squared error cannot exceed the mean-only fit’s squared error; therefore the in-sample coefficient of determination lies between zero and one. This guarantee does not extend to arbitrary predictions on held-out data or arbitrary nonlinear models. Squared Pearson correlation also lies between zero and one when defined, but it is a different quantity and is undefined for constant dummy predictions. It is not substituted for predictive R² in this study.

For near-zero numerical values, scientific notation preserves the sign and exponent. For R², the tables show ordinary decimals to prevent exponent confusion. Values are rounded only for display; selection uses full precision.

See also the [R² metric documentation for the installed scikit-learn release](https://scikit-learn.org/1.8/modules/generated/sklearn.metrics.r2_score.html).
"""
        audit=dummy_r2_audit(r); winner=m['selected_by_CV_MAE']; w=m['models'][winner]; base=m['baseline_reference_only']; nt=m['data']['test_count']
        body += "\n### Worked score calculation: selected model\n\n"
        body += "These quantities are generated from the same saved RMSE values and the independently recomputed test baseline; the primary score and standard score use different denominators.\n\n"
        body += kv({'Test observations (count)':nt,'Selected model test RMSE (s⁻¹)':w['RMSE_s^-1'],'Selected model test SSE (s⁻²)':nt*w['RMSE_s^-1']**2,'Dummy test SSE (s⁻²)':audit['test_SSE_s^-2'],'Test-mean SST (s⁻²)':audit['test_SST_s^-2'],'test_R2_OS_dimensionless':w['test_R2_OS_dimensionless'],'R2_dimensionless':w['R2_dimensionless']})
        body += f'''<div class="equation-block">
  <div class="equation-label">Substitute the selected model's recorded values (rounded here only for reading)</div>
  <div class="equation-line">SSE<sub>model</sub> = {fmt(nt)} × ({fmt(w['RMSE_s^-1'])})² = {fmt(nt*w['RMSE_s^-1']**2)} s⁻²</div>
  <div class="equation-line">R²<sub>OS</sub> = 1 − <span class="fraction"><span>{fmt(nt*w['RMSE_s^-1']**2)}</span><span>{fmt(audit['test_SSE_s^-2'])}</span></span> ≈ {metric_fmt('test_R2_OS_dimensionless',w['test_R2_OS_dimensionless'])}</div>
  <div class="equation-line">R² = 1 − <span class="fraction"><span>{fmt(nt*w['RMSE_s^-1']**2)}</span><span>{fmt(audit['test_SST_s^-2'])}</span></span> ≈ {metric_fmt('R2_dimensionless',w['R2_dimensionless'])}</div>
</div>
'''
        body += "\nSSE = count × RMSE². The training-mean benchmark is a feasible prediction using training labels alone; the test-mean reference only defines the conventional score. Both scores are independently computed and explicitly named. The standard dummy result is retained in the raw outputs, not relabelled as zero.\n"
        body += "\n## Learning curve\n"
        body += "\n![Learning curve](figures/learning_curve.png)\n"
        body += "\n| Training count | Training MAE (s⁻¹) | Validation MAE (s⁻¹) | Validation SD (s⁻¹) | Gap (s⁻¹) |\n|---:|---:|---:|---:|---:|\n"

        for entry in m["learning_curve_diagnostics"]:
            body += "| " + " | ".join(fmt(v) for v in entry.values()) + " |\n"

        body += "\nThe learning curve uses the CV-selected model with fixed hyperparameters and training-only folds. The band represents one fold standard deviation either side of the mean, not a confidence interval. The first-to-last validation error and gap are compared below; a decreasing validation error with a narrowing gap suggests benefit from additional data. The learning-curve score can differ slightly from grid-search CV because learning_curve shuffles the order of the training observations.\n"

        lc=m['learning_curve_diagnostics']; start,end=lc[0],lc[-1]
        trend='Validation error decreases and the gap narrows, consistent with a remaining variance limitation; more data may help.' if end['validation_MAE_s^-1']<start['validation_MAE_s^-1'] and end['gap_s^-1']<start['gap_s^-1'] else 'The observed curve does not establish a simple variance-only or bias-only limitation.'
        body+=f"\nFirst-to-last validation MAE: {fmt(start['validation_MAE_s^-1'])} to {fmt(end['validation_MAE_s^-1'])} s⁻¹; gap: {fmt(start['gap_s^-1'])} to {fmt(end['gap_s^-1'])} s⁻¹. {trend}\n"
        body += "\n## Quantitative residual analysis\n"
        body += "\nPrediction error (residual) is defined as predicted minus actual stability. Positive values are overpredictions; negative values are underpredictions. A small mean error and weak linear correlation with predictions do not establish that individual errors are small, homoscedastic, independent or normally distributed.\n\n"
        body += kv(m["residual_diagnostics"])
        body += "\n![Residual analysis](figures/residual_analysis.png)\n"

    else: body+='**ML results pending: download the original dataset and execute `python run.py`. Do not submit this draft.**'
    if m:
        for figure, heading in [('importance','Permutation importance for the CV-selected model'),('residuals','Quantitative residual analysis')]:
            body=body.replace(f'![{figure}](figures/{figure}.png)\n','')
            body=body.replace('## '+heading+'\n','## '+heading+'\n\n'+f'![{figure}](figures/{figure}.png)\n\n')
        body=reorder_sections(body, [
            'Data and task','Dataset audit','Exploratory statistics',
            'EDA decisions and validation protocol','Models and validation','Selected hyperparameters',
            'Unified model comparison','Understanding the metrics','Held-out and validation comparison','Mean baseline',
            'Evidence-based comparison','Learning curve','Quantitative residual analysis',
            'Permutation importance for the CV-selected model','Discussion and conclusion'])
    page('model.md','Dataset and machine learning comparison',body,experiment=m)
    page('presentation.md','Presentation', '''## Previous course presentation
[Week 10 RBF-SVR slides (PDF)](https://github.com/ulasutkuceylan/EEE213-Ulas-Utku-Ceylan-HW1/blob/main/week10/slides/EEE213_Week10_RBF_SVR_13slides_Hyperparameterization_Ulas_Utku_Ceylan.pdf)

[Week 10 PowerPoint](https://github.com/ulasutkuceylan/EEE213-Ulas-Utku-Ceylan-HW1/blob/main/week10/slides/EEE213_Week10_RBF_SVR_13slides_Hyperparameterization_Ulas_Utku_Ceylan.pptx)

## Final walkthrough
[Original project presentation video (YouTube)](https://youtu.be/Xnp0TiW7IRY)

The recorded walkthrough predates the instructor-requested expansion from the original three regressors to five. It remains available as the original presentation record; the current [model page](model.html) is the authoritative expanded comparison, including Histogram Gradient Boosting and Gaussian Process Regression. The earlier Week 10 slides remain a separate resource.

## Current-version walkthrough

- [Home](index.html): objective and distinction between the numerical and machine-learning studies.
- [Numerical results](numerical.html#solver-comparison): power-flow equations, Jacobian, iteration count and independent Brent check.
- [Worked numerical example](numerical.html#worked-first-iteration-and-power-check): initial mismatch, common first update, recovered power values.
- [Model comparison](model.html#unified-model-comparison): the common split, selected settings, MAE and benchmark-relative test R²_OS. This is the primary current-version table.
- [Diagnostics](model.html#learning-curve): learning curve, residuals and permutation importance. Explain why the lowest MAE and highest R²_OS may select different models.
- [Reproducibility](code.html#evidence-map): dataset source, outputs, run commands, references and AI disclosure.

The updated written walkthrough is not a replacement for a newly recorded video. The linked video remains the earlier version.''')
    integrity_section = ''
    if m:
        integrity_section = f"""## Dataset integrity verification

The verification script checks the CSV against the fingerprint recorded by the experiment. Windows and Git may store line endings differently (CRLF versus LF); normalization accounts for this without modifying numerical observations. A mismatch outside these canonical fingerprints stops the baseline audit.

<details>
<summary>Show technical SHA-256 fingerprints</summary>
<pre><code>Recorded experiment:
{m['data']['sha256']}
Canonical LF:
{audit['dataset_LF_SHA256']}
Canonical CRLF:
{audit['dataset_CRLF_SHA256']}
</code></pre>
</details>

"""
    page('code.md','Code, sources and reproducibility', '''## Reproduce
Choose the command sequence according to your purpose. The repository already contains the experiment outputs.

### Full experiment and verification

From the repository root, install the pinned packages, run the complete numerical and machine-learning experiment, and verify its saved results.

```bash
python -m pip install -r requirements.txt
python run.py
python verify_outputs.py
```

### Documentation-only regeneration (no training)

To rebuild the pages from existing saved results without retraining the models, use these commands. The two summary figures are regenerated from recorded results; other plots remain from the full experiment:

```bash
python run.py --site-only
python verify_outputs.py --check-site
```

The regeneration command prints the worked numerical values, model count, CV and test ranking, the benchmark-relative test R²_OS scores (also called MSE skill), additional report comparisons and independently recalculates the dummy training/test means, SSE, SST and R² from the included dataset. It does not retrain the complex models. The CSV is required; LF and CRLF line endings are normalized for the integrity check. The site check regenerates the pages in a temporary folder and compares them with the committed Markdown files. For a full reproduction test, run `python verify_outputs.py --reproduce` in a fresh clone with the required package versions. A saved-result check alone is not a fresh-clone reproduction test.

[Python source](run.py) · [Recorded console](console_output.txt) · [Results JSON](results.json) · [Verification script](verify_outputs.py)

''' + integrity_section + '''## Evidence map

| Website claim or visual | Reproducible source |
|---|---|
| Numerical equations, first correction and Brent bracket | numerical() and numerical_evidence() in run.py; numerical inputs and worked_evidence in results.json |
| Numerical residual history and convergence plot | numerical.residual_history_pu and iteration_table in results.json; plot_summary_figures() |
| Dataset, split and EDA | ml() and dummy_r2_audit(); machine_learning.data and eda |
| Selected hyperparameters and CV error | model_specs() and GridSearchCV in ml(); machine_learning.models |
| Main MAE and R²_OS table and comparison figure | enrich_results() and plot_summary_figures(); per-model MAE_s^-1 and test_R2_OS_dimensionless |
| Conventional R², residual and sign metrics | ml(), mse_skill_score(), dummy_r2_audit(); machine_learning.models and baseline_reference_only |
| Learning curve, residual diagnostics and importance | ml(); learning_curve_diagnostics, residual_diagnostics and permutation_importance_s^-1 |

The primary test R²_OS is derived from each model's same-split RMSE and the fitted dummy RMSE. Conventional test R² is reported separately for the learned models, and the exact dummy result is disclosed in the baseline audit. Every value in the summary tables is generated from the experiment or the independent audit; no displayed R² is clipped. The verification script checks the saved numerical residuals, both score definitions, model rankings, diagnostic identities, exploratory statistics recomputed from the CSV, and regenerated pages.

## References

[1] V. Arzamasov, "Electrical Grid Stability Simulated Data," UCI Machine Learning Repository, 2018. [Online]. Available: <https://doi.org/10.24432/C5PG66>

[2] Creative Commons, "Attribution 4.0 International (CC BY 4.0)." [Online]. Available: <https://creativecommons.org/licenses/by/4.0/>

[3] Scikit-learn Developers, "Kernel ridge regression." [Online]. Available: <https://scikit-learn.org/stable/modules/kernel_ridge.html>

[4] Scikit-learn Developers, "ExtraTreesRegressor." [Online]. Available: <https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.ExtraTreesRegressor.html>

[5] Scikit-learn Developers, "MLPRegressor." [Online]. Available: <https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPRegressor.html>

[6] C. G. Broyden, "A class of methods for solving nonlinear simultaneous equations," Mathematics of Computation, vol. 19, no. 92, pp. 577-593, 1965. doi: 10.1090/S0025-5718-1965-0198670-6.

[7] SciPy Developers, "scipy.optimize.brentq." [Online]. Available: <https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.brentq.html>

[8] V. Arzamasov, K. Böhm, and P. Jochem, "Towards Concise Models of Grid Stability," 2018. [Online]. Available: <https://dbis.ipd.kit.edu/download/DSGC_simulations.pdf>

[9] Scikit-learn Developers, "r2_score," scikit-learn 1.8 documentation. [Online]. Available: <https://scikit-learn.org/1.8/modules/generated/sklearn.metrics.r2_score.html>

[10] Scikit-learn Developers, "HistGradientBoostingRegressor," scikit-learn documentation. [Online]. Available: <https://scikit-learn.org/1.8/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html>

[11] Scikit-learn Developers, "GaussianProcessRegressor," scikit-learn documentation. [Online]. Available: <https://scikit-learn.org/1.8/modules/generated/sklearn.gaussian_process.GaussianProcessRegressor.html>

[12] Scikit-learn Developers, "Matern kernel," scikit-learn documentation. [Online]. Available: <https://scikit-learn.org/1.8/modules/generated/sklearn.gaussian_process.kernels.Matern.html>

[13] S. Hawinkel, W. Waegeman, and S. Maere, "Out-of-Sample R²: Estimation and Inference," The American Statistician, vol. 78, no. 1, pp. 15–25, 2024. doi: 10.1080/00031305.2023.2216252.

## AI use
ChatGPT (December 2026) assisted with project planning, mathematical explanations, Python implementation, website preparation, and interpretation. The original experiments were executed on my computer and checked using the verification script. After instructor feedback, ChatGPT helped select two additional model families, implemented their fixed CV grids, executed the expanded comparison in its Python environment, regenerated the tables and plots, and checked consistency. ChatGPT also clarified the benchmark-relative out-of-sample R² definition, linked the report tables and figures to the saved numerical results, improved the report layout and explained the EDA and worked equations. The readability revision regenerated the pages from saved results without changing predictions or the test split. Further review clarified the research questions, separated benchmark-relative and conventional R² comparisons, and strengthened the saved-output verification. I am responsible for reviewing the results, reproducing them in my own environment, and explaining the methods during the defence.
'''+ '\n## Software versions\n'+kv(r['software'])+'\nThe table above records the actual runtime versions of the expanded experiment. The earlier Windows experiment used a different Python interpreter version; the [repository README](README.md) explains both environments. The [requirements file](requirements.txt) also pins plotting and thread-pool packages. Required dependency versions are listed below (configuration, not independent runtime measurements).\n\n'+kv(report_summary(r).get('required_package_versions', {})))

    # Kramdown requires clear block boundaries, particularly around tables.
    for filename in ('index.md','numerical.md','model.md','presentation.md','code.md'):
        path=ROOT/filename
        content=path.read_text(encoding='utf-8')
        lines=content.splitlines()
        output=[]
        for line in lines:
            previous=output[-1] if output else ''
            if ((line.startswith('|') and not previous.startswith('|')) or
                (previous.startswith('|') and line and not line.startswith('|')) or
                (line.startswith('## ') or line.startswith('### '))):
                if previous: output.append('')
            output.append(line)
        path.write_text('\n'.join(output).rstrip()+'\n',encoding='utf-8')

def main():
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--numerical-only',action='store_true')
    mode.add_argument('--site-only',action='store_true',help='Regenerate Markdown pages from saved results without changing the experiment.')
    args=parser.parse_args()
    if args.site_only:
        result=enrich_results(json.loads((ROOT/'results.json').read_text(encoding='utf-8')))
        site(result)
        plot_summary_figures(result)
        print(json.dumps(report_summary(result), indent=2))
        print('Site and summary figures regenerated from saved results; no ML retraining.')
        return
    with threadpool_limits(limits=2):
        result={'numerical':numerical()}
        if not args.numerical_only: result['machine_learning']=ml()
    import platform, threadpoolctl
    result['software']={'Python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scikit-learn':sklearn.__version__,'scipy':scipy.__version__,'matplotlib':matplotlib.__version__,'threadpoolctl':threadpoolctl.__version__}
    enrich_results(result)
    plot_summary_figures(result)
    output=json.dumps(result,indent=2,allow_nan=False)
    (ROOT/'results.json').write_text(output+'\n',encoding='utf-8')
    summary=json.dumps(report_summary(result), indent=2)
    (ROOT/'console_output.txt').write_text(output+'\n\nReport checks:\n'+summary+'\n',encoding='utf-8')
    site(result); print(output)
    print(summary)
if __name__=='__main__': main()
