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
from sklearn.ensemble import ExtraTreesRegressor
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
    fig,ax=plt.subplots();
    for k,h in histories.items(): ax.semilogy(range(len(h)),np.maximum(h,1e-16),'o-',label=k)
    ax.set(xlabel='Iteration (count)',ylabel='Infinity-norm residual (p.u.)'); ax.legend(); fig.tight_layout(); fig.savefig(DOCS/'convergence.png',dpi=150); plt.close(fig)
    return result

def load():
    if not DATA.exists():
        DATA.parent.mkdir(exist_ok=True)
        with urllib.request.urlopen(URL,timeout=60) as r: raw=r.read()
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            name=next(n for n in z.namelist() if n.endswith('Data_for_UCI_named.csv'))
            DATA.write_bytes(z.read(name))
    return pd.read_csv(DATA)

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
    def scaled(est): return TransformedTargetRegressor(regressor=make_pipeline(StandardScaler(),est),transformer=StandardScaler())
    specs={
      'Kernel Ridge Regression':(scaled(KernelRidge(kernel='rbf')),{'regressor__kernelridge__alpha':[.01,.1],'regressor__kernelridge__gamma':[.02,.1]}),
      'Extra Trees Regression':(make_pipeline(ExtraTreesRegressor(random_state=SEED,n_estimators=200,n_jobs=2)),{'extratreesregressor__max_features':[.7,1.0],'extratreesregressor__min_samples_leaf':[1,3]}),
      'Multilayer Perceptron':(scaled(MLPRegressor(random_state=SEED,early_stopping=True,max_iter=600,n_iter_no_change=25)),{'regressor__mlpregressor__hidden_layer_sizes':[(64,32),(128,64)],'regressor__mlpregressor__alpha':[.0001,.001]})}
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
    fig,ax=plt.subplots(figsize=(8,4)); ax.barh(list(rows),[r['MAE_s^-1'] for r in rows.values()]); ax.set_ylabel('Model'); ax.set_xlabel('Held-out MAE (s⁻¹)'); fig.tight_layout(); fig.savefig(DOCS/'mae.png',dpi=150); plt.close(fig)
    fig,axes=plt.subplots(1,len(preds),figsize=(13,4),sharex=True,sharey=True)
    lo=min(yte.min(),*(v.min() for v in preds.values())); hi=max(yte.max(),*(v.max() for v in preds.values()))
    for ax,(name,p) in zip(axes,preds.items()):
        ax.scatter(yte,p,s=7,alpha=.35); ax.plot([lo,hi],[lo,hi],'k--'); ax.set(title=name,xlabel='Actual stability (s⁻¹)')
    axes[0].set_ylabel('Predicted stability (s⁻¹)'); fig.tight_layout(); fig.savefig(DOCS/'predictions.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(); ax.barh(list(importance)[::-1],list(importance.values())[::-1]); ax.set_ylabel('Feature'); ax.set_xlabel('Increase in MAE after permutation (s⁻¹)'); fig.tight_layout(); fig.savefig(DOCS/'importance.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots();
    for k,p in preds.items(): ax.hist(p-yte,bins=35,histtype='step',label=k)
    ax.set(xlabel='Prediction error (s⁻¹)',ylabel='Samples (count)'); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(DOCS/'residuals.png',dpi=150); plt.close(fig)
    return {'data':{'raw_rows_count':len(raw),'raw_columns_count':len(raw.columns),'duplicate_rows_count':int(raw.duplicated().sum()),'removed_feature_duplicates_count':len(raw)-len(df),'missing_cells_count':int(raw.isna().sum().sum()),'feature_count':len(cols),'features':cols,'train_count':len(Xtr),'test_count':len(Xte),'near_boundary_count':int((np.abs(yte)<=near_cut).sum()),'near_boundary_threshold_s^-1':near_cut,'seed_dimensionless':SEED,'folds_count':5,'sha256':hashlib.sha256(DATA.read_bytes()).hexdigest()},'baseline_reference_only':baseline,'learning_curve_diagnostics':learning_diagnostics,'residual_diagnostics':residual_diagnostics,'models':rows,'selected_by_CV_MAE':best,'lowest_test_MAE':test_best,'permutation_importance_s^-1':importance,'eda':{c:{'min':float(df[c].min()),'max':float(df[c].max()),'mean':float(df[c].mean()),'correlation_with_stab':float(df[c].corr(y))} for c in cols+['stab']}}


METRICS=[('CV_MAE_s^-1','Validation MAE (s⁻¹)',min),('MAE_s^-1','Test MAE (s⁻¹)',min),('RMSE_s^-1','Test RMSE (s⁻¹)',min),('R2_dimensionless','Test R² (dimensionless)',max),('CV_MAE_std_s^-1','CV MAE standard deviation (s⁻¹)',min),('near_boundary_MAE_s^-1','Near-boundary MAE (s⁻¹)',min),('false_stable_count','False-stable predictions (count)',min),('balanced_accuracy_dimensionless','Balanced accuracy (dimensionless)',max),('train_MAE_s^-1','Training MAE (s⁻¹)',None),('generalization_gap_s^-1','Test minus training MAE (s⁻¹)',None),('baseline_improvement_percent','Improvement over baseline (%)',max)]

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
    'sha256': 'Dataset SHA-256 checksum',
    'candidate_count': 'Hyperparameter candidates (count)',
    'MAE_s^-1': 'Test MAE (s⁻¹)',
    'RMSE_s^-1': 'Test RMSE (s⁻¹)',
    'R2_dimensionless': 'Test R² (dimensionless)',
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
}

def fmt(v):
    if v is None: return 'N/A'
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

def display_label(k):
    return LABELS.get(k, k)

def kv(d, value_heading='Value'):
    return '| Quantity | '+value_heading+' |\n|---|---:|\n'+''.join(f'| {display_label(k)} | {fmt(v)} |\n' for k,v in d.items())

def reorder_sections(body, order):
    import re
    parts=re.split(r'(?m)(?=^## )',body)
    sections={part.splitlines()[0][3:]:part for part in parts if part.startswith('## ')}
    if set(sections) != set(order):
        return body
    return '\n\n'.join(sections[name].rstrip() for name in order)+'\n'

def page(name,title,body):
    captions = {
        "convergence": "Newton-Raphson reduces the residual faster than Broyden in this experiment. Both methods satisfy the convergence tolerance.",
        "mae": "Multilayer Perceptron achieves the lowest held-out mean absolute error, followed closely by Kernel Ridge Regression.",
        "predictions": "Multilayer Perceptron provides the closest overall agreement with actual stability values, consistent with its lowest RMSE.",
        "residuals": "The prediction error distributions illustrate model differences; Multilayer Perceptron has the lowest overall RMSE.",
        "importance": "Reaction times and elasticity coefficients contribute more to prediction performance than the nominal power features.",
        "learning_curve": "Validation error decreases and the training-validation gap narrows as the training sample increases, suggesting a variance limitation.",
        "residual_analysis": "The selected model has a small mean prediction error and little linear association between residuals and predicted values."
    }

    if name == 'index.md':
        body=body.replace('- [Numerical study](numerical.html)\n- [Dataset and model comparison](model.html)\n- [Presentation](presentation.html)\n- [Code and reproducibility](code.html)', '''<div class="project-grid">
<a class="project-card" href="numerical.html"><strong>Numerical study</strong><span>AC power flow, solver convergence and independent verification.</span></a>
<a class="project-card" href="model.html"><strong>Dataset and model comparison</strong><span>Data, trained models, accuracy and diagnostic evidence.</span></a>
<a class="project-card" href="presentation.html"><strong>Presentation</strong><span>Course slides and final walkthrough.</span></a>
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
            'numerical.md': [('Problem and equations','problem-and-equations'),('Solver comparison','solver-comparison'),('Newton–Raphson','newtonraphson'),('Broyden','broyden'),('Independent verification','independent-verification'),('Iteration history','iteration-history')],
            'model.md': [('Data and task','data-and-task'),('Dataset audit','dataset-audit'),('Models and validation','models-and-validation'),('Selected hyperparameters','selected-hyperparameters'),('Unified model comparison','unified-model-comparison'),('Learning curve','learning-curve'),('Quantitative residual analysis','quantitative-residual-analysis'),('Permutation importance','permutation-importance-for-the-cv-selected-model')]
        }[name]
        nav += '\n\n<div class="jump-links"><strong>On this page</strong>' + ''.join(f'<a href="#{anchor}">{label}</a>' for label,anchor in links) + '</div>' 
    (ROOT/name).write_text(f'---\nlayout: default\ntitle: "{title}"\n---\n\n# {title}\n\n{nav}\n\n{body}\n',encoding='utf-8')

def site(r):
    n=r['numerical']; m=r.get('machine_learning'); a=n['solvers']['Newton–Raphson']; b=n['solvers']['Broyden']
    ml_abstract='Machine learning results are pending. Run the complete experiment before submission.' if not m else f"The study compares RBF Kernel Ridge, Extra Trees and MLP regressors on the UCI electrical grid stability data. Training-only cross-validation selects {m['selected_by_CV_MAE']}; the lowest observed held-out MAE belongs to {m['lowest_test_MAE']} ({fmt(m['models'][m['lowest_test_MAE']]['MAE_s^-1'])} s⁻¹). Simulated data cannot establish real-world reliability."
    page('index.md','Smart Grid Stability Prediction and Nonlinear Numerical Analysis',f"## Numerical abstract\nA lossless AC power-flow problem is solved with Newton–Raphson and Broyden and independently checked with Brent's method. Newton obtains a receiving-end voltage of {fmt(a['voltage_pu'])} p.u. and phase angle {fmt(a['angle_rad'])} rad.\n\n## Machine learning abstract\n{ml_abstract}\n\n## Project pages\n- [Numerical study](numerical.html)\n- [Dataset and model comparison](model.html)\n- [Presentation](presentation.html)\n- [Code and reproducibility](code.html)")
    solver_comparison = '\n## Solver comparison\n\n| Result | Newton–Raphson | Broyden |\n|---|---:|---:|\n'
    for key in ('voltage_pu','angle_deg','iterations_count','residual_pu','voltage_check_abs_pu'):
        solver_comparison += f'| {display_label(key)} | {fmt(a[key])} | {fmt(b[key])} |\n'
    solver_comparison += '\nBoth methods reach the same operating point within the specified tolerance; Newton requires fewer iterations in this experiment.\n'
    page('numerical.md','Nonlinear AC power flow',"""## Problem and equations
A lossless two-bus AC network is considered separately from the delayed-control dataset. The unknowns are receiving-end angle δ and voltage V. P and Q are signed net injections. Per-unit quantities are dimensionless.

`F1 = EV sin(δ)/X − P`

`F2 = (V² − EV cos(δ))/X − Q`

The analytical Jacobian is obtained by differentiating with respect to δ and V:

`J = [[EV cos(δ)/X, E sin(δ)/X], [EV sin(δ)/X, (2V − E cos(δ))/X]]`

Newton solves `J Δx = −F` at each iteration. Broyden starts from the same Jacobian and applies `B_new = B + (y − Bs)sᵀ/(sᵀs)` where s is the step and y is the change in residual. The stopping criterion is the infinity norm of the residual.

## Inputs
"""+kv(n['inputs'])+solver_comparison+'\n## Newton–Raphson\n'+kv(a)+'\n## Broyden\n'+kv(b)+"\n## Independent verification\nEliminate the angle with u = V² and solve `(u−XQ)²+(XP)²−E²u=0` on the high-voltage branch using Brent's method.\n\n"+kv(n['independent_check'])+'\n![Residual convergence](figures/convergence.png)\n\nNewton uses fewer iterations in this particular experiment; Broyden updates its Jacobian approximation rather than recomputing it. Convergence does not prove dynamic stability. Both methods are local solvers and the initial guess matters.')

    extra = "\n## Finite-difference Jacobian check\n"
    extra += "The analytical Jacobian is verified using centered finite differences: J[:,j] = (F(x+h*e_j)-F(x-h*e_j))/(2*h).\n\n"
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

    body='''## Data and task
Arzamasov, V. (2018). [Electrical Grid Stability Simulated Data](https://doi.org/10.24432/C5PG66). UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The data describe a simulated four-node grid, not field measurements.

Predict `stab`, the maximum real part of a characteristic root (s⁻¹). Positive values indicate linear instability. Exclude `stabf` (target leakage) and `p1` (redundancy). Reaction times are in s, normalized power parameters in s⁻², and elasticity coefficients in s⁻¹.

## Models and validation
Kernel Ridge uses an RBF kernel and L2 regularization. Extra Trees averages randomized regression trees. MLP uses nonlinear hidden layers and early stopping. The KRR and MLP pipelines scale the input and target within the fitting procedure. Grid search uses only the training split. Select the model by lowest mean cross-validation MAE, then audit held-out performance. The training-mean baseline is a reference, not a fourth tuned model.

'''
    if m:
        body+='## Dataset audit\n'+kv(m['data'])+'\n## Exploratory statistics\n| Variable | Unit | Min | Max | Mean | Pearson r (dimensionless) |\n|---|---|---:|---:|---:|---:|\n'
        for c,d in m['eda'].items():
            unit='s' if c.startswith('tau') else 's⁻²' if c.startswith('p') else 's⁻¹'
            body+='| '+' | '.join([c,unit,*[fmt(v) for v in d.values()]])+' |\n'
        body+='\n## Held-out and validation comparison\n| Metric | '+' | '.join(m['models'])+' |\n|---|'+'---:|'*len(m['models'])+'\n'
        for key,label,direction in METRICS:
            values=[v[key] for v in m['models'].values()]
            best=direction(values) if direction else None
            body+='| '+label+' | '+' | '.join('**'+fmt(v)+'**' if best is not None and v==best else fmt(v) for v in values)+' |\n'
        body+='\nBold entries mark the best observed value among trained models for metrics with a preferred direction.\n' 
        body+='\n## Selected hyperparameters\n'
        for name,v in m['models'].items(): body+=f'\n### {name}\n'+kv({'candidate_count':v['candidate_count'], **{key.split('__')[-1]: value for key,value in v['best_parameters'].items()}})
        body+='\n## Mean baseline\n'+kv(m['baseline_reference_only'])+'\n## Evidence-based comparison\n'
        body+=f"Selected by training-only CV: **{m['selected_by_CV_MAE']}**. Lowest observed test MAE: **{m['lowest_test_MAE']}**. A different test winner is possible; do not retune using the test set.\n\n"
        for key,label,direction in METRICS:
            vals={k:v[key] for k,v in m['models'].items() if v[key] is not None}
            if direction and vals:
                val=direction(vals.values()); leaders=', '.join(k for k,v in vals.items() if v==val)
                body+=f'- **{label}:** {leaders} — {fmt(val)} (best observed).\n'
        body+='\nA smaller error gap can indicate less overfitting, but must be considered alongside absolute errors. The comparisons do not establish causal reasons for superiority; investigate smoothness, regularization and feature interactions as hypotheses.\n\n'
        body+='\n'.join(f'![{x}](figures/{x}.png)\n' for x in ['mae','predictions','residuals','importance'])+'\n## Permutation importance for the CV-selected model\n'+kv(m['permutation_importance_s^-1'], 'MAE increase (s⁻¹)')+'\nImportance is measured as the increase in MAE (s⁻¹), not causal influence.'
        body += '\n## Discussion and conclusion\n\nThe Multilayer Perceptron achieved the best overall predictive performance in the reported experiment according to mean cross-validation MAE and held-out test MAE. It also achieved the lowest RMSE, highest R2, and highest balanced accuracy among the three trained models. However, Kernel Ridge Regression provided better near-boundary accuracy, a smaller generalization gap, and slightly lower cross-validation variability. Extra Trees showed a substantially larger generalization gap. Nonlinear feature interactions may explain the strong MLP performance, although statistical significance and causal superiority have not been established.\n\n'

        body += "\n## EDA decisions and validation protocol\n\n"
        body += "- No missing input values were found, so imputation was unnecessary.\n"
        body += "- Identical feature-vector duplicates were checked before splitting.\n"
        body += "- The redundant p1 feature was removed because power parameters sum to zero.\n"
        body += "- The target-derived stabf feature was excluded to prevent leakage.\n"
        body += "- Kernel Ridge and MLP use input and target scaling within the fitting procedure; Extra Trees uses a pipeline without scaling.\n"
        body += "- A stratified random split uses the stability-label sign, with the seed and split counts reported in the data audit.\n"
        body += "- The same shuffled training-only cross-validation folds and MAE score apply to the dummy and all trained models.\n"
        body += "- This rerun retains the original split and search settings. Previously observed test outcomes were not used to change model choices. The test set is not a new independent holdout.\n"

        body += "\n## Unified model comparison\n"
        body += "| Model | CV mean MAE (s⁻¹) | CV SD (s⁻¹) | Test MAE (s⁻¹) |\n|---|---:|---:|---:|\n"

        all_models = {"Dummy mean": m["baseline_reference_only"], **m["models"]}

        for name, values in all_models.items():
            body += "| " + " | ".join([
                ('**'+name+'**' if name==m['selected_by_CV_MAE'] else name),
                ('**'+fmt(values["CV_MAE_s^-1"])+'**' if name==m['selected_by_CV_MAE'] else fmt(values["CV_MAE_s^-1"])),
                fmt(values["CV_MAE_std_s^-1"]),
                ('**'+fmt(values["MAE_s^-1"])+'**' if name==m['lowest_test_MAE'] else fmt(values["MAE_s^-1"]))
            ]) + " |\n"

        body += "\n## Learning curve\n"
        body += "\n![Learning curve](figures/learning_curve.png)\n"
        body += "\n| Training count | Training MAE (s⁻¹) | Validation MAE (s⁻¹) | Validation SD (s⁻¹) | Gap (s⁻¹) |\n|---:|---:|---:|---:|---:|\n"

        for entry in m["learning_curve_diagnostics"]:
            body += "| " + " | ".join(fmt(v) for v in entry.values()) + " |\n"

        body += "\nThe learning curve uses the CV-selected model with fixed hyperparameters and training-only folds. The training-validation gap and validation-error trend help diagnose variance and potential benefits of more data.\n"

        body += "\n## Quantitative residual analysis\n"
        body += "\nPrediction error is defined as predicted minus actual stability.\n\n"
        body += kv(m["residual_diagnostics"])
        body += "\n![Residual analysis](figures/residual_analysis.png)\n"

    else: body+='**ML results pending: download the original dataset and execute `python run.py`. Do not submit this draft.**'
    if m:
        for figure, heading in [('importance','Permutation importance for the CV-selected model'),('residuals','Quantitative residual analysis')]:
            body=body.replace(f'![{figure}](figures/{figure}.png)\n','')
            body=body.replace('## '+heading+'\n','## '+heading+'\n\n'+f'![{figure}](figures/{figure}.png)\n\n')
        body=reorder_sections(body, [
            'Data and task','Dataset audit','Exploratory statistics',
            'Models and validation','EDA decisions and validation protocol','Selected hyperparameters',
            'Unified model comparison','Held-out and validation comparison','Mean baseline',
            'Evidence-based comparison','Learning curve','Quantitative residual analysis',
            'Permutation importance for the CV-selected model','Discussion and conclusion'])
    page('model.md','Dataset and machine learning comparison',body)
    page('presentation.md','Presentation', '''## Previous course presentation
[Week 10 RBF-SVR slides (PDF)](https://github.com/ulasutkuceylan/EEE213-Ulas-Utku-Ceylan-HW1/blob/main/week10/slides/EEE213_Week10_RBF_SVR_13slides_Hyperparameterization_Ulas_Utku_Ceylan.pdf)

[Week 10 PowerPoint](https://github.com/ulasutkuceylan/EEE213-Ulas-Utku-Ceylan-HW1/blob/main/week10/slides/EEE213_Week10_RBF_SVR_13slides_Hyperparameterization_Ulas_Utku_Ceylan.pptx)

## Final walkthrough
Explain the problem, residuals and independent check, then the dataset, validation strategy, comparison table, engineering errors and limitations. Demonstrate the reproduction command. Record in your own voice. Add the actual unlisted video link after recording.''')
    page('code.md','Code, sources and reproducibility', '''## Reproduce
From the repository root:

```bash
python -m pip install -r requirements.txt
python run.py
python verify_outputs.py
```

[Python source](run.py) · [Recorded console](console_output.txt) · [Results JSON](results.json)

## References

[1] V. Arzamasov, "Electrical Grid Stability Simulated Data," UCI Machine Learning Repository, 2018. [Online]. Available: <https://doi.org/10.24432/C5PG66>

[2] Creative Commons, "Attribution 4.0 International (CC BY 4.0)." [Online]. Available: <https://creativecommons.org/licenses/by/4.0/>

[3] Scikit-learn Developers, "Kernel ridge regression." [Online]. Available: <https://scikit-learn.org/stable/modules/kernel_ridge.html>

[4] Scikit-learn Developers, "ExtraTreesRegressor." [Online]. Available: <https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.ExtraTreesRegressor.html>

[5] Scikit-learn Developers, "MLPRegressor." [Online]. Available: <https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPRegressor.html>

[6] C. G. Broyden, "A class of methods for solving nonlinear simultaneous equations," Mathematics of Computation, vol. 19, no. 92, pp. 577-593, 1965. doi: 10.1090/S0025-5718-1965-0198670-6.

[7] SciPy Developers, "scipy.optimize.brentq." [Online]. Available: <https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.brentq.html>

## AI use
ChatGPT assisted with project planning, mathematical explanations, Python implementation, website preparation, and interpretation of results. I executed the experiments on my own computer and checked the saved results using the verification script. I am responsible for understanding and defending the numerical and machine learning methods.
'''+ '\n## Software versions\n'+kv(r['software']))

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
        site(json.loads((ROOT/'results.json').read_text(encoding='utf-8')))
        print('Site regenerated from saved results.')
        return
    with threadpool_limits(limits=2):
        result={'numerical':numerical()}
        if not args.numerical_only: result['machine_learning']=ml()
    result['software']={'numpy':np.__version__,'pandas':pd.__version__,'scikit-learn':sklearn.__version__,'scipy':scipy.__version__}
    output=json.dumps(result,indent=2,allow_nan=False)
    (ROOT/'results.json').write_text(output+'\n',encoding='utf-8')
    (ROOT/'console_output.txt').write_text(output+'\n',encoding='utf-8')
    site(result); print(output)
if __name__=='__main__': main()
