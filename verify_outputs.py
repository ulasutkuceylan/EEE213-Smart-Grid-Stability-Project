"""Check saved numerical agreement and independently recompute ML outputs on demand."""
import json, math, subprocess, sys
from pathlib import Path
root=Path(__file__).resolve().parent
r=json.loads((root/'results.json').read_text(encoding='utf-8'))
assert 'machine_learning' in r, 'Run the full experiment first.'
for v in r['numerical']['solvers'].values():
    assert v['residual_pu'] <= r['numerical']['inputs']['tolerance_pu']
    assert v['voltage_check_abs_pu'] < 1e-8 and v['angle_check_abs_rad'] < 1e-8
m=r['machine_learning']; assert m['selected_by_CV_MAE']==min(m['models'],key=lambda k:m['models'][k]['CV_MAE_s^-1'])
assert m['lowest_test_MAE']==min(m['models'],key=lambda k:m['models'][k]['MAE_s^-1'])
assert m['data']['train_count']+m['data']['test_count']==m['data']['raw_rows_count']-m['data']['removed_feature_duplicates_count']
expected={'Kernel Ridge Regression','Extra Trees Regression','Multilayer Perceptron','Histogram Gradient Boosting','Gaussian Process Regression'}
assert set(m['models'])==expected, 'Expected the five trained models'
assert m['data']['folds_count']==5 and m['data']['seed_dimensionless']==42
assert m['data']['train_count']==8000 and m['data']['test_count']==2000
assert all(v['candidate_count']==4 for v in m['models'].values())
assert len(m['learning_curve_diagnostics'])==5
import run
n=r['numerical']; evidence=run.numerical_evidence(n)
for k,v in evidence.items():
    if isinstance(v,list):
        import numpy as np
        assert np.allclose(v,n['worked_evidence'][k],rtol=1e-9,atol=1e-12), k
    else:
        assert math.isclose(v,n['worked_evidence'][k],rel_tol=1e-9,abs_tol=1e-12),k
assert evidence['Brent_lower_polynomial_pu_squared']*evidence['Brent_upper_polynomial_pu_squared'] < 0
assert math.isclose(evidence['recovered_active_power_pu'],n['inputs']['net_active_power_pu'],abs_tol=1e-10)
assert math.isclose(evidence['recovered_reactive_power_pu'],n['inputs']['net_reactive_power_pu'],abs_tol=1e-10)
for name,hist in n['residual_history_pu'].items():
    assert len(hist)==n['solvers'][name]['iterations_count']+1
    assert hist[-1] == n['solvers'][name]['residual_pu']
    assert all(v>0 for v in hist)
    assert math.isclose(hist[1],evidence['first_residual_pu'],abs_tol=1e-12)
    assert all(v>n['inputs']['tolerance_pu'] for v in hist[:-1])
for row in n['iteration_table']:
    for name,hist in n['residual_history_pu'].items():
        i=row['iteration_count']
        assert row[name]==(hist[i] if i<len(hist) else None)
for checks in n['finite_difference_check']['checks'].values():
    assert max(checks.values())<1e-6
print('Numerical residual, first-iteration, Brent and Jacobian evidence checks passed.')
# Independently rerun the numerical solvers rather than merely reading saved results.
rerun=run.numerical()
for name,row in n['solvers'].items():
    actual=rerun['solvers'][name]
    assert actual['iterations_count']==row['iterations_count'],name
    assert actual['residual_pu']<=n['inputs']['tolerance_pu'],name
    for key in ('voltage_pu','angle_rad'):
        assert math.isclose(actual[key],row[key],rel_tol=1e-9,abs_tol=1e-10),(name,key)
print('Independent numerical rerun passed: both solvers reproduce the saved operating point.')
# Audit raw observations, redundancy and exclusions before recomputing EDA.
raw=run.load()
d=m['data']
assert raw.shape==(d['raw_rows_count'],d['raw_columns_count'])
assert int(raw.isna().sum().sum())==d['missing_cells_count']
assert int(raw.duplicated().sum())==d['duplicate_rows_count']
assert 'stab' not in d['features'] and 'stabf' not in d['features'] and 'p1' not in d['features']
assert len(d['features'])==d['feature_count']==len(set(d['features']))
import numpy as np
assert np.allclose(raw[['p1','p2','p3','p4']].sum(axis=1),0,atol=1e-10)
assert ((raw['stab']>0)==(raw['stabf']=='unstable')).all()
eda_frame=raw.drop_duplicates(subset=d['features'])
assert len(raw)-len(eda_frame)==d['removed_feature_duplicates_count']
print('Raw dataset audit passed: dimensions, missing cells, duplicates, power balance and target leakage checks.')
# Recompute descriptive EDA independently from the same retained observations.
assert len(eda_frame)==m['data']['train_count']+m['data']['test_count']
for col,row in m['eda'].items():
    series=eda_frame[col]
    calculated={'min':series.min(),'max':series.max(),'mean':series.mean(),
                'correlation_with_stab':series.corr(eda_frame['stab'])}
    for key,value in calculated.items():
        assert math.isclose(float(value),row[key],rel_tol=1e-10,abs_tol=1e-12),(col,key)
assert set(m['eda'])==set(m['data']['features'])|{'stab'}
print(f"Exploratory statistics independently verified: {len(m['eda'])} variables; {len(eda_frame)} retained observations.")
audit=run.dummy_r2_audit(r)
assert audit['test_stable_count']+audit['test_unstable_count']==m['data']['test_count']
assert audit['train_stable_count']+audit['train_unstable_count']==m['data']['train_count']
assert audit['test_near_boundary_count']==m['data']['near_boundary_count']
assert abs(audit['training_R2_dimensionless'])<1e-12
assert math.isclose(audit['test_R2_dimensionless'],m['baseline_reference_only']['R2_dimensionless'],abs_tol=1e-10)
base=m['baseline_reference_only']
assert run.mse_skill_score(base,base)==base['test_R2_OS_dimensionless']==0
assert math.isclose(base['RMSE_s^-1']**2, audit['test_SSE_s^-2']/m['data']['test_count'],abs_tol=1e-12)
assert 'test_R2_OS_dimensionless' in m['metric_definitions'] and 'R2_dimensionless' in m['metric_definitions']
for name,v in m['models'].items():
    assert all(math.isfinite(v[k]) for k in ('MAE_s^-1','RMSE_s^-1','R2_dimensionless','CV_MAE_s^-1'))
    assert math.isclose(v['R2_dimensionless'],1-v['RMSE_s^-1']**2*m['data']['test_count']/audit['test_SST_s^-2'],abs_tol=1e-10),name
    assert math.isclose(run.mse_skill_score(v,m['baseline_reference_only']),1-v['RMSE_s^-1']**2/audit['test_SSE_s^-2']*m['data']['test_count'],abs_tol=1e-10),name
    assert math.isclose(v['test_R2_OS_dimensionless'],run.mse_skill_score(v,base),abs_tol=1e-12),name
    assert 0 <= v['test_R2_OS_dimensionless'] <= 1, name
    assert 0 <= v['MAE_s^-1'] <= v['RMSE_s^-1'],name
    assert math.isclose(v['generalization_gap_s^-1'],v['MAE_s^-1']-v['train_MAE_s^-1'],abs_tol=1e-12),name
    assert math.isclose(v['baseline_improvement_percent'],100*(1-v['MAE_s^-1']/base['MAE_s^-1']),abs_tol=1e-10),name
    assert v['false_stable_count']<=audit['test_unstable_count']
    assert math.isclose(v['unstable_recall_dimensionless'],1-v['false_stable_count']/audit['test_unstable_count'],abs_tol=1e-12),name
    assert 0 <= v['R2_dimensionless'] <= 1, name
for x in m['learning_curve_diagnostics']:
    assert math.isclose(x['gap_s^-1'],x['validation_MAE_s^-1']-x['training_MAE_s^-1'],abs_tol=1e-12)
rd=m['residual_diagnostics']; chosen=m['models'][m['selected_by_CV_MAE']]
assert math.isclose(chosen['RMSE_s^-1']**2,rd['mean_error_s^-1']**2+rd['error_sd_s^-1']**2,abs_tol=1e-12)
assert set(m['permutation_importance_s^-1'])==set(m['data']['features'])
assert max(m['models'],key=lambda k:m['models'][k]['test_R2_OS_dimensionless'])==min(m['models'],key=lambda k:m['models'][k]['RMSE_s^-1'])
print('Model ranking, both R² definitions, error and diagnostic identities passed.')
print(f"Verified models: {len(m['models'])}; dummy benchmark-relative test R²_OS = {run.mse_skill_score(m['baseline_reference_only'],m['baseline_reference_only']):.1f}.")
if '--reproduce' in sys.argv:
    subprocess.run([sys.executable,str(root/'run.py')],check=True)
    new=json.loads((root/'results.json').read_text(encoding='utf-8'))
    assert set(new['machine_learning']['models'])==expected
    assert new['machine_learning']['selected_by_CV_MAE']==m['selected_by_CV_MAE']
    for name,v in {'Dummy mean':m['baseline_reference_only'],**m['models']}.items():
        candidate=new['machine_learning']['baseline_reference_only'] if name=='Dummy mean' else new['machine_learning']['models'][name]
        for key in ('MAE_s^-1','RMSE_s^-1','R2_dimensionless','test_R2_OS_dimensionless','CV_MAE_s^-1'):
            assert math.isclose(v[key],candidate[key],rel_tol=1e-5,abs_tol=1e-8),(name,key)
    for name,row in n['solvers'].items():
        updated=new['numerical']['solvers'][name]
        assert updated['iterations_count']==row['iterations_count']
        for key in ('voltage_pu','angle_rad'):
            assert math.isclose(updated[key],row[key],rel_tol=1e-9,abs_tol=1e-10),(name,key)
    print('Full rerun numerical and ML metric comparison passed.')
if '--check-site' in sys.argv:
    import shutil, tempfile
    import run
    pages = ('index.md', 'numerical.md', 'model.md', 'presentation.md', 'code.md')
    original_root = run.ROOT
    with tempfile.TemporaryDirectory() as temporary:
        run.ROOT = Path(temporary)
        try:
            shutil.copyfile(root/'requirements.txt', run.ROOT/'requirements.txt')
            run.site(json.loads((root/'results.json').read_text(encoding='utf-8')))
            for page in pages:
                assert (root/page).read_text(encoding='utf-8') == (run.ROOT/page).read_text(encoding='utf-8'), page
        finally:
            run.ROOT = original_root
    from PIL import Image
    figures=('convergence.png','mae.png','predictions.png','learning_curve.png','residuals.png','residual_analysis.png','importance.png')
    for name in figures:
        with Image.open(root/'figures'/name) as im:
            assert im.format=='PNG' and min(im.size)>0
            im.verify()
    print(f'Generated site page checks passed: {len(pages)} pages; valid figure files: {len(figures)}.')
print('Saved result checks passed.')
