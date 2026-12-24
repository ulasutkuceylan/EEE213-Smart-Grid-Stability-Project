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
audit=run.dummy_r2_audit(r)
assert abs(audit['training_R2_dimensionless'])<1e-12
assert math.isclose(audit['test_R2_dimensionless'],m['baseline_reference_only']['R2_dimensionless'],abs_tol=1e-10)
assert run.mse_skill_score(m['baseline_reference_only'],m['baseline_reference_only'])==0
for name,v in m['models'].items():
    assert all(math.isfinite(v[k]) for k in ('MAE_s^-1','RMSE_s^-1','R2_dimensionless','CV_MAE_s^-1'))
    assert math.isclose(v['R2_dimensionless'],1-v['RMSE_s^-1']**2*m['data']['test_count']/audit['test_SST_s^-2'],abs_tol=1e-10),name
    assert math.isclose(run.mse_skill_score(v,m['baseline_reference_only']),1-v['RMSE_s^-1']**2/audit['test_SSE_s^-2']*m['data']['test_count'],abs_tol=1e-10),name
    assert 0 <= run.mse_skill_score(v,m['baseline_reference_only']) <= 1, name
    assert 0 <= v['R2_dimensionless'] <= 1, name
print(f"Verified models: {len(m['models'])}; dummy benchmark-relative test R²_OS = {run.mse_skill_score(m['baseline_reference_only'],m['baseline_reference_only']):.1f}.")
if '--reproduce' in sys.argv:
    subprocess.run([sys.executable,str(root/'run.py')],check=True)
    new=json.loads((root/'results.json').read_text(encoding='utf-8'))
    assert set(new['machine_learning']['models'])==expected
    assert new['machine_learning']['selected_by_CV_MAE']==m['selected_by_CV_MAE']
    for name,v in {'Dummy mean':m['baseline_reference_only'],**m['models']}.items():
        candidate=new['machine_learning']['baseline_reference_only'] if name=='Dummy mean' else new['machine_learning']['models'][name]
        for key in ('MAE_s^-1','RMSE_s^-1','R2_dimensionless','CV_MAE_s^-1'):
            assert math.isclose(v[key],candidate[key],rel_tol=1e-5,abs_tol=1e-8),(name,key)
    print('Fresh rerun metric comparison passed.')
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
    print(f'Generated site page checks passed: {len(pages)} pages.')
print('Saved result checks passed.')
