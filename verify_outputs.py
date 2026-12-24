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
if '--reproduce' in sys.argv:
    subprocess.run([sys.executable,str(root/'run.py')],check=True)
    new=json.loads((root/'results.json').read_text(encoding='utf-8'))
    for name,v in m['models'].items():
        for key in ('MAE_s^-1','RMSE_s^-1','R2_dimensionless','CV_MAE_s^-1'):
            assert math.isclose(v[key],new['machine_learning']['models'][name][key],rel_tol=1e-5,abs_tol=1e-8),(name,key)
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
