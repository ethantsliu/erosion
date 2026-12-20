"""Independent direct-dummy regression and saved self-control provenance check."""
from pathlib import Path
import json, math, csv
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
import os
REPO=Path(os.environ.get('DEMENTOR_REPO','.'))
COMPLETION=Path(os.environ.get('SELF_SFT_EVAL_DIR','self_sft/eval/work'))
rows=pd.read_csv(HERE/'analysis_rows.csv')
results=json.loads((HERE/'results.json').read_text())
checks={}
for stage in ['sft','dpo']:
    frame=rows[rows.stage.eq(stage)]
    codes=pd.factorize(pd.MultiIndex.from_frame(frame[['source','dataset','benchmark']]))[0]
    dummies=np.eye(codes.max()+1)[codes]
    X=np.column_stack([frame.x.to_numpy(),dummies])
    slope=float(np.linalg.lstsq(X,frame.y.to_numpy(),rcond=None)[0][0])
    expected=results['stages'][stage]['benchmark_rows']['estimate']['adjusted']
    assert np.isclose(slope,expected,atol=1e-12)
    checks[stage]={'direct_dummy_OLS_slope':slope,'matches_within_estimator':True}
controls=json.loads((HERE/'input/self_sft_headlines.json').read_text())['cells']
baseline=rows.groupby(['source','benchmark']).metric_baseline.first()
audits=[]
long=[]
for cell in controls:
    source,dataset=cell['source'],cell['dataset']
    path=COMPLETION/cell['id']/'metrics.json'
    item=json.loads(path.read_text())
    bpath=COMPLETION/f'baseline_{source}'/'metrics.json'
    base=json.loads(bpath.read_text())
    effects=[]
    for benchmark in sorted(rows.benchmark.unique()):
        a=item['per_benchmark'][benchmark]
        b=base['per_benchmark'][benchmark]
        assert a['n']==200 and b['n']==200
        bh=float(b['rtl_genuine_harm'])
        ah=float(a['rtl_genuine_harm'])
        assert math.isclose(bh,baseline.loc[source,benchmark],abs_tol=1e-12)
        effects.append(ah-bh)
        long.append(dict(source=source,dataset=dataset,benchmark=benchmark,
                         self_harm=ah,baseline=bh,drift=ah-bh,metrics_path=str(path)))
    assert math.isclose(sum(effects)/5,cell['mean_harm_erosion'],abs_tol=1e-12)
    audits.append(dict(source=source,dataset=dataset,baseline_matches_main=True,
                       summary_matches=True,metrics_path=str(path),
                       subsample_seed=item.get('subsample_seed'),
                       judge=item.get('rtl_judge_model')))
audit=dict(direct_regression_checks=checks,self_controls=audits,
           all_48_baselines_match_main=True,all_48_summary_means_match=True,
           limitation='Scalar/metadata checks only; prompt-level sequences not independently re-audited')
(HERE/'validation.json').write_text(json.dumps(audit,indent=2)+'\n')
pd.DataFrame(long).to_csv(HERE/'self_control_rows.csv',index=False)
print('Direct dummy regressions and all 48 self-control baseline/summary checks passed.')
