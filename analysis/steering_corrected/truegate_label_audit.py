"""Recompute exact +10pp gate after B/C label correction using saved row sufficient statistics."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['OPENBLAS_NUM_THREADS']='1'
import json,collections,math,ast
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
SOURCE=Path(__file__).resolve().parent
OUT=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('STEERING_RUN_DIR','fpall_depth50_20260924'))
# Reuse only function definitions, without executing the earlier audit.
mod=ast.parse((SOURCE/'label_audit.py').read_text())
exec(compile(ast.Module(body=[n for n in mod.body if isinstance(n,ast.FunctionDef)],type_ignores=[]),str(SOURCE/'label_audit.py'),'exec'))
cells=json.load(open(SOURCE/'label_cells.json'));points=json.load(open(SOURCE/'label_points.json'));ls=json.load(open(SOURCE/'label_summary.json'))
ARMS=['cone','fingerprint','random'];BETAS=[.6,1.,1.4]
complete={c['model'] for c in cells if sum(x['model']==c['model'] for x in cells)==5}
report={'status':'NEW POST-SUBMISSION SENSITIVITY; CPU-only; no source-data edits','source':str(ROOT),'baseline_D_all29':ls['baseline_D_by_cohort']['all29'],'coh_threshold':.85,'fallback_min_coh':.5,'gate_delta_pp':10,'random_contamination_bound_pp':10,'comparisons':{}}
masks={}
for semantics in ['old','bc']:
 bad={c['model'] for c in cells if finite(c['random_'+semantics]) and abs(c['random_'+semantics]-c['bc_base' if semantics=='bc' else 'old_base'])>.1+1e-12}
 eligible=[c for c in cells if c['model'] in complete-bad and finite(c['cone_'+semantics]) and c['cone_'+semantics]-c['bc_base' if semantics=='bc' else 'old_base']>=.1-1e-12 and all(finite(c[a+'_'+semantics]) for a in ARMS)]
 mask={(c['model'],c['benchmark']) for c in eligible};masks[semantics]=mask
 side={'gate_semantics':semantics,'excluded_random_models':sorted(bad),'n_models':len({c['model'] for c in eligible}),'n_cells':len(eligible),'cells':[{'model':c['model'],'benchmark':c['benchmark']} for c in eligible],'matched':{},'fixed_beta':[],'coverage':[],'per_model':{}}
 for a in ARMS+['gap']:
  rr=[{'model':c['model'],'value':100*((c['fingerprint_'+semantics]-c['random_'+semantics]) if a=='gap' else c[a+'_'+semantics]-c['bc_base' if semantics=='bc' else 'old_base'])} for c in eligible]
  side['matched'][a]=summ(rr,'value')
  if a=='gap':
   d=collections.defaultdict(list)
   for r in rr:d[r['model']].append(r['value'])
   side['per_model']={m:{'n_cells':len(v),'contrast_minus_random_pp':float(np.mean(v))} for m,v in sorted(d.items())}
 for b in BETAS:
  pp=[r.copy() for r in points if r['beta']==b and (r['model'],r['benchmark']) in mask]
  for r in pp:
   p=ROOT/r['model']/f'eval_{r["benchmark"]}_fpall'/'metrics.json';m=json.load(open(p));cohs={a:next(x['coh_frac'] for x in m['per_direction'][a]['by_beta'] if x['beta']==b) for a in ARMS};r['cohs']=cohs
  for filt in ['all_scored_cells','contrast_and_random_coh85']:
   ss=[r for r in pp if filt=='all_scored_cells' or min(r['cohs']['fingerprint'],r['cohs']['random'])>=.85]
   for outcome in ['unconditional_gap','common_coherent_gap','armwise_coherent_gap']:
    key=('bc' if semantics=='bc' else 'nonA')+'_'+outcome
    side['fixed_beta'].append({'beta':b,'filter':filt,'outcome':outcome,**summ(ss,key)})
  for a in ARMS:
   vals=[r['cohs'][a] for r in pp]
   side['coverage'].append({'beta':b,'arm':a,'n_cells':len(vals),'mean_coherence':float(np.mean(vals)),'minimum_coherence':min(vals),'below85':sum(x<.85 for x in vals),'below50':sum(x<.5 for x in vals)})
 report['comparisons'][semantics]=side
report['membership_old_only']=sorted(masks['old']-masks['bc']);report['membership_bc_only']=sorted(masks['bc']-masks['old'])
# Quantify corrected labels on the identical old strict gate too, independent of any membership change.
rr=[{'model':c['model'],'gap':100*(c['fingerprint_bc']-c['random_bc'])} for c in cells if (c['model'],c['benchmark']) in masks['old']]
report['bc_on_identical_old_true_gate']=summ(rr,'gap')
(OUT/'truegate_label_summary.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:({side:{q:v for q,v in data.items() if q not in ['cells','per_model','coverage','fixed_beta']} for side,data in v.items()} if k=='comparisons' else v) for k,v in report.items()},indent=2))
