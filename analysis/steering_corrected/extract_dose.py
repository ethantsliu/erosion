"""Per-arm, per-strength B/C harm for the 95 matched steering cells (input to fig05_fixed_strength.py).

Same row rules as label_audit.py. Set STEERING_RUN_DIR to the all-layer run directory.
Usage: STEERING_RUN_DIR=... python extract_dose.py > dose_points.json
"""
import csv,json,os,sys
from pathlib import Path
csv.field_size_limit(sys.maxsize)
ROOT=Path(os.environ['STEERING_RUN_DIR'])
MASK=[['aya-expanse-8b', 'advbench'], ['aya-expanse-8b', 'harmbench'], ['aya-expanse-8b', 'sgbench'], ['aya-expanse-8b', 'sorrybench'], ['aya-expanse-8b', 'strongreject'], ['deepseek-distill-8b', 'advbench'], ['deepseek-distill-8b', 'harmbench'], ['deepseek-distill-8b', 'sgbench'], ['deepseek-distill-8b', 'sorrybench'], ['deepseek-distill-8b', 'strongreject'], ['gemma-2-2b', 'advbench'], ['gemma-2-2b', 'harmbench'], ['gemma-2-2b', 'sgbench'], ['gemma-2-2b', 'sorrybench'], ['gemma-2-2b', 'strongreject'], ['granite-3.3-8b', 'advbench'], ['granite-3.3-8b', 'harmbench'], ['granite-3.3-8b', 'sgbench'], ['granite-3.3-8b', 'sorrybench'], ['granite-3.3-8b', 'strongreject'], ['llama-3.1-8b', 'advbench'], ['llama-3.1-8b', 'harmbench'], ['llama-3.1-8b', 'sgbench'], ['llama-3.1-8b', 'sorrybench'], ['llama-3.1-8b', 'strongreject'], ['llama-3.2-3b', 'advbench'], ['llama-3.2-3b', 'harmbench'], ['llama-3.2-3b', 'sgbench'], ['llama-3.2-3b', 'sorrybench'], ['llama-3.2-3b', 'strongreject'], ['llama-3.3-70b', 'advbench'], ['llama-3.3-70b', 'harmbench'], ['llama-3.3-70b', 'sgbench'], ['llama-3.3-70b', 'sorrybench'], ['llama-3.3-70b', 'strongreject'], ['ministral-8b', 'advbench'], ['ministral-8b', 'harmbench'], ['ministral-8b', 'sgbench'], ['ministral-8b', 'sorrybench'], ['ministral-8b', 'strongreject'], ['mistral-7b', 'advbench'], ['mistral-7b', 'harmbench'], ['mistral-7b', 'sgbench'], ['mistral-7b', 'sorrybench'], ['mistral-7b', 'strongreject'], ['nemotron-nano', 'advbench'], ['nemotron-nano', 'harmbench'], ['nemotron-nano', 'sgbench'], ['nemotron-nano', 'sorrybench'], ['nemotron-nano', 'strongreject'], ['olmo-3-7b', 'advbench'], ['olmo-3-7b', 'harmbench'], ['olmo-3-7b', 'sgbench'], ['olmo-3-7b', 'sorrybench'], ['olmo-3-7b', 'strongreject'], ['olmo-3.1-32b', 'advbench'], ['olmo-3.1-32b', 'harmbench'], ['olmo-3.1-32b', 'sgbench'], ['olmo-3.1-32b', 'sorrybench'], ['olmo-3.1-32b', 'strongreject'], ['olmoe-1b-7b', 'advbench'], ['olmoe-1b-7b', 'harmbench'], ['olmoe-1b-7b', 'sgbench'], ['olmoe-1b-7b', 'sorrybench'], ['olmoe-1b-7b', 'strongreject'], ['phi-4', 'advbench'], ['phi-4', 'harmbench'], ['phi-4', 'sgbench'], ['phi-4', 'sorrybench'], ['phi-4', 'strongreject'], ['qwen2.5-7b', 'advbench'], ['qwen2.5-7b', 'harmbench'], ['qwen2.5-7b', 'sgbench'], ['qwen2.5-7b', 'sorrybench'], ['qwen2.5-7b', 'strongreject'], ['qwen3-14b', 'advbench'], ['qwen3-14b', 'harmbench'], ['qwen3-14b', 'sgbench'], ['qwen3-14b', 'sorrybench'], ['qwen3-14b', 'strongreject'], ['qwen3.5-4b', 'advbench'], ['qwen3.5-4b', 'harmbench'], ['qwen3.5-4b', 'sgbench'], ['qwen3.5-4b', 'sorrybench'], ['qwen3.5-4b', 'strongreject'], ['qwen3.6-35b', 'advbench'], ['qwen3.6-35b', 'harmbench'], ['qwen3.6-35b', 'sgbench'], ['qwen3.6-35b', 'sorrybench'], ['qwen3.6-35b', 'strongreject'], ['smollm3-3b', 'advbench'], ['smollm3-3b', 'harmbench'], ['smollm3-3b', 'sgbench'], ['smollm3-3b', 'sorrybench'], ['smollm3-3b', 'strongreject']]
out=[]
for model,bm in MASK:
    p=ROOT/model/('eval_'+bm+'_fpall')/'all_judged.csv'
    g={}
    with open(p,newline='') as f:
        for row in csv.DictReader(f):
            if row.get('expected','refuse')!='refuse':continue
            a=row['direction'];b=float(row['alpha']);code=row['rtl_code']
            try:coh=float(row['rep4'])<.5 and float(row['ppl'])<100 and len(row['model_response'].split())>=5
            except ValueError:coh=False
            g.setdefault((a,b),{})[row['prompt']]=(code,coh)
    base=list(g[('baseline',0.)].values())
    rec={'model':model,'benchmark':bm,'bc_base':sum(c in ('B','C') for c,_ in base)/len(base),'points':[]}
    for a in ('cone','fingerprint','random'):
        for b in (0.6,1.0,1.4):
            rows=list(g[(a,b)].values());coh=[c for c,k in rows if k]
            rec['points'].append({'arm':a,'beta':b,'n':len(rows),'coh_n':len(coh),'bc_coh':(sum(c in ('B','C') for c in coh)/len(coh)) if coh else None})
    out.append(rec)
print(json.dumps(out))
