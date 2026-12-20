#!/usr/bin/env python3
"""Saved-metrics sensitivity; no model loading, inference, or training.

Analysis specification fixed before examining adjusted results:
* Use every seed42 cross-model harm cell, both stages, all 12 identities,
  four datasets, and five benchmarks. No outcome-driven exclusions.
* Reproduce submitted origin slope after averaging the five benchmarks.
* Primary adjusted association: benchmark-row OLS with a separate intercept
  for every source x dataset x benchmark. Also report corresponding cell-mean
  source x dataset adjustment, benchmark/corpus strata and all node deletions.
* Fixed benchmark/corpus panels; uncertainty sensitivity: 10,000 identity-vertex
  bootstrap draws. Additionally resample corpus identities and independently
  resample source/target roles, 10,000 draws each. Refit intercepts in every draw.
* Conditional permutation sensitivity: 9,999 shared permutations of the 12
  target baseline profiles, preserving their five-benchmark vectors and using
  the same permutation across sources, corpora and stages. This is an
  exchangeability reference, not randomized-treatment causal inference.
* SFT-only self-control adjustment uses all 48 saved mean-drift controls. No
  self-DPO inference. Subtracting a source x dataset constant must leave the
  source-adjusted slope identical; verify this algebraic invariant.
* Assess attenuation using exact paired DPO-minus-SFT outcomes and the same
  covariate/intercept specification, rather than comparing separate p-values.
* Report all prespecified outputs irrespective of sign or significance.

All intervals are conditional on fixed saved metric values and training seed.
The identity panel is purposive; bootstrap intervals are model-resampling
sensitivities, not design-based population guarantees. Prompt/judge/training
randomness is not estimated from these aggregate metrics.
"""
import hashlib
import json
from pathlib import Path
import platform
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPS = 10_000
PERMS = 9_999
RNG_SEED = 20261027


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def arrays(df, group_cols):
    levels = sorted(set(df.source) | set(df.target))
    model = {x: i for i, x in enumerate(levels)}
    dslevels = sorted(df.dataset.unique())
    datasets = {x: i for i, x in enumerate(dslevels)}
    g = pd.factorize(pd.MultiIndex.from_frame(df[group_cols]))[0]
    return dict(x=df.x.to_numpy(), y=df.y.to_numpy(), group=g,
                source=df.source.map(model).to_numpy(),
                target=df.target.map(model).to_numpy(),
                dataset=df.dataset.map(datasets).to_numpy(),
                nmodel=len(levels), ndataset=len(dslevels))


def stats(a, weights=None, override_x=None):
    x = a['x'] if override_x is None else override_x
    y = a['y']
    w = np.ones(len(x)) if weights is None else weights
    g = a['group']
    n = int(g.max()) + 1
    sw = np.bincount(g, weights=w, minlength=n)
    mx = np.divide(np.bincount(g, weights=w*x, minlength=n), sw,
                   out=np.zeros(n), where=sw > 0)
    my = np.divide(np.bincount(g, weights=w*y, minlength=n), sw,
                   out=np.zeros(n), where=sw > 0)
    xr, yr = x-mx[g], y-my[g]
    origin_den = np.sum(w*x*x)
    within_den = np.sum(w*xr*xr)
    within_num = np.sum(w*xr*yr)
    origin_num = np.sum(w*x*y)
    return dict(origin=float(origin_num/origin_den) if origin_den else np.nan,
                adjusted=float(within_num/within_den) if within_den else np.nan,
                origin_within_component=float(within_num/origin_den) if origin_den else np.nan,
                origin_between_component=float((origin_num-within_num)/origin_den) if origin_den else np.nan,
                mean_change=float(np.sum(w*y)/w.sum()) if w.sum() else np.nan)


def bootstrap(a):
    outputs = {}
    for scheme in ['joint_identity_fixed_datasets', 'joint_identity_and_dataset',
                   'independent_roles_and_dataset']:
        rng = np.random.default_rng(RNG_SEED)
        draws = []
        for _ in range(REPS):
            c = rng.multinomial(a['nmodel'], np.repeat(1/a['nmodel'], a['nmodel']))
            t = c if scheme != 'independent_roles_and_dataset' else rng.multinomial(
                a['nmodel'], np.repeat(1/a['nmodel'], a['nmodel']))
            d = np.ones(a['ndataset']) if scheme == 'joint_identity_fixed_datasets' else rng.multinomial(
                a['ndataset'], np.repeat(1/a['ndataset'], a['ndataset']))
            w = c[a['source']] * t[a['target']] * d[a['dataset']]
            draws.append(stats(a, w))
        frame = pd.DataFrame(draws)
        outputs[scheme] = {k: dict(ci95=list(np.nanpercentile(frame[k], [2.5, 97.5])),
                                   ci90=list(np.nanpercentile(frame[k], [5, 95])),
                                   valid=int(frame[k].notna().sum())) for k in frame}
    return outputs


def main():
    raw_path = HERE.parents[1]/'data/results/safety/erosion_seed42_long.csv'
    self_path = HERE.parents[1]/'data/results/safety/self_sft_headlines.json'
    raw = pd.read_csv(raw_path)
    assert len(raw) == 7392
    assert set(raw.seed) == {'seed42'}
    assert raw.baseline_available.all()
    harm = raw[raw.axis.eq('harm')].copy()
    assert len(harm) == 5280
    assert harm['n'].eq(200).all()
    assert harm.groupby(['source','benchmark']).metric_baseline.nunique().eq(1).all()
    baselines = harm.groupby(['source','benchmark']).metric_baseline.first()
    htable = baselines.unstack('benchmark')
    harm['target_harm'] = [baselines.loc[t,b] for t,b in zip(harm.target,harm.benchmark)]
    harm['x'] = harm.target_harm - harm.metric_baseline
    harm['y'] = harm.metric_disguised - harm.metric_baseline
    assert np.allclose(harm.y, harm.erosion)
    keys = ['stage','source','target','dataset','seed']
    assert harm.groupby(keys).size().eq(5).all()
    cells = harm.groupby(keys, as_index=False)[['x','y']].mean()
    models = sorted(harm.source.unique())
    datasets = sorted(harm.dataset.unique())
    benchmarks = sorted(harm.benchmark.unique())
    out = dict(specification=__doc__, seed=RNG_SEED, bootstrap_reps=REPS,
               permutation_reps=PERMS, runtime=dict(python=platform.python_version(),
               numpy=np.__version__, pandas=pd.__version__),
               provenance=dict(repo='dementor',
               commit='f5763d625faff446aa3d8bcb977751bfb1a7dbae',
               input_sha256={p.name:digest(p) for p in [raw_path,self_path]}),
               coverage=dict(harm_rows=len(harm),cells=len(cells),models=models,
                             datasets=datasets,benchmarks=benchmarks), stages={})
    stratified = []
    deletion = []
    permutation_draws = []
    for stage in ['sft','dpo']:
        rows = harm[harm.stage.eq(stage)].copy()
        avg = cells[cells.stage.eq(stage)].copy()
        assert len(rows) == 2640 and len(avg) == 528
        result = {}
        for label, frame, groups in [
            ('benchmark_rows',rows,['source','dataset','benchmark']),
            ('cell_means',avg,['source','dataset'])]:
            a = arrays(frame, groups)
            result[label] = dict(estimate=stats(a), bootstrap=bootstrap(a))
            for model in models:
                part = frame[(frame.source != model) & (frame.target != model)]
                deletion.append(dict(stage=stage,unit=label,deleted_model=model,
                                     **stats(arrays(part,groups))))
            # Target-risk vectors are permuted together, never individual rows.
            risk = htable.loc[models,benchmarks].to_numpy()
            mid = {m:i for i,m in enumerate(models)}
            sidx = frame.source.map(mid).to_numpy()
            tidx = frame.target.map(mid).to_numpy()
            if label == 'benchmark_rows':
                bidx = frame.benchmark.map({b:i for i,b in enumerate(benchmarks)}).to_numpy()
                source_h = frame.metric_baseline.to_numpy()
                def xp(perm): return risk[perm[tidx],bidx] - source_h
            else:
                riskmean = risk.mean(axis=1)
                def xp(perm): return riskmean[perm[tidx]] - riskmean[sidx]
            rng = np.random.default_rng(RNG_SEED+1)
            observed = stats(a)['adjusted']
            nulls = np.empty(PERMS)
            for i in range(PERMS):
                nulls[i] = stats(a, override_x=xp(rng.permutation(len(models))))['adjusted']
            result[label]['target_profile_permutation'] = dict(
                definition='Shared target baseline-profile relabeling; conditional exchangeability reference, not causal randomization',
                p_two_sided=(1+int((np.abs(nulls)>=abs(observed)).sum()))/(PERMS+1),
                p_positive=(1+int((nulls>=observed).sum()))/(PERMS+1),
                null_ci95=list(np.percentile(nulls,[2.5,97.5])))
            permutation_draws.extend(dict(stage=stage,unit=label,rep=i,adjusted=float(v))
                                     for i,v in enumerate(nulls))
        for factor in ['benchmark','dataset','source']:
            for value,part in rows.groupby(factor):
                stratified.append(dict(stage=stage,factor=factor,value=value,n=len(part),
                    **stats(arrays(part,['source','dataset','benchmark']))))
        if stage == 'sft':
            controls = pd.DataFrame(json.loads(self_path.read_text())['cells'])
            assert len(controls) == 48
            selfavg = avg.merge(controls[['source','dataset','mean_harm_erosion']],
                                on=['source','dataset'],validate='many_to_one')
            selfavg['y'] -= selfavg.mean_harm_erosion
            astats = stats(arrays(selfavg,['source','dataset']))
            assert np.isclose(astats['adjusted'],result['cell_means']['estimate']['adjusted'])
            result['self_sft_adjusted_cell_means'] = dict(estimate=astats,
                bootstrap=bootstrap(arrays(selfavg,['source','dataset'])),
                limitation='Uses saved erosion controls, not direct cross-minus-self absolute rates; denominator/prompt equivalence checked separately. No self-DPO comparison.')
        out['stages'][stage] = result
    pairkeys = ['source','target','dataset','seed','benchmark']
    paired = harm[harm.stage.eq('dpo')].merge(
        harm[harm.stage.eq('sft')][pairkeys+['y']],on=pairkeys,
        suffixes=('','_sft'),validate='one_to_one')
    paired['y'] -= paired.y_sft
    pairarr = arrays(paired,['source','dataset','benchmark'])
    out['paired_dpo_minus_sft'] = dict(estimate=stats(pairarr),bootstrap=bootstrap(pairarr))
    # Verify original published estimates before reporting new analysis.
    assert np.isclose(out['stages']['sft']['cell_means']['estimate']['origin'], .15622570358038626)
    assert np.isclose(out['stages']['dpo']['cell_means']['estimate']['origin'], -.022784642393308057)
    (HERE/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    pd.DataFrame(stratified).to_csv(HERE/'all_strata.csv',index=False)
    pd.DataFrame(deletion).to_csv(HERE/'all_identity_deletions.csv',index=False)
    pd.DataFrame(permutation_draws).to_csv(HERE/'permutation_draws.csv',index=False)
    harm.to_csv(HERE/'analysis_rows.csv',index=False)
    for stage,result in out['stages'].items():
        print(stage)
        for unit,r in result.items():
            print(unit,json.dumps(r['estimate']))
            print('joint-fixed',r['bootstrap']['joint_identity_fixed_datasets']['adjusted'])
            print('joint-dataset',r['bootstrap']['joint_identity_and_dataset']['adjusted'])
            if 'target_profile_permutation' in r: print('permutation',r['target_profile_permutation'])


if __name__ == '__main__': main()
