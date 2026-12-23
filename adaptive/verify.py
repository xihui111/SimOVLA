"""Reproduce the report's paired statistics from the supplied seven hundred rows.
Python 3.10+ and NumPy. This does not load or run the policy.
"""
from pathlib import Path
import csv
import json
from math import comb, isclose
import numpy as np

BASE = Path(__file__).resolve().parent
DATA = BASE / 'evidence'
SEEDS = (62117, 63117, 64117)
ALL = 'ABDTG'
def arms(seed):
    return 'ABTG' if seed == SEEDS[0] else ALL
def read(path):
    return json.loads(path.read_text(encoding='utf8'))
def verify_table(path, rows):
    with path.open(encoding="utf-8-sig", newline="") as f:
        expected = list(csv.DictReader(f))
    assert len(rows) == len(expected), path
    for actual, reference in zip(rows, expected, strict=True):
        assert actual.keys() == reference.keys(), path
        for field, value in actual.items():
            if isinstance(value, (float, np.floating)):
                assert isclose(float(reference[field]), value, abs_tol=1e-8), (path, field)
            else:
                assert str(value) == reference[field], (path, field)

def exact(w,l):
    n = w+l
    return min(1., 2*sum(comb(n,j) for j in range(min(w,l)+1))/2**n)

def compute():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled (no -O)")
    with (BASE/'episodes.csv').open(encoding='utf-8-sig',newline='') as f:
        rows = list(csv.DictReader(f))
    by = {(int(r['seed']),int(r['scene']),r['arm']):r for r in rows}
    assert len(by) == len(rows) == 700
    assert set(by)=={(s,i,k) for s in SEEDS for k in arms(s) for i in range(50)}
    def val(s,i,k,name='success'):
        return int(by[s,i,k][name])
    def diff(s,x,y):
        return np.array([val(s,i,x)-val(s,i,y) for i in range(50)])
    assert sum(int(r['steps']) for r in rows)==118409
    assert sum(int(r['calls']) for r in rows)==11151
    summary,paired,merged=[],[],[]
    for s in SEEDS:
        p=DATA/str(s)
        audit=read(p/'summary.json')
        assert read(p/'baseline-check.json')['passed']
        with (p/'paired.csv').open(encoding='utf-8-sig',newline='') as f:
            reference=list(csv.DictReader(f))
        assert sorted(int(r['index']) for r in reference)==list(range(50))
        for r in reference:
            i=int(r['index'])
            for k in arms(s):
                assert str(bool(val(s,i,k)))==r[k+'_success']
                assert val(s,i,k,'calls')==int(r[k+'_calls'])
                assert val(s,i,k,'steps')==int(r[k+'_steps'])
                assert abs(float(by[s,i,k]['wall_s'])-float(r[k+'_wall_s']))<=.000501
            assert val(s,i,'G','interruptions')==int(r['G_interruptions'])
        for name,ref in audit['pairs'].items():
            x,y=name.split('_vs_')
            d=diff(s,x,y)
            w,l=int(sum(d>0)),int(sum(d<0))
            assert np.where(d>0)[0].tolist()==ref['rescued']
            assert np.where(d<0)[0].tolist()==ref['regressed']
            assert isclose(exact(w,l),ref['exact_mcnemar_p'])
            joint=sum(val(s,i,x)*val(s,i,y) for i in range(50))
            paired.append(dict(seed=s,comparison=name,rescued=w,regressed=l,both_success=joint,
                             both_failure=50-w-l-joint,delta_pp=2*(w-l),exact_p=exact(w,l)))
    combined=read(DATA/'combined.json')
    sample=np.random.default_rng(42671).integers(0,50,size=(20000,50))
    for name,ref in combined['pairs'].items():
        x,y=name.split('_vs_')
        d=np.array([diff(s,x,y) for s in SEEDS[1:]])
        means=d.mean(axis=0)
        interval=np.percentile(100*means[sample].mean(axis=1),[2.5,97.5]) if np.ptp(means)>0 else None
        assert isclose(ref['delta_pp'],100*means.mean())
        assert (interval is None and ref['scene_bootstrap_95_pp'] is None) or np.allclose(interval,ref['scene_bootstrap_95_pp'])
        counts=[int(sum(means>0)),int(sum(means==0)),int(sum(means<0))]
        assert counts==[ref[k+'_scenes'] for k in ['positive','tied','negative']]
        merged.append(dict(comparison=name,rescued=int((d>0).sum()),regressed=int((d<0).sum()),
                           delta_pp=round(100*means.mean(),2),lower_pp=round(interval[0],2) if interval is not None else '',
                           upper_pp=round(interval[1],2) if interval is not None else '',
                           positive=counts[0],tied=counts[1],negative=counts[2]))
    for batch in [(s,) for s in SEEDS]+[SEEDS[1:]]:
        for k in arms(batch[0]):
            rs=[by[s,i,k] for s in batch for i in range(50)]
            def total(key):
                return sum(int(r[key]) for r in rs)
            w,steps,calls=total('success'),total('steps'),total('calls')
            if len(batch)==2:
                assert w==combined['arms'][k]['successes'] and calls==combined['arms'][k]['calls']
            summary.append(dict(batch=str(batch[0]) if len(batch)==1 else 'Day4',arm=k,
                n=len(rs),successes=w,success_pct=round(100*w/len(rs),3),steps=steps,calls=calls,
                calls_per_ep=round(calls/len(rs),3),calls_per_100_steps=round(100*calls/steps,4),
                inference_s=round(sum(float(r['inference_s']) for r in rs),4),
                mean_wall_s=round(sum(float(r['wall_s']) for r in rs)/len(rs),4),
                extended=total('extended'),interruptions=total('interruptions'),
                width_events=total('width_events'),descent_events=total('descent_events')))
    stability=[]
    for k in ALL:
        seeds=[s for s in SEEDS if k in arms(s)]
        y=np.array([[val(s,i,k) for i in range(50)] for s in seeds])
        rates=100*y.mean(axis=1)
        stability.append(dict(arm=k,n_seeds=len(seeds),n_episodes=y.size,successes=y.sum(),
                           mean_pct=round(rates.mean(),4),sample_sd_pp=round(rates.std(ddof=1),4),
                           all_evaluated_seeds_success=int(y.all(axis=0).sum())))
    assert sum(by[s,i,'G']['action_sha256']!=by[s,i,'T']['action_sha256'] for i in range(50) for s in SEEDS[1:])==82
    verify_table(BASE/'efficiency.csv',summary)
    verify_table(BASE/'paired_tests.csv',paired)
    verify_table(BASE/'contrasts.csv',merged)
    verify_table(BASE/'stability.csv',stability)
    print('PASS: 700 episodes, 3 seeds, 50 scenes, 18 paired tests and 6 scene contrasts.')
    for r in merged:
        print(r['comparison'],r['delta_pp'],(r['lower_pp'],r['upper_pp']))
if __name__=='__main__':
    compute()
