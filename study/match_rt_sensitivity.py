"""Replay clipped pre-probe edits and bootstrap both participants and trained seeds."""

import argparse
from pathlib import Path

import numpy as np

from .io import load_config, read_rows, rng_stream, write_json, write_rows
from .match_rt_fit import cost, first_passage, people
from .match_rt_rnn import network, post_drive, pre_state, sensory
from .match_rt_score import interval


def clipped_seed(folder, cfg, seed, params):
    n=cfg["test_trials"]
    rng=rng_stream(seed,76)
    models=[network(cfg,seed) for _ in range(2)]
    with np.load(folder/"weights.npz",allow_pickle=False) as weights:
        for m,model in enumerate(models):
            for key,v in model.params.items():
                v[:] = weights[f"net{m}_{key}"]
    with np.load(folder/"training.npz",allow_pickle=False) as data:
        means=data["means"]
    with np.load(folder/"test.npz",allow_pickle=False) as data:
        native, edits, noise = (data[k] for k in ("native","edits","decision_noise"))
    stats=[[],[]]
    def outcome(drive,eps):
        path=np.cumsum(drive+params["sigma"]*eps,axis=-1)
        return first_passage(path,params["bound"],cfg["dt_ms"])[:2]
    for cue in (0,1):
        for match in (0,1):
            sample,probe,_=sensory(rng,np.full(n,cue),np.full(n,match),cfg)
            for g,gap in enumerate(cfg["gaps"]):
                m=1-cue if g==0 else cue
                model=models[m]
                state=pre_state(model,sample,gap)
                drive=post_drive(model,probe,state,cfg["post_test"])
                np.testing.assert_allclose(drive,native[m,g,cue,match],atol=2e-5,rtol=1e-5)
                eps=noise[cue,match]
                choice,rt=outcome(drive,eps)
                shift=means[m,cue,1-g]-means[m,cue,g]
                for j,sign in enumerate((1,-1)):
                    moved=state+sign*shift
                    replay=post_drive(model,probe,moved,cfg["post_test"])
                    np.testing.assert_allclose(replay,edits[j,m,g,match],atol=2e-5,rtol=1e-5)
                    bounded=post_drive(model,probe,np.clip(moved,-1,1),cfg["post_test"])
                    edited,time=outcome(bounded,eps)
                    c0,c1=choice==match,edited==match
                    both=c0&c1
                    stats[j].append((100*(c1.mean()-c0.mean()),(rt-time)[both].mean(),both.mean()))
    rows=[]
    for label,group in zip(("toward","away"),stats):
        gain,faster,joint=np.mean(group,axis=0)
        rows.append(dict(seed=seed,direction=label,accuracy_gain_pp=gain,
                         paired_faster_ms=faster,joint_correct=joint))
    return rows


def crossed_bootstrap(fit,replication,cfg):
    _,human=people(replication)
    actual=cost(human)
    seeds=cfg["seeds"]
    data=np.full((len(seeds),2,2,2),np.nan)
    for row in read_rows(fit/"seed_cells.csv"):
        if row["model"]=="native":
            g=(1000,2200).index(int(row["gap_ms"]))
            data[seeds.index(int(row["seed"])),g,int(row["match"]),int(row["usual"])]=float(row["median_ms"])
    if not np.isfinite(data).all():
        raise ValueError("Missing seed-level condition.")
    model=data[...,0]-data[...,1]
    rng=np.random.default_rng(cfg["bootstrap_seed"])
    gain=[]
    # Batch the two-way draw to keep memory independent of the total draw count.
    for start in range(0,cfg["bootstrap_draws"],250):
        n=min(250,cfg["bootstrap_draws"]-start)
        subject=rng.integers(len(actual),size=(n,len(actual)))
        seed_idx=rng.integers(len(model),size=(n,len(model)))
        a=actual[subject]
        pred=model[seed_idx].mean(axis=1)[:,None]
        gain.extend((np.abs(a)-np.abs(a-pred)).mean(axis=(1,2,3)))
    point=float((np.abs(actual)-np.abs(actual-model.mean(axis=0))).mean())
    return dict(mean=point,ci95=np.quantile(gain,(.025,.975)).tolist(),
                people=len(actual),seeds=len(model),draws=len(gain))


def run(network_dir,fit,replication,output):
    cfg=load_config(network_dir/"config.json")
    params=load_config(fit/"predictions.json")["decision"]
    rows=[]
    for seed in cfg["seeds"]:
        rows.extend(clipped_seed(network_dir/"runs"/str(seed),cfg,seed,params))
    state={k:{metric:interval([float(r[metric]) for r in rows if r["direction"]==k])
              for metric in ("accuracy_gain_pp","paired_faster_ms","joint_correct")} for k in ("toward","away")}
    out=dict(clipped_state=state,crossed_mae_gain_ms=crossed_bootstrap(fit,replication,cfg))
    output.mkdir(parents=True,exist_ok=True)
    write_rows(output/"clipped_by_seed.csv",rows)
    write_json(output/"sensitivity.json",out)
    print(f"Verified native and edited drives and wrote sensitivity checks to {output}")
    return out


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--network",type=Path,required=True)
    parser.add_argument("--fit",type=Path,required=True)
    parser.add_argument("--replication",type=Path,default=Path("data/zhou2023/match_rt/replication.csv"))
    parser.add_argument("--output",type=Path,required=True)
    a=parser.parse_args()
    run(a.network,a.fit,a.replication,a.output)
