"""Score already frozen RT and choice predictions in a distinct public human cohort."""

import argparse
from pathlib import Path

import numpy as np

from .io import load_config, read_rows, write_json, write_rows
from .match_rt_fit import cost, people
from .match_rt_rnn import digest


def interval(sample, seed=20261130, draws=20000):
    x=np.asarray(sample,dtype=float)
    if x.ndim!=1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected one finite observation per independent unit.")
    ci=None
    if len(x)>1:
        indices=np.random.default_rng(seed).integers(len(x),size=(draws,len(x)))
        ci=np.quantile(x[indices].mean(axis=1),(.025,.975)).tolist()
    return {"n":len(x),"mean":float(x.mean()),"sd":float(x.std(ddof=1)) if len(x)>1 else None,
            "positive":int((x>1e-10).sum()),"ci95":ci}


def score(fit_dir,replication,output):
    frozen=load_config(fit_dir/"predictions.json")
    if digest(replication)==frozen["initial_sha256"]:
        raise ValueError("Validation data must differ from the calibration file.")
    ids,human=people(replication)
    observed=cost(human)
    profiles={k:np.array(v) for k,v in frozen["profiles"].items()}
    losses,results,rows={},{},[]
    for name,pred in profiles.items():
        diff=cost(pred)
        loss=np.abs(observed-diff).mean(axis=(1,2))
        absolute_rt=np.abs(human[...,2]-pred[...,2]).mean(axis=(1,2,3))
        absolute_acc=100*np.abs(human[...,0]-pred[...,0]).mean(axis=(1,2,3))
        losses[name]=loss
        results[name]=dict(cost_ms=diff.tolist(),mean_cost_ms=float(diff.mean()),mae4=interval(loss),
                           absolute_rt_mae_ms=float(absolute_rt.mean()),accuracy_mae_pp=float(absolute_acc.mean()),
                           cohort_profile_rmse_ms=float(np.sqrt(np.mean((observed.mean(axis=0)-diff)**2))),
                           overall_rt_ms=float(pred[...,2].mean()),overall_accuracy_pct=float(100*pred[...,0].mean()))
        rows.extend(dict(person=tag,model=name,mae4_ms=l,absolute_rt_mae_ms=t,accuracy_mae_pp=a)
                    for tag,l,t,a in zip(ids,loss,absolute_rt,absolute_acc))
    comparison={}
    for base,name in (("zero","native"),("zero","neutral"),("zero","adjusted"),("zero","constant"),
                      ("constant","adjusted"),("transfer","adjusted"),("native","adjusted")):
        comparison[f"{base}_minus_{name}"]=interval(losses[base]-losses[name])
    cells=[]
    for g,gap in enumerate((1000,2200)):
        for match in (0,1):
            values=observed[:,g,match]
            h=interval(values)
            cells.append(dict(gap_ms=gap,match=match,human_mean=h["mean"],lo=h["ci95"][0],hi=h["ci95"][1],
                              **{k:cost(v)[g,match] for k,v in profiles.items()}))
    seed_effects={}
    for row in read_rows(fit_dir/"seed_cells.csv"):
        if row["model"]=="native":
            seed=row["seed"]
            r=seed_effects.setdefault(seed,np.empty((2,2,2)))
            r[(1000,2200).index(int(row["gap_ms"])),int(row["match"]),int(row["usual"])]=float(row["median_ms"])
    seed_costs=[float(np.mean(c[:,:,0]-c[:,:,1])) for c in seed_effects.values()]
    manip=read_rows(fit_dir/"interventions.csv")
    state={}
    for label in ("toward","away"):
        group=[r for r in manip if r["direction"]==label]
        state[label]={k:interval([float(r[k]) for r in group]) for k in
                      ("accuracy_gain_pp","paired_faster_ms","joint_correct","outside","deadline")}
    info=dict(initial_n=frozen["initial_n"],replication_n=len(ids),seeds=frozen["seeds"],models=results,
              paired_mae_differences_ms=comparison,conditions=cells,human_mean_cost=interval(observed.mean(axis=(1,2))),
              human_overall_rt=float(human[...,2].mean()),human_overall_accuracy_pct=float(100*human[...,0].mean()),
              native_seed_cost=interval(seed_costs),state=state,calibration=frozen["decision"],
              calibration_target=frozen["initial_accuracy_median_iqr"],offset_ms=frozen["offset_ms"],
              native_deadline_fraction=frozen["native_deadline_fraction"],
              prediction_sha256=digest(fit_dir/"predictions.json"),replication_sha256=digest(replication))
    output.mkdir(parents=True,exist_ok=True)
    write_rows(output/"participant_losses.csv",rows)
    write_rows(output/"condition_costs.csv",cells)
    write_json(output/"scorecard.json",info)
    print(f"Scored frozen predictions on {len(ids)} replication participants in {output}")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit",type=Path,required=True)
    parser.add_argument("--replication",type=Path,default=Path("data/zhou2023/match_rt/replication.csv"))
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    score(args.fit,args.replication,args.output)
