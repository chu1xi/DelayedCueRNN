"""Calibrate the first-passage rule in the initial cohort and freeze all predictions."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .io import load_config, read_rows, write_json, write_rows
from .match_rt_rnn import digest

MEASURES = ("accuracy","q25_ms","median_ms","q75_ms","deadline")


def people(path):
    rows = read_rows(path)
    ids = sorted({r["person"] for r in rows})
    index = {name:i for i,name in enumerate(ids)}
    data = np.full((len(ids),2,2,2,4), np.nan)
    for r in rows:
        n, correct = int(r["n"]), int(r["correct"])
        cell = data[index[r["person"]], (1000,2200).index(int(r["gap_ms"])),int(r["match"]),int(r["usual"])]
        if n<=0 or not 0<correct<=n or np.isfinite(cell).any():
            raise ValueError("Missing, empty or duplicated participant cell.")
        cell[:] = (correct/n, float(r["q25_ms"]),float(r["median_ms"]),float(r["q75_ms"]))
    if not np.all(np.isfinite(data)) or np.any(np.diff(data[...,1:],axis=-1)<0):
        raise ValueError("Incomplete or nonmonotonic participant summaries.")
    return ids,data


def first_passage(path, bound, dt):
    """First signed threshold crossing. Linear interpolation retains the pre-crossing sign."""
    reached = np.abs(path) >= bound
    hit = reached.any(axis=-1)
    k = np.where(hit, reached.argmax(axis=-1), path.shape[-1]-1)
    now = np.take_along_axis(path,k[..., None],axis=-1)[...,0]
    prev = np.take_along_axis(path,np.maximum(k-1,0)[...,None],axis=-1)[...,0]
    prev = np.where(k==0,0,prev)
    choice = now >= 0
    fraction = np.ones_like(now)
    np.divide(np.where(choice,bound,-bound)-prev,now-prev,out=fraction,where=hit)
    time = np.where(hit,(k+fraction)*dt,path.shape[-1]*dt)
    return choice, time, ~hit


def sample_stats(choice, rt, deadline, match):
    correct = choice == match
    values = np.where(correct,rt,np.nan)
    if np.any(~correct.any(axis=-1)):
        raise ValueError("A simulated condition has no correct responses.")
    quantiles = np.moveaxis(np.nanquantile(values,(.25,.5,.75),axis=-1),0,-1)
    return np.concatenate([correct.mean(axis=-1)[...,None],quantiles,deadline.mean(axis=-1)[...,None]],axis=-1)


def balanced_cells(physical, control=False):
    # Input ends in [network, gap, cue, match, statistic]; optional leading seed dimension.
    shape = (*physical.shape[:-5],2,2,2,physical.shape[-1])
    summary = np.empty(shape)
    for g in (0,1):
        for usual in (0,1):
            members = []
            for mapping in (0,1):
                cue = mapping if (g==0) == bool(usual) else 1-mapping
                members.append(physical[...,2 if control else mapping,g,cue,:,:])
            summary[...,g,:,usual,:] = np.mean(members,axis=0)
    return summary


def cost(profile):
    # The three condition dimensions immediately precede the measure axis.
    return profile[...,0,2]-profile[...,1,2]


def grand(profile):
    return np.array([profile[...,0].mean(),profile[...,2].mean(),(profile[...,3]-profile[...,1]).mean()])


def fit_boundary(model_dir, human, cfg):
    drives, noises = [], []
    for seed in cfg["seeds"]:
        with np.load(model_dir/"runs"/str(seed)/"cal.npz",allow_pickle=False) as z:
            drives.append(np.cumsum(z["native"][:2],axis=-1))
            noises.append(np.cumsum(z["decision_noise"],axis=-1))
    drift = np.stack(drives)
    noise = np.stack(noises)[:,None,None]
    targets = np.array([0,1]).reshape(1,1,1,1,2,1)
    observed = grand(human)
    grid = []
    for sigma in cfg["noises"]:
        path = drift + sigma * noise
        for bound in cfg["bounds"]:
            choice, rt, deadline = first_passage(path,bound,cfg["dt_ms"])
            physical = sample_stats(choice,rt,deadline,targets)
            predicted = grand(balanced_cells(physical))
            nondecision = float(np.clip(observed[1]-predicted[1],0,600))
            predicted[1] += nondecision
            loss = np.sum(((predicted-observed)/[.02,35,35])**2)
            grid.append(dict(bound=bound,sigma=sigma,nondecision_ms=nondecision,loss=float(loss),
                             accuracy=predicted[0],median_ms=predicted[1],iqr_ms=predicted[2]))
    return min(grid,key=lambda row:row["loss"]),grid


def evaluate(model_dir, cfg, params):
    native, control, interventions = [],[],[]
    bound, sigma, nondecision = (params[k] for k in ("bound","sigma","nondecision_ms"))
    for seed in cfg["seeds"]:
        with np.load(model_dir/"runs"/str(seed)/"test.npz",allow_pickle=False) as z:
            noise = z["decision_noise"]
            path = np.cumsum(z["native"]+sigma*noise[None,None],axis=-1)
            choice, rt, deadline = first_passage(path,bound,cfg["dt_ms"])
            rt += nondecision
            physical = sample_stats(choice,rt,deadline,np.array([0,1]).reshape(1,1,1,2,1))
            native.append(balanced_cells(physical))
            control.append(balanced_cells(physical,control=True))
            edits = z["edits"]
            outside = z["outside"]
            for j,label in enumerate(("toward","away")):
                changes = []
                for m in (0,1):
                    for g in (0,1):
                        cue = 1-m if g==0 else m
                        for match in (0,1):
                            p = np.cumsum(edits[j,m,g,match]+sigma*noise[cue,match],axis=-1)
                            moved, t, capped = first_passage(p,bound,cfg["dt_ms"])
                            c0,c1 = choice[m,g,cue,match]==match, moved==match
                            both=c0 & c1
                            if not both.any():
                                raise ValueError("No jointly correct trials for the intervention.")
                            delta = (rt[m,g,cue,match]-(t+nondecision))[both].mean()
                            changes.append([100*(c1.mean()-c0.mean()), delta, both.mean(),
                                            outside[j,m,g,match],capped.mean()])
                row = dict(seed=seed, direction=label)
                row.update(zip(("accuracy_gain_pp","paired_faster_ms","joint_correct","outside","deadline"),
                               np.mean(changes,axis=0)))
                interventions.append(row)
    return np.stack(native),np.stack(control),interventions


def adjusted(profile, offset):
    out = profile.copy()
    out[:,:,:,1:4] += np.array([.5,-.5])[None,None,:,None]*offset
    return out


def profile_rows(profiles):
    rows = []
    for name, prof in profiles.items():
        for g, gap in enumerate((1000,2200)):
            for match in (0,1):
                for usual in (0,1):
                    row=dict(model=name,gap_ms=gap,match=match,usual=usual)
                    row.update(zip(MEASURES[:prof.shape[-1]],prof[g,match,usual]))
                    rows.append(row)
    return rows


def fit(model_dir, initial_path, output):
    if output.exists():
        raise FileExistsError(f"Choose a new fit directory: {output}")
    ids, first = people(initial_path)
    group = first.mean(axis=0)
    cfg = load_config(model_dir/"config.json")
    selected, grid = fit_boundary(model_dir,first,cfg)
    native, control, interventions = evaluate(model_dir,cfg,selected)
    learned = native.mean(axis=0)
    baseline = np.repeat(group.mean(axis=2,keepdims=True),2,axis=2)
    flat_cost = float(cost(group).mean())
    offset = float(flat_cost-cost(learned).mean())
    models = dict(native=learned[...,:4], neutral=control.mean(axis=0)[...,:4], zero=baseline,
                  constant=adjusted(baseline,flat_cost), transfer=group,
                  adjusted=adjusted(learned,offset)[...,:4])
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=output.parent,prefix=".rt-fit-") as temp:
        stage=Path(temp)/"fit"
        stage.mkdir()
        write_rows(stage/"grid.csv",grid)
        write_rows(stage/"cells.csv",profile_rows(models))
        products = {"initial_sha256":digest(initial_path),"config_sha256":digest(model_dir/"config.json"),
                    "protocol_sha256":digest(model_dir/"protocol.md"),"initial_n":len(ids),"decision":selected,
                    "initial_accuracy_median_iqr":grand(first).tolist(),"constant_ms":flat_cost,"offset_ms":offset,
                    "native_deadline_fraction":float(learned[...,4].mean()),"seeds":cfg["seeds"],
                    "model_test_sha256":{str(s):digest(model_dir/"runs"/str(s)/"test.npz") for s in cfg["seeds"]},
                    "cell_order":["gap: 1000, 2200","match: different, same","usual: rare, common"],
                    "measure_order":list(MEASURES[:4]),"profiles":{k:v.tolist() for k,v in models.items()}}
        write_json(stage/"predictions.json",products)
        write_rows(stage/"interventions.csv",interventions)
        seed_rows = []
        for seed,n,c in zip(cfg["seeds"],native,control):
            seed_rows.extend(dict(seed=seed,**row) for row in profile_rows({"native":n,"neutral":c}))
        write_rows(stage/"seed_cells.csv",seed_rows)
        stage.rename(output)
    print(f"Locked six sets of predictions from {len(ids)} initial participants in {output}")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--initial",type=Path,default=Path("data/zhou2023/match_rt/initial.csv"))
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    fit(args.model,args.initial,args.output)
