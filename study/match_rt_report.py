"""Draw delayed-match first-passage and validation figures from frozen model outputs."""

import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from reportlab.pdfgen.canvas import Canvas

from .io import load_config, read_rows
from .match_rt_fit import first_passage
from .match_rt_rnn import digest
from .match_rt_sensitivity import run as run_sensitivity
from .plot import Axis, GRID, HEIGHT, INDIGO, INK, MUTED, OCHRE, SLATE, TEAL, WIDTH, legend, text


def error_bar(axis, x, row, color):
    ci = row.get("ci95")
    if ci is not None:
        cx, y0 = axis.xy(x,ci[0])
        _, y1 = axis.xy(x,ci[1])
        c = axis.canvas
        c.setStrokeColor(color)
        c.setLineWidth(1.15)
        c.line(cx,y0,cx,y1)
        for y in (y0,y1):
            c.line(cx-3,y,cx+3,y)
    axis.point(x,row["mean"],color,radius=3.1)


def decision_figure(path, result, network):
    c=Canvas(str(path),pagesize=(WIDTH,HEIGHT),invariant=True)
    c.setTitle("First passages of RNN evidence and human reaction-time contrasts")
    cfg=load_config(network/"config.json")
    fit=result["calibration"]
    seed=cfg["seeds"][0]
    with np.load(network/"runs"/str(seed)/"test.npz",allow_pickle=False) as z:
        # Both traces use the first held-out trial at the short delay in the first mapping.
        evidence=z["native"][0,0,0,:,0,:]+fit["sigma"]*z["decision_noise"][0,:,0,:]
    paths=np.cumsum(evidence,axis=1)
    choice,rt,capped=first_passage(paths,fit["bound"],cfg["dt_ms"])
    xmax=max(200,100*math.ceil(rt.max()/100))
    bound=fit["bound"]
    a=Axis(c,45,205,(0,xmax),(-1.2*bound,1.2*bound))
    a.frame("A","From evidence to a button choice","Accumulated evidence",[-bound,0,bound],lambda v:f"{v:g}")
    for b in (-bound,bound):
        a.series((0,xmax),(b,b),SLATE,.8,dashed=True)
    for k,color in enumerate((OCHRE,TEAL)):
        t=np.arange(1,len(paths[k])+1)*cfg["dt_ms"]
        keep=t<rt[k]
        end=paths[k,-1] if capped[k] else (bound if choice[k] else -bound)
        a.series(np.r_[0,t[keep],rt[k]],np.r_[0.,paths[k,keep],end],color,width=1.6)
        a.point(rt[k],end,color,radius=3)
    for tick in (0,xmax//2,xmax):
        a.category(tick,str(tick))
    text(c,147,28,"Accumulation time from probe (ms)",8.3,MUTED,align="center")
    legend(c,(("Different probe",OCHRE,99),("Same probe",TEAL,0)),49,13)
    rows=result["conditions"]
    lo=min([-10]+[v for r in rows for v in (r["lo"],r["native"])])
    hi=max([10]+[v for r in rows for v in (r["hi"],r["native"])])
    step=max(10,math.ceil((hi-lo)/5/10)*10)
    low=math.floor(lo/step)*step
    high=math.ceil(hi/step)*step
    b=Axis(c,326,212,(-.45,3.45),(low,high))
    b.frame("B","Unusual-time cost in four conditions","Rare minus usual correct RT (ms)",
            range(low,high+1,step),str)
    for i,row in enumerate(rows):
        error_bar(b,i-.10,dict(mean=row["human_mean"],ci95=[row["lo"],row["hi"]]),TEAL)
        b.point(i+.10,row["native"],INDIGO,radius=3.3,hollow=True)
        b.category(i,f"{row['gap_ms']/1000:.1f} s\n"+("Same" if row["match"] else "Diff."))
    legend(c,(("Human replication",TEAL,110),("Native RNN",INDIGO,0)),324,13)
    c.save()


def diagnostics_figure(path,result,fit_dir):
    c=Canvas(str(path),pagesize=(WIDTH,HEIGHT),invariant=True)
    c.setTitle("Held-out prediction and signed pre-probe state interventions")
    comparisons=result["paired_mae_differences_ms"]
    ordered=(("zero_minus_native","Zero vs.\nnative"),("constant_minus_adjusted","Constant vs.\naugmented"),
             ("zero_minus_adjusted","Zero vs.\naugmented"))
    values=[q for key,_ in ordered for q in comparisons[key]["ci95"]]
    lo=2*math.floor(min(-2,min(values))/2)
    hi=2*math.ceil(max(2,max(values))/2)
    step=max(2,2*math.ceil((hi-lo)/12))
    a=Axis(c,45,205,(-.45,2.45),(lo,hi))
    a.frame("A","Paired prediction error","First minus second model MAE (ms)",
            range(lo,hi+1,step),str)
    for i,(key,label) in enumerate(ordered):
        error_bar(a,i,comparisons[key],(TEAL,INDIGO,OCHRE)[i])
        a.category(i,label)
    text(c,44,15,"Positive values favor the second model.",8.1,MUTED)
    raw=read_rows(fit_dir/"interventions.csv")
    seeds=sorted({r["seed"] for r in raw}, key=int)
    by={(r["seed"],r["direction"]):float(r["paired_faster_ms"]) for r in raw}
    limits=list(by.values())
    for name in ("toward","away"):
        ci=result["state"][name]["paired_faster_ms"]["ci95"]
        if ci:
            limits.extend(ci)
    step=max(5,5*math.ceil((max(limits)-min(limits))/30))
    lo=step*math.floor(min(-1,min(limits))/step)
    hi=step*math.ceil(max(1,max(limits))/step)
    b=Axis(c,326,212,(-.4,1.4),(lo,hi))
    b.frame("B","Signed shifts of the pre-probe state","Native minus shifted RT (ms)",
            range(lo,hi+1,step),str)
    for s,jitter in zip(seeds,np.linspace(-.045,.045,len(seeds))):
        xs=(jitter,1+jitter)
        ys=(by[s,"toward"],by[s,"away"])
        b.series(xs,ys,SLATE,.65,alpha=.55)
        for x,y in zip(xs,ys):
            b.point(x,y,SLATE,radius=1.8,alpha=.7)
    for i,(key,label,color) in enumerate((("toward","Toward usual",TEAL),("away","Away",OCHRE))):
        error_bar(b,i,result["state"][key]["paired_faster_ms"],color)
        b.category(i,label)
    text(c,326,20,"Each line follows one training seed.",8.1,MUTED)
    c.save()


def write_values(path, s, sensitivities):
    vals={}
    def fmt(label,row,n=1):
        vals[label]=f"{row['mean']:.{n}f}"
        ci=row["ci95"]
        vals[label+"CI"]="---" if ci is None else f"[{ci[0]:.{n}f}, {ci[1]:.{n}f}]"
    vals.update(Init=str(s["initial_n"]),Rep=str(s["replication_n"]),Nets=str(len(s["seeds"])),
                Bound=f"{s['calibration']['bound']:g}",Noise=f"{s['calibration']['sigma']:g}",
                Tzero=f"{s['calibration']['nondecision_ms']:.1f}",Offset=f"{s['offset_ms']:.1f}",
                Deadline=f"{100*s['native_deadline_fraction']:.2f}",
                HAcc=f"{s['human_overall_accuracy_pct']:.2f}",HRT=f"{s['human_overall_rt']:.1f}",
                NativeAcc=f"{s['models']['native']['overall_accuracy_pct']:.2f}",
                NativeRT=f"{s['models']['native']['overall_rt_ms']:.1f}",
                Alone=f"{s['models']['constant']['mean_cost_ms']:.1f}")
    fmt("Human",s["human_mean_cost"],1)
    fmt("Native",s["native_seed_cost"],1)
    fmt("Gain",s["paired_mae_differences_ms"]["zero_minus_native"],2)
    fmt("VsConstant",s["paired_mae_differences_ms"]["constant_minus_adjusted"],2)
    fmt("Crossed",sensitivities["crossed_mae_gain_ms"],2)
    fmt("ClippedToward",sensitivities["clipped_state"]["toward"]["paired_faster_ms"],1)
    fmt("ClippedAway",sensitivities["clipped_state"]["away"]["paired_faster_ms"],1)
    for key,tag in (("toward","Toward"),("away","Away")):
        fmt(tag,s["state"][key]["paired_faster_ms"],1)
        fmt(tag+"Acc",s["state"][key]["accuracy_gain_pp"],2)
        vals[tag+"Joint"]=f"{100*s['state'][key]['joint_correct']['mean']:.1f}"
        vals[tag+"Outside"]=f"{100*s['state'][key]['outside']['mean']:.2f}"
    vals["Models"]="\n"+"\n".join(
        f"{label} & {s['models'][key]['mean_cost_ms']:.1f} & {s['models'][key]['mae4']['mean']:.2f} & "
        f"{s['models'][key]['cohort_profile_rmse_ms']:.1f}" + r" \\"
        for key,label in (("zero","时机差设为零"),("neutral","50/50 网络"),("native","80/20 原生网络"),
                          ("constant","初始组一个共同代价"),("transfer","初始组四格直接外推"),
                          ("adjusted","80/20 网络加共同时间差")))+"\n"
    lines=["% Generated from frozen delayed-match predictions and participant scores."]
    lines.extend(r"\newcommand{\Match"+k+"}{"+v+"}" for k,v in vals.items())
    path.write_text("\n".join(lines)+"\n",encoding="utf8")


def build(validation,network,fit,output,replication):
    result=load_config(validation/"scorecard.json")
    checks=validation/"sensitivity.json"
    if checks.exists():
        sensitivities=load_config(checks)
    else:
        if digest(replication)!=result["replication_sha256"]:
            raise ValueError("Supply the replication data used for this scorecard.")
        with TemporaryDirectory(prefix="match-report-checks-") as temp:
            sensitivities=run_sensitivity(network,fit,replication,Path(temp))
    figures=output/"figures"
    figures.mkdir(parents=True,exist_ok=True)
    decision_figure(figures/"match_rt_prediction.pdf",result,network)
    diagnostics_figure(figures/"match_rt_validation.pdf",result,fit)
    write_values(output/"match-rt-values.tex",result,sensitivities)
    print(f"Wrote delayed-match figures and LaTeX values to {output}")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation",type=Path,required=True)
    parser.add_argument("--network",type=Path)
    parser.add_argument("--fit",type=Path)
    parser.add_argument("--replication",type=Path,default=Path("data/zhou2023/match_rt/replication.csv"))
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    root=args.validation.parent
    build(args.validation,args.network or root/"match_rt_network",args.fit or root/"match_rt_fit",args.output,args.replication)
