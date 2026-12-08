"""Generate the frozen follow-up figures and report numbers from seed-level tables."""

import argparse
from pathlib import Path

import numpy as np
from reportlab.pdfgen.canvas import Canvas

from .io import indexed, load_config
from .plot import Axis, HEIGHT, MUTED, OCHRE, SLATE, TEAL, WIDTH, bounds_and_ticks, legend, text


def paired_panel(axis, observations, labels, colors):
    for i, pair in enumerate(observations):
        jitter = (i - (len(observations)-1)/2) * .012
        xs = np.array([0,1]) + jitter
        axis.series(xs, pair, SLATE, width=.55, alpha=.50)
        for x, val, color in zip(xs, pair, colors):
            axis.point(x, val, color, radius=1.9, alpha=.86)
    for x, (label, color) in enumerate(zip(labels, colors)):
        axis.category(x, label)
        axis.mean_sd(x, observations[:, x], color, hollow=True)


def midpoint_figure(file, cfg, seeds, mid, pooled):
    c = Canvas(str(file), pagesize=(WIDTH, HEIGHT), invariant=True)
    c.setTitle("Interpolation at matched distances from training")
    gaps = [m for _,m,_ in cfg["midpoint_triples"]]
    spec = np.array([[np.mean([float(mid[s,str(m),k]["error"]) for k in ("lower","upper")])
                      for s in seeds] for m in gaps])
    var = np.array([[float(mid[s,str(m),"variable"]["error"]) for s in seeds] for m in gaps])
    yrange, yticks = bounds_and_ticks(np.stack((spec,var)),0,.4,.1)
    a = Axis(c,43,207,(min(gaps)-1,max(gaps)+1),yrange)
    a.frame("A","Weight of old evidence","Absolute error from ideal rule difference",yticks,
            lambda x: f"{x:.1f}")
    for arr, color, shift in ((spec,OCHRE,-.14),(var,TEAL,.14)):
        xs = np.array(gaps)+shift
        a.series(xs,arr.mean(axis=1),color)
        for x, sample in zip(xs,arr):
            a.mean_sd(x,sample,color,hollow=color==OCHRE)
    for g in gaps:
        a.category(g,str(g))
    text(c,145,28,"Withheld cue time (steps)",8.4,align="center")
    legend(c,(("Two specialists (mean)",OCHRE,121),("Variable",TEAL,0)),44,13)
    obs = 100*np.array([[float(pooled[s,k]["retro_acc"]) for k in ("specialists","variable")]
                        for s in seeds])
    yrange, yticks = bounds_and_ticks(obs,65,100,10)
    b = Axis(c,331,204,(-.3,1.3),yrange)
    b.frame("B","Accuracy on the same trials","Retrospective switch choices (%)",yticks,
            lambda x: f"{x:.0f}")
    paired_panel(b,obs,("Two specialists","Variable"),(OCHRE,TEAL))
    text(c,331,17,"Each line tracks one training seed.",8,MUTED)
    c.save()


def state_figure(file, cfg, seeds, by_gap, pooled):
    c = Canvas(str(file), pagesize=(WIDTH, HEIGHT), invariant=True)
    c.setTitle("Native decisions after moving the pre-cue population mean")
    gaps = cfg["state_gaps"]
    curves = [100*np.array([[float(by_gap[s,"fixed",str(g),k]["retro_acc"]) for s in seeds]
                             for g in gaps]) for k in ("native","mean")]
    yrange, yticks = bounds_and_ticks(np.stack(curves),55,100,10)
    a = Axis(c,43,209,(min(gaps)-1,max(gaps)+1),yrange)
    a.frame("A","Native network choices","Retrospective switch accuracy (%)",yticks,lambda x:f"{x:.0f}")
    for series,color,shift in zip(curves,(SLATE,TEAL),(-.07,.07)):
        xs = np.array(gaps)+shift
        a.series(xs,series.mean(axis=1),color)
        for x,sample in zip(xs,series):
            a.mean_sd(x,sample,color,hollow=color==SLATE)
    for g in gaps:
        a.category(g,str(g))
    text(c,146,28,"Cue time (steps); reference at 8",8.4,align="center")
    legend(c,(("Original state",SLATE,88),("Mean shifted",TEAL,0)),44,13)
    obs = np.array([[float(pooled[s,"fixed",k]["error"]) for k in ("native","mean")]
                    for s in seeds])
    yrange, yticks = bounds_and_ticks(obs,0,.8,.2)
    b = Axis(c,331,204,(-.3,1.3),yrange)
    b.frame("B","Weight of old evidence","Absolute rule-weight error at four unseen gaps",
            yticks,lambda x:f"{x:.1f}")
    paired_panel(b,obs,("Original state","Mean shifted"),(SLATE,TEAL))
    text(c,331,17,"Lower error indicates a more ideal weight.",8,MUTED)
    c.save()


def report_numbers(path, cfg, seeds, mid, summary):
    stats = summary["contrasts"]
    midgroups = summary["midpoint"]
    fixed, variable = (summary["state"][k] for k in ("fixed","variable"))
    vals = {}
    for tag,key,digits in (("Mid","midpoint_error",3),("MidAcc","midpoint_retro_pp",1),
                           ("Gain","state_mean_pp",1),("GainE","state_mean_error",3),
                           ("Extra","state_interaction_pp",1)):
        row = stats[key]
        vals[tag] = f"{row['mean']:.{digits}f}"
        ci = row["percentile95"]
        vals[tag+"CI"] = "---" if ci is None else f"[{ci[0]:.{digits}f}, {ci[1]:.{digits}f}]"
        vals[tag+"Pos"] = str(row["positive"])
    for prefix,g in (("Spec","specialists"),("Var","variable")):
        vals[prefix+"E"] = f"{midgroups[g]['error']:.3f}"
        vals[prefix+"Acc"] = f"{100*midgroups[g]['retro_acc']:.1f}"
    vals["TestN"] = f"{cfg['test_trials']:,}"
    vals["CalN"] = f"{cfg['calibration_trials']:,}"
    vals["NativeAcc"] = f"{100*fixed['native']['retro_acc']:.1f}"
    vals["MeanAcc"] = f"{100*fixed['mean']['retro_acc']:.1f}"
    vals["VarNative"] = f"{100*variable['native']['retro_acc']:.1f}"
    vals["VarMean"] = f"{100*variable['mean']['retro_acc']:.1f}"
    vals["MeanOutside"] = f"{100*fixed['mean']['outside_fraction']:.2f}"
    vals["ReverseOutside"] = f"{100*fixed['reverse']['outside_fraction']:.1f}"
    rows = []
    for left,g,right in cfg["midpoint_triples"]:
        items = [np.mean([float(mid[s,str(g),k]["error"]) for s in seeds])
                 for k in ("lower","upper","variable")]
        rows.append(f"{g} & {left}, {right} & {g-left} & " + " & ".join(f"{x:.3f}" for x in items) + r" \\")
    vals["MidRows"] = "\n" + "\n".join(rows) + "\n"
    rows = []
    for key,label in (("native","原状态"),("mean","仅换均值"),("deviation","仅换试次偏差"),
                      ("anchor","两者均换"),("reverse","反向平移"),("clipped","正向平移并限幅"),
                      ("reverse_clipped","反向平移并限幅")):
        r = fixed[key]
        rows.append(f"{label} & {100*r['pro_acc']:.1f} & {100*r['retro_acc']:.1f} & {r['error']:.3f}"
                    + r" \\")
    vals["StateRows"] = "\n" + "\n".join(rows) + "\n"
    lines = [r"% Generated by study.followup_report from archived trial summaries."]
    lines.extend(r"\newcommand{\Follow"+name+"}{"+value+"}" for name,value in vals.items())
    path.write_text("\n".join(lines)+"\n",encoding="utf8")


def build(results, output):
    cfg = load_config(results / "config.json")
    seeds = [str(s) for s in load_config(results / "training_config.json")["seeds"]]
    mid = indexed(results / "midpoint_by_seed_gap.csv", ("seed","gap","group"))
    mseed = indexed(results / "midpoint_by_seed.csv", ("seed","group"))
    state = indexed(results / "state_by_seed_gap.csv", ("seed","regime","gap","method"))
    sseed = indexed(results / "state_by_seed.csv", ("seed","regime","method"))
    figs = output / "figures"
    figs.mkdir(parents=True,exist_ok=True)
    midpoint_figure(figs / "midpoints.pdf",cfg,seeds,mid,mseed)
    state_figure(figs / "state_components.pdf",cfg,seeds,state,sseed)
    report_numbers(output / "followup-values.tex",cfg,seeds,mid,load_config(results / "summary.json"))
    print(f"Wrote midpoint and cue-state figures and report numbers to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    build(args.results,args.output)
