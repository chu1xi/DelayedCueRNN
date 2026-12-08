"""Verify decision indexing, masked training gradients, archived exposures and held-out scores."""

import argparse
from pathlib import Path

import numpy as np

from .io import load_config
from .match_rt_fit import cost, first_passage, people
from .match_rt_rnn import digest, network, sensory, train_batch


def verify_crossings():
    paths=np.array([[.3,1.3,3.],[.4,-1.4,-2.],[.1,.2,-.3],[1.,.9,.7]],dtype=np.float64)
    choice,time,cap=first_passage(paths,1.,50.)
    np.testing.assert_array_equal(choice,[True,False,False,True])
    np.testing.assert_allclose(time,[85.,50*(1+1.4/1.8),150.,50.])
    np.testing.assert_array_equal(cap,[False,False,True,False])


def verify_gradients(cfg):
    class Collector:
        def update(self, grads):
            self.values=grads
            return 0.0
    rng=np.random.default_rng(720)
    n=12
    length=cfg["stim_steps"]
    post=cfg["post_train"]
    cue,match=rng.integers(0,2,(2,n))
    sample,probe,target=sensory(rng,cue,match,cfg)
    gaps=np.resize(np.asarray(cfg["gaps"]),n)
    net=network(cfg,217)
    stored=Collector()
    train_batch(net,stored,cfg,sample,probe,target,gaps)
    expected={k:np.zeros_like(v) for k,v in net.params.items()}
    for gap in cfg["gaps"]:
        mask=gaps==gap
        onset=length+gap
        x=np.zeros((onset+post,mask.sum(),3),dtype=np.float32)
        x[:length]=sample[:,mask]
        x[onset:onset+length]=probe[:,mask]
        y,h,a=net.forward(x)
        dy=np.empty_like(y)
        dy[:onset]=2*cfg["wait_loss"]*y[:onset]/(n*onset)
        dy[onset:]=2*(y[onset:]-target[mask])/(n*post)
        for k,v in net.backward(x,h,a,dy).items():
            expected[k]+=v
    for k,v in expected.items():
        np.testing.assert_allclose(v,stored.values[k],rtol=2e-5,atol=3e-6)


def verify(root,fit,validation,human):
    cfg=load_config(root/"config.json")
    experiment=load_config(root/"run.json")
    pred=load_config(fit/"predictions.json")
    scored=load_config(validation/"scorecard.json")
    assert digest(root/"protocol.md") == pred["protocol_sha256"] == experiment["protocol_sha256"]
    assert digest(root/"config.json") == pred["config_sha256"] == experiment["config_sha256"]
    assert digest(human/"initial.csv") == pred["initial_sha256"]
    assert digest(human/"replication.csv") == scored["replication_sha256"]
    assert digest(fit/"predictions.json") == scored["prediction_sha256"]
    verify_crossings()
    verify_gradients(cfg)
    budget=(cfg["updates"]-cfg["warmup"])*cfg["batch"]//4
    for seed in cfg["seeds"]:
        folder=root/"runs"/str(seed)
        assert digest(folder/"test.npz")==pred["model_test_sha256"][str(seed)]
        with np.load(folder/"training.npz",allow_pickle=False) as meta:
            counts=meta["exposure"]
        for m in range(3):
            for cue in (0,1):
                for g in (0,1):
                    fraction=.5 if m==2 else (.8 if (cue==m)==(g==0) else .2)
                    np.testing.assert_array_equal(counts[m,cue,:,g],[round(budget*fraction)]*2)
    _,h=people(human/"replication.csv")
    actual=h[...,0,2]-h[...,1,2]
    native=np.asarray(pred["profiles"]["native"])
    np.testing.assert_allclose(cost(np.asarray(pred["profiles"]["neutral"])),0.,atol=1e-10)
    expected=np.mean(np.abs(actual)-np.abs(actual-cost(native)))
    np.testing.assert_allclose(scored["paired_mae_differences_ms"]["zero_minus_native"]["mean"],expected)
    print(f"Verified signed crossings, padded gradients, exposures for {len(cfg['seeds'])} seeds and the locked held-out score.")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--network",type=Path,default=Path("results/match_rt_network"))
    parser.add_argument("--fit",type=Path,default=Path("results/match_rt_fit"))
    parser.add_argument("--validation",type=Path,default=Path("results/match_rt_validation"))
    parser.add_argument("--human",type=Path,default=Path("data/zhou2023/match_rt"))
    a=parser.parse_args()
    verify(a.network,a.fit,a.validation,a.human)
