"""Train new seed families and repeat the signed direction test with the original readout."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from .directions import ROOT, run as run_directions
from .io import load_config, write_json
from .match_rt_rnn import digest, save_trained_seed


def run(donor, fit, seeds_file, config, plan, replication_plan, output, quick=False):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    original = load_config(donor / "config.json")
    seeds = load_config(seeds_file)["seeds"]
    if len(set(seeds)) != len(seeds) or set(seeds) & set(original["seeds"]) or not seeds:
        raise ValueError("Replication seeds must be unique and absent from the original cohort.")
    if quick:
        seeds = seeds[:1]
    cfg = dict(original, seeds=seeds)
    output.parent.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    with TemporaryDirectory(prefix=".direction-replication-", dir=output.parent) as tmp:
        stage = Path(tmp) / "replication"
        nets = stage / "network"
        (nets / "runs").mkdir(parents=True)
        write_json(nets / "config.json", cfg)
        (nets / "protocol.md").write_bytes((donor / "protocol.md").read_bytes())
        (stage / "protocol.md").write_bytes(replication_plan.read_bytes())
        (stage / "seed_config.json").write_bytes(seeds_file.read_bytes())
        for seed in seeds:
            folder = nets / "runs" / str(seed)
            folder.mkdir()
            save_trained_seed(cfg, seed, folder)
            print(f"Trained three new networks for seed {seed} ({perf_counter()-start:.1f}s)", flush=True)
        run_directions(nets, fit, config, plan, stage / "directions", quick=quick, calibration_network=donor)
        write_json(stage / "transfer.json", dict(original_seeds=original["seeds"], replication_seeds=seeds,
                   fixed_readout_sha256=digest(fit / "predictions.json"), original_config_sha256=digest(donor/"config.json"),
                   new_config_sha256=digest(nets/"config.json"), seed_config_sha256=digest(seeds_file),
                   replication_protocol_sha256=digest(replication_plan), direction_protocol_sha256=digest(plan)))
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--donor", type=Path, default=ROOT / "results/match_rt_network")
    parser.add_argument("--fit", type=Path, default=ROOT / "results/match_rt_fit")
    parser.add_argument("--seeds", type=Path, default=ROOT / "configs/directions_replication.json")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/directions.json")
    parser.add_argument("--protocol", type=Path, default=ROOT / "docs/directions_protocol.md")
    parser.add_argument("--replication-protocol", type=Path, default=ROOT / "docs/directions_replication_protocol.md")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    run(args.donor, args.fit, args.seeds, args.config, args.protocol, args.replication_protocol, args.output, args.quick)
