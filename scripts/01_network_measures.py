"""Entropy and classical measures of each subject's network, across densities.

Example (two subjects, quick check):
    python scripts/01_network_measures.py --raw-dir "/path/to/DB HCP" \
        --atlas gordon --group aging --limit 2

Add --random to compute the same measures on degree-preserving randomized networks.
"""
import argparse
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

from brainaging import io
from brainaging.config import ATLASES, GROUPS, ROOT
from brainaging.harmonization import harmonize
from brainaging.measures import density_sweep


def process(path, atlas, randomize, seed):
    subject = io.subject_id(path)
    matrix = harmonize(io.load_matrix(path), atlas)
    null_model = None
    if randomize:
        import numpy as np
        from brainaging.null_models import degree_preserving

        # one generator per subject, so results do not depend on the number of workers
        rng = np.random.RandomState([seed, *subject.encode()])
        null_model = partial(degree_preserving, seed=rng)
    df = pd.DataFrame(density_sweep(matrix, null_model))
    df.insert(0, "subject", subject)
    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", required=True, help="folder with HCPYoungAdult/ and HCPAging/")
    parser.add_argument("--atlas", required=True, choices=ATLASES)
    parser.add_argument("--group", required=True, choices=GROUPS)
    parser.add_argument("--random", action="store_true", help="randomize each network first")
    parser.add_argument("--seed", type=int, default=0, help="seed of the randomization")
    parser.add_argument("--limit", type=int, help="process only the first N subjects")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "output",
                        help="default: output/ (the published tables in results/ are not touched)")
    args = parser.parse_args()

    files = io.find_matrices(args.raw_dir, args.atlas, args.group)[: args.limit]
    if not files:
        parser.error(f"no {args.atlas}/{args.group} matrices found in {args.raw_dir}")

    tables = []
    with Pool(args.workers) as pool:
        job = partial(process, atlas=args.atlas, randomize=args.random, seed=args.seed)
        for i, df in enumerate(pool.imap(job, files), start=1):
            tables.append(df)
            print(f"[{i}/{len(files)}] {df['subject'].iloc[0]}: {len(df)} densities", flush=True)

    folder = args.out_dir / ("random_networks" if args.random else "network_measures")
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / f"{args.group}_{args.atlas}.csv"
    pd.concat(tables).to_csv(output, index=False)
    print(f"saved {output}")


if __name__ == "__main__":
    main()
