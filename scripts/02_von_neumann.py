"""Von Neumann entropy of each subject's correlation matrix (no threshold needed).

Saves the entropy and the normalized entropy, S / ln(N).

Example (two subjects, quick check):
    python scripts/02_von_neumann.py --raw-dir "/path/to/DB HCP" --atlas gordon --group aging --limit 2
"""
import argparse
from pathlib import Path

import pandas as pd

from brainaging import io
from brainaging.config import ATLASES, GROUPS, ROOT
from brainaging.harmonization import harmonize
from brainaging.von_neumann import von_neumann_entropy


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", required=True, help="folder with HCPYoungAdult/ and HCPAging/")
    parser.add_argument("--atlas", required=True, choices=ATLASES)
    parser.add_argument("--group", required=True, choices=GROUPS)
    parser.add_argument("--limit", type=int, help="process only the first N subjects")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "output",
                        help="default: output/ (the published tables in results/ are not touched)")
    args = parser.parse_args()

    files = io.find_matrices(args.raw_dir, args.atlas, args.group)[: args.limit]
    if not files:
        parser.error(f"no {args.atlas}/{args.group} matrices found in {args.raw_dir}")

    rows = []
    for f in files:
        matrix = harmonize(io.load_matrix(f), args.atlas)
        rows.append({"subject": io.subject_id(f),
                     "von_neumann_entropy": von_neumann_entropy(matrix),
                     "von_neumann_entropy_normalized": von_neumann_entropy(matrix, norm=True)})
    folder = args.out_dir / "von_neumann"
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / f"{args.group}_{args.atlas}.csv"
    pd.DataFrame(rows).to_csv(output, index=False)
    print(f"saved {output} ({len(rows)} subjects)")


if __name__ == "__main__":
    main()
