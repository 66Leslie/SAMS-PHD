#!/usr/bin/env python3
import argparse
from pathlib import Path


def parse_ospa(path: Path):
    header_cols = None
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("#"):
                if s.startswith("# columns:"):
                    header_cols = s.split(":", 1)[1].strip().split()
                continue
            vals = s.split()
            rows.append(vals)
    if header_cols is None:
        raise RuntimeError(f"missing '# columns:' header in {path}")
    return header_cols, rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Add grouped OSPA columns by post-processing existing OSPA logs.")
    parser.add_argument("--ospa", required=True, help="input OSPA txt")
    parser.add_argument("--out", required=True, help="output OSPA txt with grouped columns appended")
    parser.add_argument(
        "--group",
        action="append",
        default=[],
        help="group spec: new_name=col_a+col_b[+col_c...] where input cols are existing ospa_* columns",
    )
    args = parser.parse_args()

    if not args.group:
        raise RuntimeError("at least one --group is required")

    header, rows = parse_ospa(Path(args.ospa))
    index = {name: i for i, name in enumerate(header)}

    groups = []
    for spec in args.group:
        if "=" not in spec:
            raise RuntimeError(f"invalid --group spec: {spec}")
        new_name, expr = spec.split("=", 1)
        new_name = new_name.strip()
        cols = [x.strip() for x in expr.split("+") if x.strip()]
        if not new_name or not cols:
            raise RuntimeError(f"invalid --group spec: {spec}")
        for col in cols:
            if col not in index:
                raise RuntimeError(f"column '{col}' not found in {args.ospa}")
        groups.append((new_name, cols))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    new_header = list(header)
    for new_name, _cols in groups:
        if new_name in index:
            raise RuntimeError(f"grouped column already exists: {new_name}")
        new_header.append(new_name)

    with out_path.open("w", encoding="utf-8") as f:
        f.write("# columns: " + " ".join(new_header) + "\n")
        for vals in rows:
            out_vals = list(vals)
            for _new_name, cols in groups:
                total = 0.0
                for col in cols:
                    total += float(vals[index[col]])
                out_vals.append(f"{total:.9f}")
            f.write(" ".join(out_vals) + "\n")

    print(out_path)


if __name__ == "__main__":
    main()
