"""Execute ``notebook.ipynb`` in SMOKE_TEST mode on a synthetic dataset."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the VeriPixel notebook smoke test.")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "notebook_smoke.ipynb",
    )
    args = parser.parse_args()

    data_root = args.data_root
    if data_root is None:
        from scripts.make_synthetic_data import make_synthetic_casia

        data_root = PROJECT_ROOT / "data" / "synthetic_casia"
        make_synthetic_casia(data_root)

    os.environ["VERIPIXEL_SMOKE_TEST"] = "1"
    os.environ["VERIPIXEL_DATA_ROOT"] = str(Path(data_root).resolve())
    os.environ["VERIPIXEL_SKIP_INSTALL"] = "1"
    os.environ.setdefault("MPLBACKEND", "Agg")

    import nbformat
    from nbclient import NotebookClient

    notebook_path = PROJECT_ROOT / "notebook.ipynb"
    nb = nbformat.read(notebook_path, as_version=4)
    client = NotebookClient(
        nb,
        timeout=args.timeout,
        kernel_name="python3",
        resources={"metadata": {"path": str(PROJECT_ROOT)}},
    )
    client.execute()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, args.output)
    print(f"Notebook smoke test finished. Executed notebook written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
