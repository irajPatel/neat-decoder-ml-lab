"""Run the code cells of a notebook without Jupyter, and save their printed output into the notebook.

Why: the challenge's .venv has numpy and torch but no Jupyter kernel (ipykernel), and installing it was not
allowed. This script executes the cells in order, in one shared namespace (like a kernel), with the folder of the
notebook as the working directory, and writes each cell's text output (or error) back into the .ipynb.
Plots need matplotlib, which the .venv does not have: plotting cells print a note instead.

Usage (from anywhere):
    ../../.venv/bin/python run_notebook.py 02_linear_models.ipynb [--tags setup,plot] [--echo]
Once ipykernel is available, open the notebooks in VS Code or Jupyter instead and run them normally.
"""
import contextlib
import io
import json
import os
import sys
import time
import traceback
from pathlib import Path


def _figures(stem, count):
    """Turn every open matplotlib figure into a notebook image output (and a PNG in figures/), then close it."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    import base64
    outs = []
    Path("figures").mkdir(exist_ok=True)
    for k, num in enumerate(plt.get_fignums()):
        fig = plt.figure(num)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
        Path(f"figures/{stem}_cell{count}_{k}.png").write_bytes(buf.getvalue())
        outs.append({"output_type": "display_data", "metadata": {},
                     "data": {"image/png": base64.b64encode(buf.getvalue()).decode(), "text/plain": ["<Figure>"]}})
    plt.close("all")
    return outs


class _Tee(io.TextIOBase):
    """Write to several streams at once (cell output into the notebook AND live onto the console)."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
            st.flush()
        return len(s)


def _save(path, nb):
    nb.setdefault("metadata", {})["executed_by"] = f"run_notebook.py with {sys.executable}, {time.strftime('%Y-%m-%d %H:%M')}"
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False))


def run(path, tags=None, echo=False):
    """Run all code cells, or only those whose metadata tags intersect `tags` (other cells keep their outputs).

    The notebook file is saved after every cell, so a crash or a stop keeps the outputs so far.
    echo=True also prints each cell's output live (useful to follow long training runs in a log file).
    """
    path = Path(path).resolve()
    nb = json.loads(path.read_text())
    os.chdir(path.parent)
    sys.path.insert(0, str(path.parent))
    os.environ.setdefault("MPLBACKEND", "Agg")          # draw plots off-screen; they are saved into the notebook
    ns = {"__name__": "__main__"}
    count = 0
    err = None
    t_all = time.time()
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        count += 1
        if tags and not set(tags) & set(cell.get("metadata", {}).get("tags", [])):
            continue
        src = "".join(cell["source"])
        buf = io.StringIO()
        t0 = time.time()
        err = None
        sink = _Tee(buf, sys.__stdout__) if echo else buf
        with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            try:
                exec(compile(src, f"<cell {count}>", "exec"), ns)
            except Exception:
                err = traceback.format_exc()
        out = buf.getvalue()
        cell["execution_count"] = count
        cell["outputs"] = []
        if out:
            cell["outputs"].append({"name": "stdout", "output_type": "stream", "text": out.splitlines(True)})
        if err:
            cell["outputs"].append({"name": "stderr", "output_type": "stream", "text": err.splitlines(True)})
        cell["outputs"] += _figures(path.stem, count)
        _save(path, nb)
        print(f"cell {count}: {time.time() - t0:6.1f} s{'  ERROR' if err else ''}", flush=True)
        if err:
            print(err)
            break
    _save(path, nb)
    print(f"done in {time.time() - t_all:.0f} s -> {path.name}")
    return 0 if not err else 1


if __name__ == "__main__":
    # run_notebook.py NB.ipynb                 -> run every code cell
    # run_notebook.py NB.ipynb --tags setup,plot -> run only cells tagged "setup" or "plot" (no retraining)
    # add --echo to also print the cells' output live (for long runs: nohup ... > log &)
    args = sys.argv[1:]
    tags = args[args.index("--tags") + 1].split(",") if "--tags" in args else None
    sys.exit(run(args[0], tags, echo="--echo" in args))
