"""Run the project's notebooks in order.

Usage (from the project root):
    python run_pipeline.py              # notebooks 02 to 07, against the database already loaded
    python run_pipeline.py --from 1     # everything, including the PostgreSQL load from the raw CSVs
    python run_pipeline.py --from 6     # only the two independent microcases
    python run_pipeline.py --kernel retail_env   # use a registered Jupyter kernel instead

Notebook 01 drops and reloads the 8 dunnhumby tables from data/raw/, so it's left out by
default. Notebooks 01 to 05 need PostgreSQL and the .env file described in the README;
06 and 07 only read their own CSV under data/raw/.

By default the notebooks run on the same Python interpreter that runs this script, so
`python` must be the environment with the project's packages (activate it, or call its
python.exe directly). Each notebook is executed in place, so its saved outputs are
refreshed. The run stops at the first failing step.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NOTEBOOKS = sorted((ROOT / "notebooks").glob("0[1-7]_*.ipynb"))
KERNEL_NAME = "pipeline-python"


def run(cmd, label, env=None):
    print(f"\n=== {label}")
    t0 = time.time()
    result = subprocess.run(cmd, cwd=ROOT, env=env)
    minutes = (time.time() - t0) / 60
    if result.returncode != 0:
        print(f"FAILED: {label} ({minutes:.1f} min)")
        sys.exit(result.returncode)
    print(f"ok: {label} ({minutes:.1f} min)")


def current_interpreter_kernel(tmp):
    """A throwaway kernelspec that launches this same interpreter, visible only to the child processes.

    The notebooks are saved with the generic `python3` kernel, which on some machines
    resolves to another Python (for example the base Anaconda install) that lacks the
    project's packages. Pointing the kernel at sys.executable avoids that.
    """
    spec_dir = Path(tmp) / "kernels" / KERNEL_NAME
    spec_dir.mkdir(parents=True)
    spec = {"argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            "display_name": f"Python ({sys.executable})", "language": "python"}
    (spec_dir / "kernel.json").write_text(json.dumps(spec), encoding="utf-8")
    env = os.environ.copy()
    env["JUPYTER_PATH"] = os.pathsep.join(filter(None, [tmp, env.get("JUPYTER_PATH")]))
    return env


def tidy_outputs(nb_path):
    """Make a notebook executed by nbconvert look like one run in Jupyter.

    Outside Jupyter, tqdm writes every progress update as a separate stderr output with
    carriage returns, so a notebook would store hundreds of intermediate lines. Only the
    final state of each bar is kept, consecutive stderr outputs are merged, and the
    per-cell execution timestamps and widget state nbconvert adds to the metadata are dropped.
    """
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    nb["metadata"].pop("widgets", None)  # progress-bar widget state, if any
    for cell in nb["cells"]:
        cell.get("metadata", {}).pop("execution", None)
        if "outputs" not in cell:
            continue
        outputs = []
        for out in cell["outputs"]:
            is_stderr = out.get("output_type") == "stream" and out.get("name") == "stderr"
            if is_stderr and outputs and outputs[-1].get("output_type") == "stream" and outputs[-1].get("name") == "stderr":
                outputs[-1]["_raw"] += "".join(out["text"]) if isinstance(out["text"], list) else out["text"]
                continue
            if is_stderr:
                out["_raw"] = "".join(out["text"]) if isinstance(out["text"], list) else out["text"]
            outputs.append(out)
        tidy = []
        for out in outputs:
            if "_raw" in out:
                lines = [segment.split("\r")[-1] for segment in out.pop("_raw").replace("\r\n", "\n").split("\n")]
                kept = [line for line in lines if line.strip() and not ("it/s]" in line and "100%" not in line)]
                if not kept:
                    continue
                out["text"] = [line + "\n" for line in kept]
            tidy.append(out)
        cell["outputs"] = tidy
    nb_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--from", dest="start", type=int, default=2,
                        help="first notebook to run (1-7); 1 reloads the database from the raw CSVs")
    parser.add_argument("--kernel", default=None,
                        help="registered Jupyter kernel to use instead of the interpreter running this script")
    args = parser.parse_args()

    print(f"interpreter: {sys.executable}")
    if not (ROOT / ".env").exists() and args.start <= 5:
        sys.exit("No .env in the project root: copy .env.example to .env and fill in the database credentials.")

    with tempfile.TemporaryDirectory() as tmp:
        if args.kernel:
            kernel, env = args.kernel, None
        else:
            kernel, env = KERNEL_NAME, current_interpreter_kernel(tmp)

        for nb in NOTEBOOKS:
            if int(nb.name[:2]) < args.start:
                continue
            # `-m nbconvert`, not `-m jupyter nbconvert`: the latter looks the subcommand up on
            # PATH and can pick up another environment's nbconvert
            cmd = [sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                   "--ExecutePreprocessor.timeout=-1", f"--ExecutePreprocessor.kernel_name={kernel}", str(nb)]
            run(cmd, nb.name, env)
            tidy_outputs(nb)

    print("\nPipeline finished.")


if __name__ == "__main__":
    main()
