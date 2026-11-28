"""ローカルのIsaac Sim（python.sh）でSAGEを実行する。
使い方: sage_local.py {sim|analyze} [SAGEの引数...]"""
import os
import subprocess
import sys

import yaml

PROJ = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
with open(os.path.join(PROJ, "configs", "sage.yaml")) as f:
    C = yaml.safe_load(f)

PY = os.path.expanduser(C["isaacsim_python"])
SAGE_ROOT = os.path.expanduser(C["sage_root"])
OUT = os.path.join(PROJ, C["output_dir"])

SCRIPTS = {
    "sim": "scripts/run_simulation.py",
    "analyze": "scripts/run_analysis.py",
}


def clean_env():
    """プロジェクトの仮想環境の設定を外し、SAGEだけを読み込める状態にする"""
    env = {k: v for k, v in os.environ.items()
           if k not in ("VIRTUAL_ENV", "CONDA_PREFIX", "PYTHONHOME", "PYTHONPATH")}
    env["PYTHONPATH"] = SAGE_ROOT
    return env


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in SCRIPTS:
        sys.exit("使い方: sage_local.py {sim|analyze} [SAGEの引数...]")
    mode, args = sys.argv[1], sys.argv[2:]
    os.makedirs(OUT, exist_ok=True)
    cmd = [PY, SCRIPTS[mode], *args, "--output-folder", OUT]
    sys.exit(subprocess.call(cmd, cwd=SAGE_ROOT, env=clean_env()))


if __name__ == "__main__":
    main()