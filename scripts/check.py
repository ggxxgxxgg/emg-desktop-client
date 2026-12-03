"""Offline quality gate runner (compileall + ruff + offscreen pytest)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def run_step(label: str, cmd: list[str], env: dict[str, str] | None = None) -> None:
    print(f"==> [{label}] {' '.join(cmd)}", flush=True)
    result = subprocess.run(cmd, env=env, check=False)
    if result.returncode != 0:
        raise SystemExit(result.returncode)


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    os.chdir(repo_root)

    env = dict(os.environ)
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    if os.name == "nt" and env["QT_QPA_PLATFORM"] == "offscreen":
        env.setdefault("QT_QPA_FONTDIR", str(Path(os.environ["SystemRoot"]) / "Fonts"))
    src_path = str(repo_root / "src")
    env["PYTHONPATH"] = (
        f"{src_path}{os.pathsep}{env['PYTHONPATH']}" if "PYTHONPATH" in env else src_path
    )

    py = sys.executable
    run_step("compileall", [py, "-m", "compileall", "-q", "src", "tests"], env=env)
    run_step("ruff", [py, "-m", "ruff", "check", "src", "tests"], env=env)
    run_step("pytest", [py, "-m", "pytest", "-q"], env=env)
    run_step("startup-self-check", [py, "-m", "emg_client", "--self-check"], env=env)
    print("==> All offline quality checks passed.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
