"""The study job script ends once its driver is done, however soon the driver exits after the job starts."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "slurm" / "hpo_study.sh"
TIMEOUT = 30

# Stands in for the automil CLI. `orchestrator start` runs in the foreground like the real daemon and writes its
# PID file only after a slow startup; `orchestrator stop` signals the PID in that file, as cmd_stop does.
AUTOMIL_STUB = """#!/bin/bash
pidfile=$2/automil/orchestrator/orchestrator.pid
case "$4" in
  start) trap 'rm -f "$pidfile"; exit 0' TERM; sleep 3; echo $$ > "$pidfile"; while true; do sleep 1; done ;;
  stop) if [ -f "$pidfile" ]; then kill "$(cat "$pidfile")"; else echo "Orchestrator not running"; fi ;;
esac
"""


def _job_tree(tmp_path: Path, driver_seconds: int) -> tuple[Path, dict[str, str]]:
    bin_dir = tmp_path / "env" / "bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "automil").write_text(AUTOMIL_STUB)
    (bin_dir / "python").write_text(f'#!/bin/bash\nexec "{sys.executable}" "$@"\n')
    for stub in bin_dir.iterdir():
        stub.chmod(0o755)
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "dev_optuna.py").write_text(f"import time\ntime.sleep({driver_seconds})\n")
    cell = tmp_path / "cell"
    orch = cell / "automil" / "orchestrator"
    orch.mkdir(parents=True)
    (orch / "gpu_state.json").write_text(json.dumps({"total_running": 0, "queue_depth": 0}))
    (tmp_path / "repo").mkdir()
    (tmp_path / "slurm_tmp").mkdir()
    host_env = tmp_path / "hpo.env"
    host_env.write_text(f"export HPO_REPO={tmp_path / 'repo'}\nexport UV_PROJECT_ENVIRONMENT={tmp_path / 'env'}\n"
                        f"export HPO_SCRIPTS={scripts}\n")
    env = {**os.environ, "HPO_ENV": str(host_env), "SLURM_TMPDIR": str(tmp_path / "slurm_tmp")}
    return cell, env


@pytest.mark.parametrize("driver_seconds", [0, 5], ids=["study already complete", "driver outlives startup"])
def test_job_ends_when_the_driver_is_done(tmp_path: Path, driver_seconds: int) -> None:
    cell, env = _job_tree(tmp_path, driver_seconds)
    job = subprocess.Popen(["bash", str(SCRIPT), str(cell), "300", "4"], env=env, start_new_session=True,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        out, _ = job.communicate(timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        pytest.fail(f"the job was still running {TIMEOUT} s after its driver finished")
    finally:
        try:
            os.killpg(job.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    assert job.returncode == 0, out
    assert "job done" in out
    assert not (cell / "automil" / "orchestrator" / "orchestrator.pid").exists()
