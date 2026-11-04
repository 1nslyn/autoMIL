"""Host-local GPU partitioning for concurrent orchestrators (AUTOMIL_VISIBLE_GPUS)."""
from __future__ import annotations

import subprocess

import pytest

from automil.backends._orchestrator_daemon import (
    GPUInfo,
    _apply_partition,
    query_gpus,
    visible_gpu_ids,
)


def _gpus(count: int) -> list[GPUInfo]:
    return [
        GPUInfo(index=index, total_mb=81920, free_mb=81920, utilization=0)
        for index in range(count)
    ]


def test_absent_partition_means_every_gpu(monkeypatch):
    monkeypatch.delenv("AUTOMIL_VISIBLE_GPUS", raising=False)
    assert visible_gpu_ids() is None
    assert _apply_partition(_gpus(4), None) == _gpus(4)
    monkeypatch.setenv("AUTOMIL_VISIBLE_GPUS", "   ")
    assert visible_gpu_ids() is None


def test_partition_restricts_to_declared_physical_indexes(monkeypatch):
    monkeypatch.setenv("AUTOMIL_VISIBLE_GPUS", "1, 3")
    partition = visible_gpu_ids()
    assert partition == frozenset({1, 3})
    assert [gpu.index for gpu in _apply_partition(_gpus(4), partition)] == [1, 3]


def test_malformed_partition_raises_instead_of_scheduling_everywhere(
    monkeypatch,
):
    for bad in ("1,x", "0;1", "-1", "0,,2"):
        monkeypatch.setenv("AUTOMIL_VISIBLE_GPUS", bad)
        with pytest.raises(ValueError, match="AUTOMIL_VISIBLE_GPUS"):
            visible_gpu_ids()


def test_malformed_partition_raises_from_query_not_as_smi_failure(monkeypatch):
    # The partition parse sits outside the smi error handling, so a bogus
    # value surfaces as its own ValueError even where no GPU tooling exists.
    monkeypatch.setenv("AUTOMIL_VISIBLE_GPUS", "0,x")
    with pytest.raises(ValueError, match="AUTOMIL_VISIBLE_GPUS"):
        query_gpus()


def test_mig_slice_without_utilization_still_schedules(monkeypatch):
    # What nvidia-smi prints inside a 3g.40gb job on fir: the parent H100's
    # memory, and no utilization figure.
    monkeypatch.setenv("AUTOMIL_VISIBLE_GPUS", "0")
    smi = subprocess.CompletedProcess([], 0, stdout="0, 81559, 69053, [N/A]\n", stderr="")
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: smi)
    gpu, = query_gpus()
    assert (gpu.index, gpu.total_mb, gpu.free_mb, gpu.utilization) == (0, 81559, 69053, None)
