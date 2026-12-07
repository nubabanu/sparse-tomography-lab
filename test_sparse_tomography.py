from pathlib import Path

from sparse_tomography import run_benchmark


def test_physics_gate_catches_defect_erasure(tmp_path: Path) -> None:
    metrics = {m.name: m for m in run_benchmark(tmp_path)}
    learned = metrics["Learned prior (no gate)"]
    tv = metrics["TV inversion"]
    gated = metrics["Learned + physics gate"]

    # Learned prior misses the out-of-distribution micro-defect and fails measurement consistency
    assert not learned.physics_gate_passed
    assert learned.defect_recovery < tv.defect_recovery

    # Both physics-consistent solvers pass the measurement residual gate and recover the defect
    assert tv.physics_gate_passed
    assert gated.physics_gate_passed
    assert gated.defect_recovery > 0.75
    assert (tmp_path / "tomography_comparison.png").exists()
