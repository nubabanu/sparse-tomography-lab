from pathlib import Path

from sparse_tomography import MethodMetrics, _panel_title, run_benchmark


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


def test_panel_title_uses_the_gate() -> None:
    failed = MethodMetrics("learned", 1.0, 0.1, 0.2, False)
    passed = MethodMetrics("tv", 2.0, 0.9, 0.01, True)
    assert _panel_title("Learned prior", failed).endswith("(FAIL)")
    assert _panel_title("TV inversion", passed).endswith("(PASS)")
