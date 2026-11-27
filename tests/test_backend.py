import numpy as np
import pytest

from robot_learning.envs.backend import (
    HardwareBackend,
    HardwareBackendDisabled,
    SafetyLimits,
    SafetyMonitor,
    SimBackend,
    StopReason,
)
from robot_learning.envs.humanoid import make_env

OK = dict(
    now=1.0,
    obs=np.zeros(4),
    obs_stamp=0.99,
    action=np.zeros(17),
    step_started=0.995,
    last_heard=0.99,
    torso_z=1.3,
)


def test_nominal_passes():
    assert SafetyMonitor().check(**OK) is None


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"last_heard": 0.5}, StopReason.LOST_COMMUNICATION),
        ({"obs_stamp": 0.8}, StopReason.STALE_TELEMETRY),
        ({"obs": np.array([0.0, np.nan])}, StopReason.INVALID_OBSERVATION),
        ({"action": np.full(17, np.inf)}, StopReason.INVALID_ACTION),
        ({"action": np.full(17, 0.9)}, StopReason.LIMIT_VIOLATION),
        ({"torso_z": 0.3}, StopReason.LIMIT_VIOLATION),
    ],
)
def test_each_stop_condition(change, reason):
    assert SafetyMonitor().check(**{**OK, **change}) == reason


def test_missed_deadlines_need_a_run_of_late_steps_and_stop_latches():
    mon = SafetyMonitor(SafetyLimits(max_missed_deadlines=3))
    late = {**OK, "step_started": 0.9}
    assert mon.check(**late) is None
    assert mon.check(**late) is None
    assert mon.check(**OK) is None  # an on-time step resets the count
    for _ in range(2):
        assert mon.check(**late) is None
    assert mon.check(**late) == StopReason.MISSED_DEADLINE
    assert mon.check(**OK) == StopReason.MISSED_DEADLINE  # latched
    mon.reset()
    assert mon.check(**OK) is None


def test_sim_backend_stops_on_bad_observation():
    backend = SimBackend(make_env(0))
    obs = backend.reset(seed=0)
    stamp = dict(now=0.0, obs_stamp=0.0, step_started=0.0, last_heard=0.0)
    obs, info = backend.apply(np.zeros(17, dtype=np.float32), obs=obs, **stamp)
    assert info["stopped"] is False
    bad = obs.copy()
    bad[5] = np.nan
    _, info = backend.apply(np.zeros(17, dtype=np.float32), obs=bad, **stamp)
    assert info == {"stopped": True, "reason": "invalid_observation"}
    _, info = backend.apply(np.zeros(17, dtype=np.float32), obs=obs, **stamp)
    assert info["stopped"] is True  # stays stopped until reset


def test_hardware_backend_is_gated(tmp_path):
    with pytest.raises(HardwareBackendDisabled, match="disabled by default"):
        HardwareBackend()
    with pytest.raises(HardwareBackendDisabled, match="checklist"):
        HardwareBackend(enable=True)
    checklist = tmp_path / "checklist.md"
    checklist.write_text("- [x] e-stop tested\n- [ ] exclusion zone marked\n")
    with pytest.raises(HardwareBackendDisabled, match="unticked"):
        HardwareBackend(enable=True, checklist=checklist)
    checklist.write_text("- [x] e-stop tested\n- [x] exclusion zone marked\n")
    with pytest.raises(HardwareBackendDisabled, match="transport"):
        HardwareBackend(enable=True, checklist=checklist)


def test_shipped_checklist_example_cannot_enable_hardware():
    from pathlib import Path

    example = Path(__file__).resolve().parents[1] / "configs" / "hardware_checklist.example.md"
    with pytest.raises(HardwareBackendDisabled, match="unticked"):
        HardwareBackend(enable=True, checklist=example, transport=object())
