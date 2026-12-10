import numpy as np
import pytest

from arm_daily.adaptive import analysis_protocol, adaptive_fit, derive_scan_analysis
from arm_daily.analysis import states_record


def _recipe(axis, units, stages):
    return {"plan": {"axes": [{"name": axis, "unit": units}], "stages": stages}}


def test_time_axes_distinguish_rabi_ramsey_and_analysis_phase():
    assert analysis_protocol(_recipe("t_420", "ns", ["PSK_addr"]), "t_420") == "rabi"
    assert analysis_protocol(_recipe("t_ramsey", "ns", ["Rydberg_Ramsey"]), "t_ramsey") == "ramsey"
    assert analysis_protocol(_recipe("t_ramsey", "ns", ["Hahn Echo A"]), "t_ramsey") == "echo"
    assert analysis_protocol(_recipe("Z_phi_scan", "ns", ["Z_Phi", "X_pi_2"]), "Z_phi_scan") == "parity"
    assert analysis_protocol(_recipe("t_420_com", "ns", ["CIRCUIT_IDLE"]), "t_420_com") is None


def test_gate_phase_pulse_length_is_not_a_free_ramsey_delay():
    report = _recipe("t_ramsey", "ns", ["MW1", "PHASE", "MW2"])
    report["plan"]["axes"][0]["bindings"] = [{"stage": "PHASE", "field": "duration_ns"}]
    assert analysis_protocol(report, "t_ramsey") == "phase_control"


def test_ramsey_estimates_frequency_and_supported_decay():
    rng = np.random.default_rng(18)
    x = np.linspace(0, 5500, 67)
    y = .45 + .37 * np.exp(-(x / 2200)**2)*np.cos(2*np.pi*x/750+.4)
    observed = rng.binomial(1800, y) / 1800
    output = adaptive_fit(x, observed, np.full(x.shape,1800), "ramsey", "ns", probability=True)
    assert output["model"] == "gaussian"
    assert output["parameters"]["period"] == pytest.approx(750, rel=.04)
    assert output["parameters"]["T2_star"] == pytest.approx(2200, rel=.15)
    assert output["parameters"]["fringe_frequency_hz"] == pytest.approx(1e9 / 750, rel=.04)


def test_flat_data_does_not_create_pi_time():
    assert adaptive_fit(np.arange(21), np.full(21,.5), np.full(21,100), "rabi", "ns") is None


def test_parity_scan_fits_joint_counts_and_reports_factor_two_only_on_phase_axis():
    phases = np.linspace(0, 180, 25)
    p_even = (1 + .78 * np.cos(2 * np.deg2rad(phases) + .3)) / 2
    n_even = np.rint(p_even * 2000).astype(int)
    counts = np.stack((n_even//2,(2000-n_even)//2,2000-n_even-(2000-n_even)//2,n_even-n_even//2),axis=1)
    report = _recipe("analysis_phase_deg", "deg", ["Z_Phi","X_pi_2"])
    report["batches"]=[{"id":"first","axes": report["plan"]["axes"],"points": [[x] for x in phases],
                        "collective": [{"metric":"states","readout":1,"label":"对原子组","members":[0,1],
                                        **states_record(counts,2)}],"groups":[],"channels":[]}]
    result = derive_scan_analysis(report)
    assert result[0]["observable"] == "parity"
    assert result[0]["fit"]["parameters"]["contrast"] == pytest.approx(.78, abs=.02)
    assert result[0]["fit"]["parameters"]["harmonic"] == 2
    assert result[0]["fit"]["parameters"]["period"] == pytest.approx(180,rel=.01)
