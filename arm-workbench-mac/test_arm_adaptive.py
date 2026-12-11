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


def test_duration_binding_separates_microwave_calibration_from_multi_pulse_sequence():
    report = _recipe("t_microwave_3_2pi", "ns", ["CIRCUIT_IDLE", "X_3pi_2", "PROBE"])
    report["plan"]["axes"][0]["bindings"] = [{"stage": "X_3pi_2", "field": "duration_ns"}]
    assert analysis_protocol(report, "t_microwave_3_2pi") == "rabi"
    report["plan"]["stages"].insert(2, "X_pi_2")
    assert analysis_protocol(report, "t_microwave_3_2pi") == "drive_duration"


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


def test_long_rabi_scan_uses_its_sampling_spacing_for_frequency_search():
    x = np.arange(101) * 10000.0
    counts = np.rint(800 * (.42 + .37 * np.cos(2 * np.pi * x / 44800 + .25)))
    fit = adaptive_fit(x, counts / 800, np.full(len(x), 800), "rabi", "ns", probability=True)
    assert fit["parameters"]["rabi_frequency_hz"] == pytest.approx(1e9 / 44800, rel=.005)
    assert fit["aicc_gain"] > 100


def test_long_scan_does_not_report_a_high_cycle_fit_dominated_by_residuals():
    x = np.arange(101) * 100.0
    shots = np.full(len(x), 14)
    counts = np.random.default_rng(2).binomial(shots, .76 + .075 * np.cos(2*np.pi*x/305 + .3))
    reasons = []
    assert adaptive_fit(x, counts/shots, shots, "ramsey", "ns", probability=True, reject=reasons.append) is None
    assert "残差超过" in reasons[0]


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


def test_destructive_ramsey_uses_survival_fringe_and_compares_decay_models():
    x = np.arange(5, 2006, 100)
    observed = [.9478, .8089, .4064, .0582, .0854, .4384, .8403, .9142, .5786, .1833,
                .0246, .2869, .7149, .9324, .7013, .2742, .0283, .1944, .6448, .9107, .7818]
    report = _recipe("t_ramsey", "ns", ["MW1", "RAMSEY_WAIT", "MW2", "BLOW_AWAY", "DETECT_3"])
    report["readout"] = "destructive"
    report["batches"] = [{"id": "example", "axes": report["plan"]["axes"], "points": [[t] for t in x],
                          "collective": [{"metric": "survival", "value": observed, "shots": [680]*len(x),
                                          "label": "条件存活率"}]}]
    [outcome] = derive_scan_analysis(report)
    assert outcome["observable"] == "survival"
    fit = outcome["fit"]
    assert fit["parameters"]["period"] == pytest.approx(633, rel=.015)
    assert fit["parameters"]["fringe_frequency_hz"] == pytest.approx(1.58e6, rel=.015)
    assert {model["model"] for model in fit["models"]} == {"cosine", "exponential", "gaussian"}
    assert fit["weak_envelope"]
    report["plan"]["stages"].remove("BLOW_AWAY")
    assert derive_scan_analysis(report) == []
    report["plan"]["stages"] = ["PUMP", "Rydberg_Ramsey", "DETECT_3"]
    [loss] = derive_scan_analysis(report)
    assert loss["fit"]["parameters"]["fringe_frequency_hz"] == pytest.approx(1.58e6, rel=.015)
    assert "损失响应" in loss["notes"][0]


def test_equal_manual_time_axis_is_linked_to_verified_psk_pulse_duration():
    x = np.arange(5, 1006, 25)
    counts = np.rint(800*(.58+.36*np.exp(-x/1300)*np.cos(2*np.pi*x/235))).astype(int)
    report = _recipe("t_420", "ns", ["PUMP", "RYD_IDLE", "PSK", "DETECT_3"])
    report["readout"] = "destructive"
    report["plan"]["axes"][0].update(values=x.tolist(),
         bindings=[{"stage":"PSK","field":"template_params.inputs.t_420"}])
    report["batches"] = [{"id":"b", "axes":[{"name":"t","unit":"ns","values":x.tolist()}],
                          "points":[[t] for t in x],
                          "collective":[{"label":"one atom","metric":"states","readout":1,
                                         **states_record(np.column_stack([counts,800-counts]),1)}]}]
    [result] = derive_scan_analysis(report)
    assert result["protocol"] == "rabi" and result["axis_alias"] == "t_420"
    assert result["fit"]["parameters"]["rabi_frequency_hz"] == pytest.approx(1e9/235, rel=.03)
    report["batches"][0]["axes"][0]["values"][2] += 1
    assert derive_scan_analysis(report) == []


def test_frequency_dips_use_saved_mhz_axis_when_compiled_axis_is_time():
    x = np.linspace(100, 120, 101)
    count = np.rint(360*(.985-.36/(1+4*((x-104.1)/2.35)**2)-.48/(1+4*((x-110.25)/2.75)**2))).astype(int)
    report = _recipe("t_ramsey", "ns", ["PUMP","PSK","DETECT_3"])
    report["batches"] = [{"id":"b", "axes":[{"name":"1013_feq","unit":"MHz"}],
                          "points":[[t] for t in x],
                          "collective":[{"label":"survival","metric":"survival",
                                         "shots":[360]*len(x),"counts":count.tolist(),"value":(count/360).tolist()}]}]
    [result] = derive_scan_analysis(report)
    fit = result["fit"]
    assert result["protocol"] == "frequency_scan"
    assert fit["model"] == "double_lorentzian"
    assert fit["parameters"]["center_1"] == pytest.approx(104.1, abs=.2)
    assert fit["parameters"]["center_2"] == pytest.approx(110.25, abs=.2)
    assert fit["parameters"]["splitting"] == pytest.approx(6.15, abs=.25)
    report["batches"][0]["collective"][0].update(counts=[320]*len(x),value=[320/360]*len(x))
    assert derive_scan_analysis(report)[0]["fit"] is None
