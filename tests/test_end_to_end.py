import os
from agent import ConversationalAgent
from bayes_engine import BayesianBiometricEngine
from extractor import LOCKED_14_PARAMETER_KEYS
from stream_ingest import MultiProtocolStreamHub


def test_end_to_end_closed_loop():
    log_csv = os.path.join("logs", "test_e2e_tmp.csv")
    if os.path.exists(log_csv):
        os.remove(log_csv)

    hub = MultiProtocolStreamHub(auto_start_daemons=False, seed=42)
    hub.ingest_packet(device_name="mCube-BLE-01", current_hr_bpm=88.0, protocol="REST")
    params_init = hub.get_14_parameters()
    assert len(LOCKED_14_PARAMETER_KEYS) == 14
    assert set(LOCKED_14_PARAMETER_KEYS).issubset(set(params_init.keys()))

    engine = BayesianBiometricEngine(log_path=log_csv)
    agent = ConversationalAgent()

    t1 = agent.handle_turn("Feeling wired and anxious after a long day.", engine)
    assert t1["prescribed_intervention"] is not None

    t2 = agent.handle_turn("Please skip anything standing up.", engine)
    arm1 = t2["prescribed_intervention"]["intervention_id"]

    hub.simulate_state_window(state="recovery", subjective_stress=5.0, subjective_relax=7.0)
    res1 = engine.update_beliefs(params_14=hub.get_14_parameters(), intervention_id=arm1)

    hub.simulate_state_window(state="recovery", subjective_stress=3.0, subjective_relax=9.0)
    res2 = engine.update_beliefs(params_14=hub.get_14_parameters(), intervention_id=arm1)

    assert res2["entropy_post"] <= res1["entropy_post"]
    assert res2["converged"] is True
