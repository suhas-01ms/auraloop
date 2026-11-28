import math
from bayes_engine import (
    BayesianBiometricEngine,
    H1_ACUTE_SYMPATHETIC_STRESS,
    H2_AUTONOMIC_FATIGUE_DEPLETION,
    H3_REGULATED_BASELINE,
)
from extractor import LOCKED_14_PARAMETER_KEYS
from stream_ingest import MultiProtocolStreamHub


def test_strict_14_parameter_lock():
    assert len(LOCKED_14_PARAMETER_KEYS) == 14
    hub = MultiProtocolStreamHub(auto_start_daemons=False, seed=42)
    params = hub.get_14_parameters()
    assert set(LOCKED_14_PARAMETER_KEYS).issubset(set(params.keys()))


def test_priors_and_entropy_reduction_two_loops():
    engine = BayesianBiometricEngine(log_path="logs/test_bayes_tmp.csv")
    priors = engine.set_priors_from_subjective(subjective_stress_rating=8, subjective_relaxation_rating=3)
    assert set(priors.keys()) == {
        H1_ACUTE_SYMPATHETIC_STRESS,
        H2_AUTONOMIC_FATIGUE_DEPLETION,
        H3_REGULATED_BASELINE,
    }
    assert math.isclose(sum(priors.values()), 1.0, rel_tol=1e-6)
    h0 = engine.shannon_entropy(engine.posteriors)

    hub = MultiProtocolStreamHub(auto_start_daemons=False, seed=42)
    hub.simulate_state_window(state="recovery", subjective_stress=5.0, subjective_relax=7.0)
    res1 = engine.update_beliefs(params_14=hub.get_14_parameters(), intervention_id="paced_breathing_478_60s")
    assert math.isclose(sum(engine.posteriors.values()), 1.0, rel_tol=1e-6)
    assert res1["entropy_post"] < h0

    hub.simulate_state_window(state="recovery", subjective_stress=3.0, subjective_relax=9.0)
    res2 = engine.update_beliefs(params_14=hub.get_14_parameters(), intervention_id="paced_breathing_478_60s")
    assert math.isclose(sum(engine.posteriors.values()), 1.0, rel_tol=1e-6)
    assert res2["entropy_post"] <= res1["entropy_post"]


def test_bandit_selection_and_pushback_exclusion():
    engine = BayesianBiometricEngine(log_path="logs/test_bayes_tmp.csv")
    sel1 = engine.select_intervention(method="thompson")
    arm1 = sel1["intervention_id"]
    sel2 = engine.select_intervention(method="ucb1", blocked_arms=[arm1])
    assert sel2["intervention_id"] != arm1
    eig = engine.expected_information_gain(sel2["intervention_id"], n_samples=20)
    assert math.isfinite(eig)
