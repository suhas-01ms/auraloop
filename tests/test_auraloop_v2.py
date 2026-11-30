from auraloop_core_v2 import (
    BayesianBanditEngine,
    ClinicalConversationalAgent,
    EmpiricalBayesBaseline,
    extract_group_a_metrics,
)


def test_empirical_bayes_and_multimodal_rmssd():
    base = EmpiricalBayesBaseline(min_lock_samples=5)
    history = [{"t": float(i + 1), "hr": 74.0 + (i % 2), "valid": True} for i in range(10)]
    m = extract_group_a_metrics(history, base, stale_seconds=0.5, connected=True)
    assert m["current_hr"] > 0
    assert m["baseline_locked"] is True
    assert m["rmssd_ms"] > 0
    assert m["stress_index"] > 0


def test_two_loop_bayesian_convergence_and_pushback():
    eng = BayesianBanditEngine()
    agent = ClinicalConversationalAgent()
    eng.apply_subjective_prior(stress_1_10=8, relax_1_10=3, hr_deviation=10.0)
    rec_arm = eng.recommend_arm()

    # Test conversational pushback rerouting on the active prescription
    _, intents = agent.respond(
        "Please switch protocol, I hate this one",
        {"current_hr": 82.0, "baseline_hr": 72.0, "hr_deviation": 10.0, "hr_stability": 95.0, "signal_quality": 99.0, "rmssd_ms": 34.0},
        eng,
        rec_arm,
        8,
        3,
    )
    assert intents["pushback"] is True
    assert rec_arm["arm_id"] in eng.rejected_arms

    # Loop 1 & Loop 2 convergence >= 85%
    eng.update_after_session("PHYSIOLOGICAL_SIGH", 84.0, 77.5, 9.5, -7.2, 100.0, 6.5, 14.0, 8, 3, 8, 98.0, 95.0)
    rec2 = eng.update_after_session("RESONANCE_BREATHING", 77.5, 71.8, 6.5, -6.8, 100.0, 5.7, 13.0, 6, 5, 9, 99.0, 96.0)
    assert rec2.converged is True
    assert eng.shannon_entropy() < 0.25
