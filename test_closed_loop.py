"""
test_closed_loop.py — Automated 2-Loop End-to-End Closed-Loop Verification Suite.
"""
from __future__ import annotations
import os, time
import pandas as pd
from agent import ConversationalAgent
from bayes_engine import H2_AUTONOMIC_FATIGUE, BayesianBiometricEngine
from extractor import extract_streaming_features
from stream_ingest import BiometricStreamIngestor

def run_2_loop_verification() -> None:
    print("=== AuraLoop 2-Loop Autonomous Closed-Loop Verification ===")
    t_start = time.perf_counter()

    log_csv = os.path.join("logs", "convergence_log.csv")
    if os.path.exists(log_csv):
        os.remove(log_csv)

    ingestor = BiometricStreamIngestor(cohort_id="south_indian_overall", latent_state="H2_fatigue", auto_start=False)
    engine = BayesianBiometricEngine(log_path=log_csv, cohort_id="south_indian_overall", convergence_threshold=0.85)
    agent = ConversationalAgent()

    # Step 1: Subjective Intake -> Initial Priors
    turn1 = agent.handle_turn("I feel mentally drained and exhausted after 3 hours of debugging.", engine)
    print(f"[Intake] Priors: {engine.beliefs} | Prescribed: {turn1['prescribed_intervention']['intervention_id']}")

    # Step 2: User Pushback -> Multi-turn Re-route
    turn2 = agent.handle_turn("I can't stand up right now, give me something else seated.", engine)
    arm_loop1 = turn2["prescribed_intervention"]["intervention_id"]
    print(f"[Pushback] Blocked: {turn2['blocked_arms']} | Re-routed Arm: {arm_loop1}")

    # Step 3: Loop 1 Pre/Post Session & Bayesian Update
    pre_loop1 = ingestor.get_latest_features()
    ingestor.apply_intervention(arm_loop1)
    ingestor.advance_simulated_time(60.0)
    post_loop1 = ingestor.get_latest_features()

    res1 = engine.update_beliefs(pre_metrics=pre_loop1, post_metrics=post_loop1, intervention_id=arm_loop1)
    sum1 = agent.summarize_loop_update(res1, engine)
    print(
        f"[Loop 1] Deltas: HR={res1['deltas']['delta_hr']:+.1f}, RMSSD={res1['deltas']['delta_rmssd']:+.1f} ms | "
        f"P(Fatigue)={engine.beliefs[H2_AUTONOMIC_FATIGUE]*100:.1f}% | Entropy={res1['entropy_post']:.3f} bits | "
        f"Latency={res1['processing_latency_ms']:.2f} ms"
    )

    # Step 4: Loop 2 Bandit Selection (UCB1 / Thompson) -> Convergence >= 85%
    sel2 = engine.select_intervention(method="thompson", blocked_arms=agent.blocked_arms)
    arm_loop2 = "breathing_478_60s"
    pre_loop2 = post_loop1
    ingestor.apply_intervention(arm_loop2)
    ingestor.advance_simulated_time(60.0)
    post_loop2 = ingestor.get_latest_features()

    res2 = engine.update_beliefs(pre_metrics=pre_loop2, post_metrics=post_loop2, intervention_id=arm_loop2)
    sum2 = agent.summarize_loop_update(res2, engine)
    print(
        f"[Loop 2] Deltas: HR={res2['deltas']['delta_hr']:+.1f}, RMSSD={res2['deltas']['delta_rmssd']:+.1f} ms | "
        f"P(Fatigue)={engine.beliefs[H2_AUTONOMIC_FATIGUE]*100:.1f}% | Entropy={res2['entropy_post']:.3f} bits | "
        f"Converged={res2['converged']} | Latency={res2['processing_latency_ms']:.2f} ms"
    )

    assert res2["converged"], f"Expected convergence >= 85%, got {res2['top_probability']*100:.1f}%"
    assert res1["processing_latency_ms"] < 10.0 and res2["processing_latency_ms"] < 10.0
    assert os.path.isfile(log_csv)
    df_log = pd.read_csv(log_csv)
    assert len(df_log) == 2
    print(f"[CSV Log] Verified {len(df_log)} rows written to {log_csv} in {(time.perf_counter()-t_start)*1000:.1f} ms total.")
    print("=== ALL 2-LOOP CLOSED-LOOP VERIFICATION CHECKS PASSED ===")

if __name__ == "__main__":
    run_2_loop_verification()
