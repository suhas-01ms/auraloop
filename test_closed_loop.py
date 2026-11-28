import os
import time
import pandas as pd
from agent import ConversationalAgent
from bayes_engine import BayesianBiometricEngine
from stream_ingest import MultiProtocolStreamHub


def run_2_loop_verification() -> None:
    t_start = time.perf_counter()
    log_csv = os.path.join("logs", "convergence_log.csv")
    if os.path.exists(log_csv):
        os.remove(log_csv)

    hub = MultiProtocolStreamHub(auto_start_daemons=False, seed=42)
    engine = BayesianBiometricEngine(log_path=log_csv)
    agent = ConversationalAgent()

    turn1 = agent.handle_turn("I feel super stressed, heart racing, hard to calm down.", engine)
    assert turn1["prescribed_intervention"] is not None

    turn2 = agent.handle_turn("I can't stand up right now, give me something else seated.", engine)
    arm_loop1 = turn2["prescribed_intervention"]["intervention_id"]
    print(f"[Pushback] Blocked: {turn2['blocked_arms']} | Re-routed Arm: {arm_loop1}")

    hub.simulate_state_window(state="recovery", subjective_stress=5.0, subjective_relax=7.0)
    params_loop1 = hub.get_14_parameters()
    res1 = engine.update_beliefs(params_14=params_loop1, intervention_id=arm_loop1)
    agent.summarize_loop_update(res1, engine)
    print(
        f"[Loop 1] Top={res1['top_hypothesis']} ({res1['top_probability']*100:.1f}%) | "
        f"Entropy={res1['entropy_post']:.3f} bits | Latency={res1['processing_latency_ms']:.2f} ms"
    )

    sel2 = engine.select_intervention(method="thompson", blocked_arms=agent.blocked_arms)
    arm_loop2 = sel2["intervention_id"]
    hub.simulate_state_window(state="recovery", subjective_stress=3.0, subjective_relax=9.0)
    params_loop2 = hub.get_14_parameters()
    res2 = engine.update_beliefs(params_14=params_loop2, intervention_id=arm_loop2)
    agent.summarize_loop_update(res2, engine)
    print(
        f"[Loop 2] Top={res2['top_hypothesis']} ({res2['top_probability']*100:.1f}%) | "
        f"Converged={res2['converged']} | Latency={res2['processing_latency_ms']:.2f} ms"
    )

    assert res2["converged"], f"Expected convergence >= 85%, got {res2['top_probability']*100:.1f}%"
    assert os.path.isfile(log_csv)
    df_log = pd.read_csv(log_csv)
    assert len(df_log) == 2
    print(f"[CSV Log] Verified {len(df_log)} rows written to {log_csv} in {(time.perf_counter()-t_start)*1000:.1f} ms total.")
    print("=== ALL 2-LOOP CLOSED-LOOP VERIFICATION CHECKS PASSED ===")


if __name__ == "__main__":
    run_2_loop_verification()
