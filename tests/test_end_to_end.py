from __future__ import annotations

import math
import os
import sys
import tempfile

import numpy as np
import pandas as pd

# Ensure project root is importable when running `python tests/test_end_to_end.py`
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from agent import ConversationalAgent
from bayes_engine import HYPOTHESIS_IDS, BayesianBiometricEngine
from extractor import compute_welch_spectral_hrv, extract_biometrics
from stream_ingest import BiometricStreamIngestor


def run_end_to_end_verification() -> None:
    print("=== AuraLoop End-to-End 3-Loop Verification ===")

    with tempfile.TemporaryDirectory() as tmpdir:
        full_hrv_csv = os.path.join(tmpdir, "full_70_hrv_features.csv")
        conv_csv = os.path.join(tmpdir, "convergence_log.csv")

        # ------------------------------------------------------------------
        # 1. Verify Welch spectral fallback directly on a 35s IBI series
        # ------------------------------------------------------------------
        synth_ibi = 750.0 + 35.0 * np.sin(np.linspace(0, 8 * np.pi, 45))
        welch_out = compute_welch_spectral_hrv(synth_ibi)
        for key in ("HRV_LF", "HRV_HF", "HRV_LFHF"):
            assert key in welch_out and math.isfinite(welch_out[key]) and welch_out[key] > 0.0
        print(f"[PASS] Welch spectral fallback: {welch_out}")

        # ------------------------------------------------------------------
        # 2. Verify Conversational Agent symptom priors & pushback blocking
        # ------------------------------------------------------------------
        agent = ConversationalAgent(api_key="")  # Force deterministic offline path
        intake = agent.analyze_message(
            user_text="My heart is racing before a deadline and I can't stand up right now.",
            current_priors={h: 1.0 / 3.0 for h in HYPOTHESIS_IDS},
            blocked_actions=[],
            has_started_loop=False,
        )
        prior_sum = sum(intake["priors"].values())
        assert abs(prior_sum - 1.0) < 1e-3, f"Priors must sum to 1.0, got {prior_sum}"
        assert "A3_hydration_stretch" in intake["newly_blocked"], "Expected A3 to be blocked!"
        blocked_actions = list(intake["newly_blocked"])
        print(f"[PASS] Intake priors={intake['priors']} | blocked={blocked_actions}")

        # ------------------------------------------------------------------
        # 3. Initialize Sliding-Window Ingestor & Bayesian Engine
        # ------------------------------------------------------------------
        ingestor = BiometricStreamIngestor(
            primary_window_sec=45.0,
            ust_window_sec=15.0,
            step_sec=5.0,
            sampling_rate=250,
            source_mode="simulator",
            latent_state="H1_stress",
            auto_start=True,
            seed=7,
        )
        engine = BayesianBiometricEngine(log_path=conv_csv, seed=7)
        engine.set_priors(intake["priors"])

        try:
            buf = ingestor.get_buffer_status()
            assert buf["primary_fill_pct"] >= 99.0, f"Buffer should be prewarmed: {buf}"

            baseline_snap = ingestor.get_sliding_windows()
            pre_metrics = extract_biometrics(
                ppg_signal=baseline_snap["primary_ppg"],
                ust_ppg_signal=baseline_snap["ust_ppg"],
                sampling_rate=baseline_snap["sampling_rate"],
                capture_label="baseline",
                window_start_ts=baseline_snap["window_start_ts"],
                window_end_ts=baseline_snap["window_end_ts"],
                log_path=full_hrv_csv,
            )
            required_keys = {
                "Mean_IBI", "HR", "HRV_RMSSD", "HRV_SDNN",
                "HRV_LF", "HRV_HF", "HRV_LFHF", "HRV_CSI", "HRV_CVI",
            }
            assert required_keys.issubset(pre_metrics.keys())
            for k, v in pre_metrics.items():
                assert math.isfinite(v), f"Non-finite baseline metric {k}={v}"
            print(f"[PASS] Baseline metrics: {pre_metrics}")

            pre_bounds = (baseline_snap["window_start_ts"], baseline_snap["window_end_ts"])
            initial_entropy = engine.shannon_entropy(engine.posteriors)

            # ------------------------------------------------------------------
            # 4. Run 3 Autonomous Closed-Loop Iterations
            # ------------------------------------------------------------------
            for loop_idx in range(1, 4):
                decision = engine.select_next_intervention(blocked_actions=blocked_actions)
                action_id = decision["action"]
                assert action_id not in blocked_actions, f"Selected blocked action {action_id}!"

                ingestor.apply_intervention(action_id)
                ingestor.advance_simulated_time(45.0)

                post_snap = ingestor.get_sliding_windows()
                post_metrics = extract_biometrics(
                    ppg_signal=post_snap["primary_ppg"],
                    ust_ppg_signal=post_snap["ust_ppg"],
                    sampling_rate=post_snap["sampling_rate"],
                    capture_label=f"loop_{loop_idx}_post_{action_id}",
                    window_start_ts=post_snap["window_start_ts"],
                    window_end_ts=post_snap["window_end_ts"],
                    log_path=full_hrv_csv,
                )
                for k, v in post_metrics.items():
                    assert math.isfinite(v), f"Non-finite post metric {k}={v}"

                post_bounds = (post_snap["window_start_ts"], post_snap["window_end_ts"])
                res = engine.update_beliefs(
                    action=action_id,
                    pre_metrics=pre_metrics,
                    post_metrics=post_metrics,
                    pre_window_bounds=pre_bounds,
                    post_window_bounds=post_bounds,
                    eig_bits=decision["eig_bits"],
                    thompson_sample=decision["thompson_sample"],
                )

                post_sum = sum(res["posteriors"].values())
                assert abs(post_sum - 1.0) < 1e-6, f"Posteriors must sum to 1.0, got {post_sum}"
                print(
                    f"[PASS] Loop {loop_idx}: action={action_id} | "
                    f"deltas={res['deltas']} | top={res['top_hypothesis']} "
                    f"({res['top_probability']*100:.1f}%) | H={res['entropy_post']:.4f}"
                )

                # Multi-turn pushback test after Loop 1
                if loop_idx == 1:
                    pushback = agent.analyze_message(
                        user_text="Actually, I can't close my eyes right now.",
                        current_priors=engine.posteriors,
                        blocked_actions=blocked_actions,
                        has_started_loop=True,
                    )
                    assert "A2_sensory_rest" in pushback["newly_blocked"]
                    blocked_actions.extend(pushback["newly_blocked"])
                    print(f"[PASS] Dynamic multi-turn pushback blocked: {blocked_actions}")

                pre_metrics = post_metrics
                pre_bounds = post_bounds

            # ------------------------------------------------------------------
            # 5. Validate CSV Logs & Convergence Telemetry
            # ------------------------------------------------------------------
            hrv_df = pd.read_csv(full_hrv_csv)
            conv_df = pd.read_csv(conv_csv)
            assert len(hrv_df) == 4, f"Expected 4 HRV rows (1 baseline + 3 loops), got {len(hrv_df)}"
            assert len(hrv_df.columns) >= 40, f"Expected ~70 HRV columns, got {len(hrv_df.columns)}"
            assert len(conv_df) == 3, f"Expected 3 convergence rows, got {len(conv_df)}"

            final_entropy = engine.shannon_entropy(engine.posteriors)
            print(
                f"[PASS] Logged {len(hrv_df.columns)} HRV columns | "
                f"Entropy: {initial_entropy:.4f} -> {final_entropy:.4f} bits"
            )
            print("=== ALL END-TO-END CHECKS PASSED ===")
        finally:
            ingestor.stop()


if __name__ == "__main__":
    run_end_to_end_verification()