# AuraLoop — 5-Slide Clinical Neurophysiology Pitch Deck

## Slide 1: Clinical Problem & Gap
- Static consumer wearables log passive averages without testing autonomic responsiveness to perturbation.
- Subjective intake alone cannot separate acute sympathetic stress (H1) from autonomic fatigue/depletion (H2) or a regulated baseline (H3).
- AuraLoop closes the loop with live BLE heart rate telemetry, 60s micro-RCTs, and >= 85% Bayesian convergence in >= 2 loops.

## Slide 2: End-to-End System Architecture
- Edge: AuraLoopBridge (Kotlin + mcube-sdk.aar) & simulator over REST /ingest, WS /ws/telemetry, TCP :8001, and LSL.
- Backend: FastAPI (:8000) with O(1) deque(maxlen=300) ring buffer & Pydantic v2 validation.
- Math & Decision: Strict 14-parameter extractor anchored to Indian normative HRV cohorts + Discrete Bayes + Thompson/UCB1 Bandit.
- UI & Agent: 3-column Nothing-inspired Streamlit Command Center + gpt-6-luna Responses API agent.

## Slide 3: Strict 14-Parameter Lock & Bayesian/Bandit Math
- Group A (8): Current HR, Baseline HR, HR Deviation, HR Trend/Slope, HR Stability (inverse MAD), HR Recovery Trend, Signal Quality, Baseline Quality.
- Group B (6): Subjective Stress (1-10), Subjective Relaxation (1-10), Adherence (0-100%), Response Magnitude, Response Latency, Perceived Effectiveness (1-10).
- Log-space Gaussian likelihoods minimize Shannon Entropy H while Thompson Sampling & UCB1 optimize protocol selection.

## Slide 4: Two-Way gpt-6-luna Conversational Design
- OpenAI Responses API (gpt-6-luna) with previous_response_id stateful memory and clinical instructions.
- Autonomous tool calling + explicit pushback handling (blocking unwanted arms and re-routing in real time) + deterministic offline fallback.

## Slide 5: Live 2-Loop Convergence Results
- Verified 2-loop convergence >= 85% logged to logs/convergence_log.csv in < 25 ms total compute time.
- Full pytest suite and end-to-end closed-loop CLI verifier passing.
