# AuraLoop: Methodology, Conversational Design & Bayesian Update Logic

## 1. Executive Summary
AuraLoop solves the open-loop limitation of consumer wearables by treating autonomic state regulation as a sequential **Bayesian Multi-Armed Bandit / Micro-RCT problem**. In two 60-second closed loops, AuraLoop isolates the physiological root cause of elevated heart rate or fatigue and converges above the `85%` posterior confidence threshold.

## 2. Empirical Bayes Baseline & Multi-Modal Signal Processing
- **Packet Decoding & Malik Filtering**: Ingests raw BLE GATT notifications (`0x2A37`, DaFit `0xAB`, MoYoung `0xFEEA`, and mCube `0x20` byte[10]) or `pylsl` streams at 1 Hz, rejecting transient motion spikes (`>28 BPM` step) via a 5-beat moving-median filter.
- **Empirical Bayes Shrinkage**: Blends the Indian normative resting heart rate prior (`72.0 +/- 8.5 BPM`, `k=5` pseudo-counts) with the user's deduplicated personal resting median over 12 valid beats:
  `Baseline_HR = (n / (n + 5)) * Median_HR + (5 / (n + 5)) * 72.0`
- **Multi-Modal HRV Proxy**: Derives inter-beat intervals (`IBI = 60000 / HR` ms) to compute live **RMSSD (ms)** and **Stress Index** alongside 5-point Savitzky-Golay HR slopes.

## 3. Conversational Framing & Pushback Memory
- **Initial Prior Calibration**: Maps subjective Stress (`09`), Relaxation (`10`), and live `HR Deviation` (`03`) into initial softmax priors over `H1` (Acute Sympathetic Stress), `H2` (Autonomic Fatigue Depletion), and `H3` (Regulated Baseline).
- **Pushback & Context Shift Handling**: `ClinicalConversationalAgent` maintains a 20-turn sliding memory window and detects two clinical intents:
  1. **Protocol Pushback** (e.g., *"switch protocol"*, *"too hard"*, *"no breathing"*): Immediately masks the rejected bandit arm and reroutes to the next highest Thompson+UCB1 protocol without losing session state.
  2. **Physical Context Shift** (e.g., *"just climbed stairs"*, *"had coffee"*): Protects the sensor-grounded baseline from verbal corruption and flags a guided seated recalibration.

## 4. 5D Gaussian Bayesian Belief Update & Bandit Scoring
- **Thompson Sampling + UCB1 Selection**: Each arm maintains Beta reward parameters `(alpha_k, beta_k)` updated by a 60/40 blend of objective HR reduction and perceived effectiveness (`14`). Arm selection combines a Thompson Beta draw (`45%`), Upper Confidence Bound exploration (`35%`), and hypothesis alignment bonus (`22%`).
- **Reliability-Weighted 5D Likelihood Update**: After each 60s loop, the 5D observation vector `x = [HR_Deviation, HR_Recovery_Trend, Response_Magnitude, Response_Latency, Stress_Minus_Relax]` updates log-posteriors weighted by sensor & adherence reliability `w in [0.30, 1.0]`:
  `log P(H_i | x) = log P(H_i) + w * log N(x | mu_i, sigma_i^2)`
- **Verified Two-Loop Convergence (`logs/convergence_log.csv`)**:
  - **Prior (Intake)**: `P(H1) = 74.5%`, `P(H2) = 21.8%`, `P(H3) = 3.7%` (`H = 0.992 bits`)
  - **Loop 01 (`PHYSIOLOGICAL_SIGH`, Pre 84.2 -> Post 77.8 BPM)**: `P(H1) = 99.1%`, `H = 0.081 bits` (Converged `>= 85%`)
  - **Loop 02 (`RESONANCE_BREATHING`, Pre 77.8 -> Post 71.9 BPM)**: `P(H1) = 99.9%`, `H = 0.011 bits` (Autonomic recovery verified)
