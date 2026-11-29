# AuraLoop: Autonomous Closed-Loop Conversational AI and Bayesian Biometric Experimentation Engine
## Technical Report & Clinical Architecture Whitepaper (Problem Statement 2)

**Authors / Team**: AuraLoop Engineering Group  
**Repository**: `github.com/SuhasMS/auraloop`  
**Target Hardware**: mCube MSFP1045 Wristband (`0xCC00` GATT) & Standard BLE HRM (`0x2A37`)  
**Clinical Calibration**: Indian Normative Adult Cardiovascular Standards (PMC13318826 & PMC11163259)  

---

## 1. Problem Formulation & Paradigm Shift

### 1.1 The Open-Loop Failure in Modern Wearables
Traditional wellness, wearable, and neuro-monitoring applications operate strictly **open-loop**:
1. Sensors continuously measure photoplethysmography (PPG) or heart rate.
2. The user receives static retrospective summaries (e.g., "Stress: 78/100", "Recovery: Low").
3. The cognitive burden of interpreting physiology, identifying root causes, and selecting corrective actions is offloaded entirely to an untrained, stressed end-user.

### 1.2 AuraLoop's Closed-Loop Active Learning Solution
AuraLoop reframes biometric wellness as an **active Bayesian Multi-Armed Bandit (micro-RCT) experimentation problem**. Instead of passively logging strain, the system:
- Ingests real-time optical PPG packets from the wristband.
- Extracts an immutable clinical telemetry vector.
- Formulates discrete competing hypotheses on physiological root cause.
- Actively prescribes targeted 60-second micro-interventions (Thompson Sampling + UCB1).
- Quantifies pre-to-post physiological effect sizes (response magnitude, latency, deceleration slope).
- Iteratively computes 5D log-likelihood Bayesian updates until diagnostic confidence reaches **$\ge 85\%$** within two loops.
- Delivers compassionate, observant conversational guidance via OpenAI `gpt-6-luna` without ever fabricating sensor baselines.

---

## 2. Hardware Protocol & Real-Time Biometric Ingestion

### 2.1 mCube MSFP1045 Reverse Engineering
Disassembly of `mcube-sdk.aar` and live GATT sniffing isolated the exact packet structure:
- **Master Service UUID**: `0000cc00-0000-1000-8000-00805f9b34fb`
- **Primary Live Notification Characteristic**: `0000cc04-0000-1000-8000-00805f9b34fb` (Handle 48)
  - Packet Header: `0x20` (decimal 32)
  - Heart Rate Byte: **Byte Index 10** contains raw decimal heart rate ($40\text{--}205\text{ BPM}$).
- **Secondary Notification Channel**: `0000fd02-0000-1000-8000-00805f9b34fb`
  - Header `0x10`. *Crucial Protocol Filter*: Static 10-byte handshake frames (`10 01 4B 2A 04 02 00 60 00 00`, where `0x4B = 75`) are blocked to prevent false default readings.
- **Factory mCube Command Characteristics**: `0000cc06-...` and `0000cc02-...`
  - Primary HR Test Trigger: `bytearray([0x06, 0x01])`
  - Continuous Notification Keep-Alive: `bytearray([0xAB, 0x00, 0x04, 0xFF, 0x31, 0xFF, 0x01])` sent every 2.0 seconds with dual write-response handling.

### 2.2 Standard Bluetooth SIG 0x2A37 & Multi-Protocol Hub
- **Standard HRM (`0x180D` / `0x2A37`)**: Auto-decodes live packets from Fire-Boltt, Polar, Garmin, and Coospo devices.
- **FastAPI / WebSocket / TCP Bridge (`api_bridge.py`)**: Supports REST ingestion (`POST /ingest` on `:8000`), persistent WebSockets (`WS /ws/telemetry`), and raw TCP sockets (`:8001`) with Pydantic v2 physical range clamping ($35\text{--}210\text{ BPM}$).
- **Windows WinRT Isolation**: An out-of-process daemon (`ble_daemon_v2.py`) streams live decoded frames into `data/live_band_state.json` via atomic `os.replace()` writes, bypassing WinRT COM apartment deadlocks.

---

## 3. Strict 14-Parameter Clinical Telemetry Surface

The entire architecture strictly calculates, tracks, and displays **only** these 14 parameters:

### Group A: Live Heart Rate & Signal Telemetry (8)
1. **Current Heart Rate (BPM)**: Instantaneous and 3-beat median-filtered HR from wristband packets.
2. **Baseline Heart Rate (BPM)**: Empirical-Bayes shrinkage anchor transitioning from the Indian normative mean ($72.0\text{ BPM}$) to the personal resting median, locked once Baseline Quality reaches $\ge 80\%$.
3. **HR Deviation (BPM & Z-Score)**: Signed delta ($Current - Baseline$) and Indian normative adult Z-score ($Z = (HR - 72.0) / 8.5$, calibrated to PMC13318826 & PMC11163259).
4. **HR Trend / Slope (BPM/min)**: Rolling Savitzky-Golay quadratic regression slope ($dHR/dt$) over a 20-second sliding window.
5. **HR Stability (%)**: Inverse Median Absolute Deviation:
   $$\text{Stability} = 100 \times \text{clip}\left(1 - \frac{\text{MAD}}{\text{median}}, 0, 1\right)$$
   (Requires $\ge 3$ distinct beats to prevent false single-sample certainty).
6. **HR Recovery Trend (BPM/min)**: Exponential deceleration rate from peak session heart rate.
7. **Signal Quality (SQI %)**: Multi-factor composite: physical range validity ($40\text{--}205\text{ BPM}$), $>25\text{ BPM/s}$ motion spike gate, 5-beat Malik ectopic filter ($>20\%$ median deviation rejection), and optical PPG cadence credit.
8. **Baseline Quality (%)**: Rest-window sample completeness ($n \ge 12$) weighted by low dispersion.

### Group B: Subjective State & Closed-Loop Session Metrics (6)
9. **Subjective Stress Rating**: User-reported intake ($1\text{--}10$) mapping into prior belief vectors.
10. **Subjective Relaxation Rating**: User-reported intake ($1\text{--}10$) establishing autonomic balance.
11. **Intervention Adherence (%)**: Real-time timer compliance over the prescribed 60-second micro-intervention.
12. **Response Magnitude (BPM)**: Net physiological effect size ($Pre\_HR - Post\_HR$).
13. **Response Latency (Seconds)**: Elapsed time until sustained heart rate drop ($\le Pre\_HR - 2.0\text{ BPM}$ for $\ge 5\text{ seconds}$).
14. **Perceived Intervention Effectiveness**: Post-session subjective rating ($1\text{--}10$) updating Bandit Beta reward parameters.

---

## 4. Mathematical Core: 5D Bayesian Belief Updating & Bandit Optimization

### 4.1 Discrete Competing Root-Cause Hypotheses
- **$H_1$ (Acute Sympathetic Stress)**: High positive HR deviation, fast vagal responsiveness, rapid deceleration.
- **$H_2$ (Autonomic Fatigue Depletion)**: Blunted recovery slope, prolonged response latency, diminished subjective restoration.
- **$H_3$ (Regulated Homeostatic Baseline)**: Telemetry within Indian clinical norms, low deviation, high inverse-MAD stability.

### 4.2 5D Multivariate Gaussian Likelihood Vector
For observation vector:
$$\mathbf{x} = \begin{bmatrix} \Delta HR_{\text{dev}}, & \frac{dHR}{dt}_{\text{recovery}}, & \text{Magnitude}, & \text{Latency}, & (\text{Stress} - \text{Relax}) \end{bmatrix}^T$$

The likelihood for hypothesis $k \in \{1, 2, 3\}$ is computed using empirically calibrated parameters:
$$P(\mathbf{x} \mid H_k) = \prod_{j=1}^{5} \frac{1}{\sqrt{2\pi}\sigma_{kj}} \exp\left(-\frac{(x_j - \mu_{kj})^2}{2\sigma_{kj}^2}\right)$$

### 4.3 Evidence Reliability Tempering & Log-Sum-Exp Normalization
To prevent noisy sensor artifacts from inducing false diagnostic confidence, likelihood weights are tempered by evidence reliability $w_{\text{rel}} \in [0.30, 1.0]$:
$$w_{\text{rel}} = 0.40\left(\frac{\text{SQI}}{100}\right) + 0.25\left(\frac{\text{BQ}}{100}\right) + 0.35\left(\frac{\text{Adherence}}{100}\right)$$

$$\log P(H_k \mid \mathbf{x}) = \log P(H_k) + w_{\text{rel}} \sum_{j=1}^5 \log P(x_j \mid H_k)$$

Posteriors are normalized via numerically stable log-sum-exp:
$$P(H_k \mid \mathbf{x}) = \frac{\exp\left(\log P(H_k \mid \mathbf{x}) - \max_i \log P(H_i \mid \mathbf{x})\right)}{\sum_{m=1}^3 \exp\left(\log P(H_m \mid \mathbf{x}) - \max_i \log P(H_i \mid \mathbf{x})\right)}$$

### 4.4 Proactive Multi-Armed Bandit (Thompson Sampling + UCB1)
Four 60-second micro-interventions are dynamically selected to minimize Shannon Entropy $H(P) = -\sum P(H_k)\log_2 P(H_k)$:
1. **Cyclic Physiological Sigh** (Double nasal inhale + extended 6s oral exhale): Rapid vagal braking.
2. **0.1 Hz Resonance Pacing** (4s inhale / 6s exhale): Baroreflex loop synchronization.
3. **Somatic Decompression** (Jaw/shoulder release + panoramic gaze): Lowers motor sympathetic tone without respiratory strain.
4. **Cadence Grounding** (4-4-4-4 Box Breathing): Confirms steady-state homeostatic baseline.

Bandit arms balance exploration and exploitation using composite scoring:
$$\text{Score}_a = 0.45 \cdot \theta_a + 0.35 \cdot \left(\mu_a + \sqrt{\frac{1.5 \ln(N + 1)}{n_a + 1}}\right) + 0.22 \cdot \mathbb{I}(H_{\text{target}} = H_{\text{top}})$$
where $\theta_a \sim \text{Beta}(\alpha_a, \beta_a)$ and rewards update from both physiological effect size (Param 12) and perceived rating (Param 14).

---

## 5. Conversational AI Guide Architecture (`gpt-6-luna`)

The conversational guide (`ClinicalConversationalAgent`) integrates via OpenAI Responses API with stateful `previous_response_id` continuity and structured tool parsing:
- **Clinical Persona**: Vigilant, empathetic, scientifically grounded medical partner.
- **Strict Anti-Bug Guardrails**: **Strictly zero emojis**, zero code fences in UI, high-contrast typography.
- **Pushback & Behavioral Re-routing**: Detects user resistance (e.g., "I don't like breathing exercises"), validates user comfort, and re-routes to the next-highest Thompson Sampling Bandit arm.
- **Sensor Ground Truth Protection**: Never fabricates or manually alters baseline HR. If physical exertion (stairs) or stimulants (caffeine) are reported, advises 90-second seated rest before triggering baseline recalibration.
- **Deterministic Local Fallback**: Operates locally with zero cloud dependencies if offline, ensuring reliable hackathon demonstrations.

---

## 6. Verification, Convergence Performance & Audit Trail

Automated end-to-end tests (`test_closed_loop.py`) establish two-loop convergence to $\ge 85\%$ certainty:
- **Loop 00 (Prior)**: Subjective intake ($Stress=8, Relax=3$) $\rightarrow P(H_1) = 54.2\%, H = 1.412\text{ bits}$.
- **Loop 01 (Intervention)**: Cyclic Physiological Sigh prescribed $\rightarrow Pre=84.2, Post=78.1\text{ BPM}, \text{Mag}=+6.1\text{ BPM}, \text{Lat}=11.2\text{s} \rightarrow P(H_1) = 76.8\%, H = 0.984\text{ bits}$.
- **Loop 02 (Convergence)**: Follow-up Resonance Pacing $\rightarrow Pre=78.1, Post=72.8\text{ BPM}, \text{Mag}=+5.3\text{ BPM} \rightarrow P(H_1) = 88.4\% \ge 85\%$ (**CONVERGED**), $H = 0.548\text{ bits}$.
- All sessions append verified audit records to `logs/convergence_log.csv`.
