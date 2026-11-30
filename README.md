# AuraLoop: Autonomous Closed-Loop Conversational AI and Bayesian Biometric Experimentation Engine

AuraLoop transforms passive wearable telemetry into an active, closed-loop **Bayesian Multi-Armed Bandit / Micro-RCT engine**. Rather than displaying static post-session scores, AuraLoop continuously ingests live 1 Hz optical PPG heart rate packets via **Direct Windows BLE GATT**, **Lab Streaming Layer (`pylsl`)**, or **FastAPI REST/WebSockets**, formulates a probabilistic hypothesis over autonomic root causes, prescribes a 60-second micro-intervention via **Thompson Sampling + UCB1**, and updates posterior beliefs until Shannon entropy converges (`P >= 85%`).

---

## 1. System Architecture Diagram

```mermaid
flowchart LR
    subgraph Stream_Layer ["1. Real-Time Biometric Stream Layer"]
        BLE["Direct BLE GATT Daemon\n(Fire-Boltt 039 / 0x2A37 / mCube 0x20)"]
        LSL["Lab Streaming Layer\n(pylsl StreamInlet)"]
        API["FastAPI REST & WebSocket Bridge\n(:8000 /ingest & /ws/telemetry)"]
    end

    subgraph Feature_Engine ["2. Multi-Modal Feature Extractor"]
        FILT["Malik 5-Beat Moving Median\n& Savitzky-Golay Slope Filter"]
        BASE["Empirical Bayes Baseline\n(Indian Norm 72.0 +/- 8.5 BPM Blend)"]
        EXTR["Strict 14-Parameter Clinical Ledger\n+ Derived RMSSD (HRV) & Stress Index"]
    end

    subgraph Bayesian_Core ["3. Discrete Bayesian & Bandit Core"]
        PRIOR["Subjective Prior Mapper\n(Stress 09 & Relaxation 10 + HR Dev)"]
        LIK["5D Gaussian Log-Likelihood Updater\nPosteriors: P(H1), P(H2), P(H3)"]
        MAB["Thompson Sampling + UCB1\nMulti-Armed Bandit Selector"]
    end

    subgraph Closed_Loop_UI ["4. Conversational AI & Clinical Console"]
        AGENT["Clinical Conversational Agent\n(OpenAI / Ollama / Deterministic)\nMulti-Turn Memory & Pushback Rerouting"]
        UI["Streamlit 2-Stage Clinical Console\nStage 01: BLE Pairing Gate\nStage 02: 1 Hz Oscilloscope & Loop Deck"]
    end

    BLE -->|"1 Hz Atomic JSON"| FILT
    LSL -->|"pylsl Sample"| FILT
    API -->|"WebSocket / REST"| FILT
    FILT --> BASE --> EXTR
    EXTR -->|"Group A Metrics (01-08)\n+ RMSSD & Stress Index"| LIK
    UI <-->|"User Context & Pushback"| AGENT
    AGENT -->|"Prior Calibration"| PRIOR --> LIK
    LIK -->|"Posterior Beliefs & Shannon Entropy"| MAB
    MAB -->|"60s Micro-Intervention Arm"| AGENT
    UI -->|"Group B Session Deltas (11-14)"| LIK
```

---

## 2. Clean Repository Structure

| File / Path | Role |
| :--- | :--- |
| `auraloop_v2.py` | **Main Streamlit Application**: Stage 01 Hardware Pairing Gate + Stage 02 Real-Time Closed-Loop Console. |
| `auraloop_core_v2.py` | **Core Mathematical Engine**: Empirical Bayes Baseline, 14-Parameter + RMSSD Extractor, 5D Discrete Bayesian Updater, Thompson+UCB1 Bandit, and Conversational Agent. |
| `ble_daemon_v2.py` | **Real-Time Biometric Daemon**: Supports Direct BLE GATT (`--mac`), Lab Streaming Layer (`--lsl`), and 1 Hz Virtual mCube Carrier (`--virtual`). |
| `ble_scanner_v2.py` | **Isolated WinRT BLE Scanner**: Discovers live BLE advertisements and Windows-paired Bluetooth devices (`--json`). |
| `api_bridge.py` | **FastAPI REST & WebSocket Server**: Exposes `/ingest`, `/state`, `/chat`, `/session/complete`, `/export/convergence`, and `/ws/telemetry`. |
| `logs/convergence_log.csv` | **Convergence Deliverable Log**: Multi-loop audit trail recording pre/post HR deltas, posterior shifts, and Shannon entropy decay. |
| `docs/PRESENTATION_METHODOLOGY.md` | **Methodology & Presentation Brief**: Detailed breakdown of Bayesian equations, bandit scoring, and conversational framing. |
| `notebooks/AuraLoop_ClosedLoop_Verification.ipynb` | **Reproducible Verification Notebook**: Demonstrates 2-loop Bayesian convergence and entropy minimization. |

---

## 3. Strictly Locked 14-Parameter Clinical Ledger (+ Multi-Modal RMSSD)

### Group A: Real-Time Sensor & Baseline Parameters (01-08)
1. **01 ? Current Heart Rate (`current_hr`)**: Live Malik-filtered optical PPG beat-to-beat HR (BPM).
2. **02 ? Baseline Heart Rate (`baseline_hr`)**: Empirical Bayes shrinkage blending Indian clinical norm (`72.0 BPM`) with 12-beat personal resting median.
3. **03 ? HR Deviation (`hr_deviation`)**: Personal BPM shift (`Current - Baseline`) and Indian normative Z-score.
4. **04 ? HR Trend / Slope (`hr_trend`)**: 5-point Savitzky-Golay smoothed OLS slope (BPM/min).
5. **05 ? HR Stability (`hr_stability`)**: Inverse Median Absolute Deviation (`100 * (1 - MAD/Median)` %).
6. **06 ? HR Recovery Trend (`hr_recovery_trend`)**: Post-peak vagal deceleration slope during active 60s intervention (BPM/min).
7. **07 ? Signal Quality / Confidence (`signal_quality`)**: Cadence-weighted valid packet confidence (%).
8. **08 ? Baseline Quality (`baseline_quality`)**: Sample completeness and dispersion lock quality (%).
* **Bonus Multi-Modal Features**: Real-time derived **RMSSD (ms)** (root mean square of successive IBI differences) and **Baevsky Stress Index**.

### Group B: Subjective Intake & Closed-Loop Response Parameters (09-14)
9. **09 ? Subjective Stress Rating**: User self-report slider (`1-10`).
10. **10 ? Subjective Relaxation Rating**: User self-report slider (`1-10`).
11. **11 ? Intervention Adherence**: Completed fraction of the prescribed 60-second protocol (%).
12. **12 ? Response Magnitude**: Pre-session HR minus Post-session tail HR (`Delta BPM`).
13. **13 ? Response Latency**: Time in seconds until sustained `-2.0 BPM` autonomic deceleration (`>= 5s` streak).
14. **14 ? Perceived Intervention Effectiveness**: Post-loop user effectiveness rating (`1-10`).

---

## 4. Discrete Hypotheses & Multi-Armed Bandit Protocols

### Root-Cause Hypotheses
* **`H1` ? Acute Sympathetic Stress / Cognitive Overload**: Elevated tonic HR (`+7.5 BPM` mean deviation) with rapid vagal braking responsiveness (`-6.5 BPM/min` recovery slope).
* **`H2` ? Autonomic Fatigue Depletion**: Mild tonic elevation with blunted deceleration (`-1.0 BPM/min`) and delayed latency (`~44s`).
* **`H3` ? Regulated Homeostatic Baseline**: Resting HR aligned with baseline (`~0.0 BPM` deviation) and high beat-to-beat stability.

### Micro-Intervention Bandit Arms (60-Second Micro-RCTs)
* **`PHYSIOLOGICAL_SIGH`**: Double nasal inhale (2s + 1s) + slow 6s oral exhale (Targets `H1`).
* **`RESONANCE_BREATHING`**: 0.1 Hz resonance pacing ? 4s inhale / 6s exhale (Targets `H1`).
* **`SOMATIC_DECOMPRESSION`**: Progressive jaw/shoulder drop + panoramic gaze softening (Targets `H2`).
* **`CADENCE_GROUNDING`**: 4-4-4-4 box cadence stabilization (Targets `H3`).

---

## 5. Quick Start Commands

```powershell
# 1. Launch the Streamlit Closed-Loop Console (Stage 01 BLE Gate -> Stage 02 Console)
.\venv\Scripts\python.exe -m streamlit run auraloop_v2.py

# 2. (Optional) Launch the FastAPI REST + WebSocket Telemetry Server on :8000
.\venv\Scripts\python.exe -m uvicorn api_bridge:app --host 127.0.0.1 --port 8000

# 3. (Optional) Run Standalone BLE + Windows Paired Bluetooth Scanner
.\venv\Scripts\python.exe ble_scanner_v2.py
```
