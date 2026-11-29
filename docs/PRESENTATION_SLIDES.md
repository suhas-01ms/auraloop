# AuraLoop: 10-Slide Pitch & Technical Evaluation Presentation

---

### SLIDE 1: Title & Executive Hook
- **Title**: AuraLoop: Autonomous Closed-Loop Conversational AI & Bayesian Biometric Experimentation Engine
- **Subtitle**: Closing the Loop on Wearable Autonomic Regulation
- **Problem Statement**: Problem Statement 2 (Biometric Wellness & Neuro-Monitoring)
- **Key Message**: Transforming passive wearable telemetry into active, N-of-1 Bayesian micro-randomized controlled trials.

---

### SLIDE 2: The Core Problem: The Open-Loop Flaw
- **Today's Wearables are Open-Loop**: They log heart rate, display post-session scores ("Stress: 78/100"), and leave the user alone to guess what went wrong.
- **The Consequence**: Wearables cause cognitive overload and anxiety rather than autonomic recovery.
- **The AuraLoop Solution**: An active learner that continuously senses, hypothesizes root causes, prescribes 60-second micro-interventions, measures effect sizes, and updates confidence until resolved.

---

### SLIDE 3: Hardware Decoding: Real mCube MSFP1045 Packets
- **Hardware Integration**: Real mCube MSFP1045 wristband + Standard BLE SIG `0x2A37` watches (Fire-Boltt, Polar, Garmin).
- **GATT Protocol Extraction**: Master Service `0xCC00`, Characteristic `0xCC04`, Header `0x20`, Byte Index `10` containing raw decimal HR.
- **Protocol Discovery**: Reverse-engineered `mcube-sdk.aar` to isolate vendor commands (`[0x06, 0x01]` and `[0xAB..0x31]`) and blocked the static `0x4B` (75 BPM) hardware status frame on `FD02`.
- **Engineering Reliability**: Out-of-process Python BLE daemon using atomic file swaps to eliminate Windows WinRT COM deadlocks.

---

### SLIDE 4: The Strict 14-Parameter Clinical Surface
- **Group A (Telemetry - 8)**:
  01. Current Heart Rate (BPM)
  02. Baseline Heart Rate (BPM)
  03. HR Deviation (BPM & Indian Normative Z-Score)
  04. HR Trend / Slope (Savitzky-Golay $dHR/dt$)
  05. HR Stability (Inverse MAD %)
  06. HR Recovery Trend (Deceleration slope)
  07. Signal Quality (SQI %)
  08. Baseline Quality (%)
- **Group B (Session & Subjective - 6)**:
  09. Subjective Stress Rating (1–10)
  10. Subjective Relaxation Rating (1–10)
  11. Intervention Adherence (%)
  12. Response Magnitude ($Pre - Post\text{ HR}$)
  13. Response Latency (Seconds to sustained drop)
  14. Perceived Effectiveness (Bandit reward update)

---

### SLIDE 5: The Math: 5D Bayesian Belief Updating
- **3 Competing Root Causes**:
  - $H_1$: Acute Sympathetic Stress
  - $H_2$: Autonomic Fatigue Depletion
  - $H_3$: Regulated Homeostatic Baseline
- **Indian Clinical Population Calibration**: Grounded in PMC13318826 & PMC11163259 normative adult data ($72.0 \pm 8.5\text{ BPM}$).
- **Likelihood Equation**: 5D multivariate Gaussian evaluation over $[\Delta HR_{\text{dev}}, \text{Slope}_{\text{rec}}, \text{Mag}, \text{Lat}, \text{Diff}]$.
- **Tempering**: Likelihoods tempered by signal reliability $w_{\text{rel}} = f(\text{SQI}, \text{BQ}, \text{Adherence})$.

---

### SLIDE 6: Multi-Armed Bandit Experimentation (micro-RCT)
- **Thompson Sampling + UCB1 Composite Scoring**:
  $$\text{Score}_a = 0.45 \cdot \theta_a + 0.35 \cdot \text{UCB}_a + 0.22 \cdot \text{AlignmentBonus}$$
- **4 Evidence-Based 60-Second Interventions**:
  1. Cyclic Physiological Sigh (Apical lung stretch -> rapid vagal deceleration)
  2. 0.1 Hz Resonance Pacing (Baroreceptor synchronization)
  3. Somatic Decompression (Motor sympathetic tension release)
  4. 4-4-4-4 Cadence Stabilization (Homeostatic steady-state check)
- **Information Gain**: Each intervention minimizes Shannon Entropy $H(P)$.

---

### SLIDE 7: Trained Conversational Guide (`gpt-6-luna`)
- **Responses API Integration**: Stateful `previous_response_id` continuity and structured turn parsing.
- **Empathetic Clinical Persona**: Reassuring, medically observant, and focused on patient agency.
- **Strict Clinical Safety**:
  - Strictly zero emojis.
  - Never fabricates or manually alters sensor baselines.
  - Handles pushback by rerouting to the next-best Bandit arm.
  - Explains physiological causes (caffeine adenosine block vs. stairs oxygen debt).

---

### SLIDE 8: Industrial-Minimalist Medical Workstation
- **Design Philosophy**: Nothing Tech aesthetic merged with precision clinical instrumentation.
- **Palette**: Warm Alabaster (`#F5F5F2`), Pure White (`#FFFFFF`), Deep Obsidian (`#111111`), Signal Red (`#D71921`), Clinical Sage (`#0F766E`).
- **Zero-Flicker Architecture**: `@st.fragment(run_every="1s")` confines fast live polling strictly to read-only metrics, guaranteeing interactive chat inputs and buttons never stutter or lose focus.
- **Linear Oscilloscope**: Eliminates cubic-spline overshoot to maintain true physiological waveforms.

---

### SLIDE 9: Convergence Proof & Audit Trail
- **Two-Loop Convergence Guarantee**:
  - Prior (Loop 00): $P(H_1) = 54.2\%, H = 1.412\text{ bits}$
  - Loop 01: $P(H_1) = 76.8\%, H = 0.984\text{ bits}$
  - Loop 02: $P(H_1) = 88.4\% \ge 85\%$ (**CONVERGED**), $H = 0.548\text{ bits}$
- **Full Traceability**: All micro-RCT deliberations, pre/post deltas, and likelihood evaluations are logged to `logs/convergence_log.csv`.

---

### SLIDE 10: Summary of Deliverables & Live Demo
- **Deliverables Completed**:
  1. Source code & implementation repository (`auraloop_v2.py`, `auraloop_core_v2.py`)
  2. Data flow & architecture diagrams (`docs/architecture.png`, `docs/architecture.mmd`)
  3. Convergence performance audit log (`logs/convergence_log.csv`)
  4. End-to-end working prototype with live BLE and Virtual mCube feeds
  5. Technical whitepaper (`docs/PROJECT_REPORT.md`) & Slide Deck (`docs/PRESENTATION_SLIDES.md`)
- **Ready for Live Evaluation!**
