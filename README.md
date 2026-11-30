# AuraLoop: Autonomous Closed-Loop Conversational AI & Bayesian Biometric Experimentation Engine

## 1. System Architecture Diagram

`mermaid
flowchart LR
    BLE[Wristband BLE GATT] -->|1 Hz JSON| EXT[14-Param Extractor + RMSSD/HRV]
    LSL[pylsl LSL Stream] -->|pylsl Sample| EXT
    REST[FastAPI REST & WebSocket] -->|WebSocket/TCP| EXT
    EXT -->|Metrics 01-08 + RMSSD| BAYES[5D Bayesian Updater]
    BAYES -->|Posteriors & Entropy| MAB[Thompson + UCB1 Bandit]
    MAB -->|60s Micro-Intervention| LLM[Clinical LLM Agent]
    LLM <-->|Priors 09-10 & Pushback| UI[Streamlit Live Console]
    UI -->|Pre/Post Deltas 11-14| BAYES
`

## 2. Quick Start
- Launch Console: streamlit run auraloop_v2.py
- Launch FastAPI Bridge: uvicorn api_bridge:app --host 127.0.0.1 --port 8000
