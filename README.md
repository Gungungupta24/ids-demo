---
title: IDS Dashboard
emoji: 🛡️
colorFrom: red
colorTo: green
sdk: docker
app_port: 7860
pinned: false
short_description: Network intrusion detection with RF, DNN, RNN, LSTM, Light GRU
---

# IDS Dashboard

Intrusion-detection models (Random Forest, DNN, RNN, LSTM, Light GRU) trained on CIC-IDS2017,
CICIoT2023 and IDS-2025 (CSE-CIC-IDS2018), for binary and multi-class detection.

* **Detect attacks** - upload a CICFlowMeter flow CSV or use sample test traffic
* **Live simulation** - unseen test flows replayed one by one with live detection
* **Model comparison** - accuracy tables, confusion matrices, training curves, novelty experiments

The sample traffic is a 3,000-flow slice of each test split (never seen during training).
