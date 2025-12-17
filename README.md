# UAV-Mobility: Multi-Model LSTM-Based Closed Loop Predictive Digital Twin Framework for 6G NTN

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/tensorflow-v2.4.0%2B-red)](https://https://www.tensorflow.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Authors:**  
Sawant Hrushikesh Rahul (IMT2023619)  
Satyam Ambi (IMT2023623)  
*December 17, 2025*

## Abstract

Non-Terrestrial Networks (NTNs) are foundational for 6G global connectivity, but high satellite/UAV dynamics challenge resource allocation. This framework empowers Digital Twins via predictive mobility modeling. Classical models (e.g., XGBoost) excel in open-loop (R² ≈0.92) but fail in closed-loop due to error drift. Our Multi-Model LSTM architecture uses sequence modeling to capture trajectory momentum, ensuring stability and real-time prediction for smarter 6G resource management.

## Key Features

- **Multi-Model LSTMs**: 4 independent models (one per UAV) for specialized, context-aware predictions (43 features: self + user coords).
- **Sequence Length**: 20 steps; MSE loss; Dropout 0.2.
- **Dataset**: >40k samples from RL simulation (4 UAVs, 20 users, 1 HAPS; IEEE DataPort: MADDPG/P2P-VFRL for AoI minimization).
- **Closed-Loop Stability**: Error damping via temporal memory, unlike XGBoost.

## Methodology
- **Proposed LSTM**: Evolves from monolithic to multi-model; gates retain velocity/momentum for smooth trajectories.
<img width="344" height="618" alt="image" src="https://github.com/user-attachments/assets/898a6ec8-f8d0-47ba-88bd-f411b8672cea" />


## Results

| Metric                  | Value    |
|-------------------------|----------|
| Overall Closed-Loop RMSE | 42.58 m |
| Overall Closed-Loop MAE | 18.12 m |
| Adjusted RMSE (Best 3 UAVs) | 20.98 m |

*Note*: UAV 1 outlier due to anomalous trajectory.

## Future Work

1. Refine MARL for superior resource allocation.
2. Integrate LSTM into high-fidelity closed-loop DT for autonomous decisions.
3. Simulate/validate diverse scenarios pre-deployment.

## Conclusion

Developed predictive mobility framework for 6G NTN Digital Twins. Multi-Model LSTM resolves closed-loop instability, enabling proactive resource management.

## References

1. Maryam Ansarifard, "MADDPG and P2P-VFRL for minimizing AoI in NTN network", IEEE Dataport, 2022.
2. H. Al-Hraishawi et al., "Digital Twin for Enhanced Resource Allocation in 6G NTN", IEEE Commun. Mag., vol. 63, no. 3, 2025.
(Full list in the report)

