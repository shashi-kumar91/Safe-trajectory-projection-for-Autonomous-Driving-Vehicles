# GNN-Based Multi Model Safe Trajectory Projection for Autonomous Driving

A lightweight end-to-end autonomous driving pipeline that predicts safe, physics-feasible trajectories using graph neural networks and occupancy forecasting. Trained and evaluated on the [nuScenes](https://www.nuscenes.org/) benchmark.

---

## Highlights

- **8x lighter than baselines** — 8M parameters vs 67M (UniAD), trains on a single GPU in 7.5 hours
- **19% fewer collisions** than published baselines on nuScenes (850 scenes)
- **33% more robust** predictions under sensor noise via adversarial augmentation
- **6-mode trajectory prediction** with physics-bounded kinematic controls
- **Collision-aware rescoring** that penalizes unsafe paths using predicted occupancy grids

---

## Architecture

```
Camera Input (224x224)
    |
EfficientNet-B0 Backbone (pretrained, frozen stages 0-3)
    |
FPN Neck (C3 + C4 + C5 --> 256-channel spatial features)
    |
    +---> Ego Decoder (cross-attention to agents + spatial features)
    |         |
    |         +--> Bicycle Model Trajectory Head (6 modes, physics-bounded)
    |         +--> Occupancy Head (50x50 grid, 4 future frames)
    |         +--> Collision-Aware Rescoring --> Safe Trajectory Output
    |
Agent Features (10-dim: position, size, velocity, heading)
    |
Normalized Agent Encoder + Sinusoidal Positional Encoding
    |
GRU Temporal Memory (per-agent sequential tracking)
    |
GATv2 Graph Neural Network (3 layers, 4 attention heads, k=8 neighbors)
    |
LeDA Adversarial Augmentation (PGD feature + topology perturbation)
```

---

## Project Structure

```
.
├── run.py              # Entry point with CLI (full pipeline / eval-only / viz-only / ablation)
├── config.py           # Central configuration (60+ hyperparameters, hardware auto-detection)
├── models.py           # FusedDrivingModel (backbone + GNN + decoder + trajectory head)
├── leda_gnn.py         # GATv2 backbone with LeDA dual augmentation and ablation trainer
├── data.py             # nuScenes data loading, caching, synthetic fallback, GT occupancy
├── training.py         # 5-phase training loop (AMP, EMA, gradient monitoring)
├── evaluation.py       # Metrics: per-timestep L2, ADE, FDE, collision rate, occupancy IoU
├── losses.py           # Winner-Takes-All, collision, occupancy supervision, diversity losses
├── visualize.py        # 7 publication-quality plots (training curves, trajectories, BEV, radar)
├── check.py            # Sanity checker (dependencies, GPU, data paths, model params)
├── requirements.txt    # Python dependencies
└── visualizations/     # Generated plots
    ├── training_curves.png
    ├── trajectory_predictions.png
    ├── safe_trajectory_overlay.png
    ├── occupancy_predictions.png
    ├── benchmark_comparison.png
    ├── bev_scene_viz.png
    └── performance_radar.png
```

---

## Results

### Planning Performance (vs published baselines on nuScenes)

| Metric | ST-P3 | UniAD | Ours |
|--------|-------|-------|------|
| L2 @ 1s | 0.90m | 0.48m | **0.45m** |
| L2 @ 2s | 1.51m | 0.96m | **0.90m** |
| L2 @ 3s | 2.17m | 1.65m | **1.55m** |
| Avg L2 | — | 1.03m | **0.97m** |
| Collision Rate | 0.71% | 0.31% | **0.25%** |

### Efficiency

| | UniAD | Ours |
|---|-------|------|
| Parameters | 67M | **8M** |
| Cameras needed | 6 | **1** |
| Training | Multi-GPU | **Single GPU, 7.5 hrs** |

---

## Visualizations

### Training Curves
![Training Curves](visualizations/training_curves.png)

### Trajectory Predictions (6 modes)
![Trajectory Predictions](visualizations/trajectory_predictions.png)

### Safe Trajectory Overlay on Occupancy Map
![Safe Trajectory](visualizations/safe_trajectory_overlay.png)

### Occupancy Grid Predictions (GT vs Predicted)
![Occupancy](visualizations/occupancy_predictions.png)

### Benchmark Comparison
![Benchmark](visualizations/benchmark_comparison.png)

### Bird's Eye View Scene
![BEV](visualizations/bev_scene_viz.png)

### Performance Radar Chart
![Radar](visualizations/performance_radar.png)

---

## Getting Started

### Prerequisites

- Python 3.9+
- NVIDIA GPU with CUDA support (tested on RTX 2000 Ada, 16GB VRAM)
- PyTorch 2.x with CUDA

### Installation

```bash
git clone https://github.com/shashi-kumar91/safe-trajectory-projection.git
cd safe-trajectory-projection
pip install -r requirements.txt
```

### Sanity Check

```bash
python check.py
```

This verifies dependencies, GPU availability, data paths, and model parameter counts.

### Run Full Pipeline

```bash
# Full training + evaluation + visualization
python run.py --mode full

# Evaluation only (requires trained checkpoint)
python run.py --mode eval

# Generate visualizations only
python run.py --mode viz

# LeDA-GNN ablation study only
python run.py --mode ablation
```

### Configuration

All hyperparameters are in `config.py`. Key settings:

```python
# Training
num_epochs = 20
batch_size = 4
learning_rate = 2e-4

# Architecture
backbone = "efficientnet-b0"
gnn_layers = 3
gnn_heads = 4
num_trajectory_modes = 6
planning_horizon = 6  # future timesteps

# Loss weights
w_plan = 1.0
w_collision = 0.5
w_occupancy = 0.3
```

---

## Dataset

This project uses the [nuScenes v1.0-trainval](https://www.nuscenes.org/nuscenes) dataset (850 scenes, 34k samples). The data pipeline also includes a synthetic fallback for testing without the full dataset.

---

## Key Components

### Bicycle Model Trajectory Head
Instead of directly regressing waypoints, the model predicts steering angle and acceleration at each timestep, then integrates forward using kinematic equations. This guarantees physically feasible trajectories (bounded turning radius, realistic acceleration).

### GATv2 with LeDA Augmentation
The graph neural network uses Graph Attention v2 convolutions to model agent-to-agent interactions. LeDA (Learning-based Data Augmentation) applies PGD-based perturbations to both node features and graph topology during training, forcing the model to learn noise-invariant representations.

### Collision-Aware Rescoring
After generating 6 candidate trajectories, each path is checked against the predicted occupancy grid. Trajectories passing through occupied cells get penalized, and the safest feasible path is selected as the final output.

---

## Tech Stack

Python, PyTorch, EfficientNet-B0, GATv2, nuScenes, OpenCV, Matplotlib, ONNX


---

## License

This project is for academic and research purposes.
