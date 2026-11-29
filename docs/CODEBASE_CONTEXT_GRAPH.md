# Architecture Context Graph & Component Correlation Analysis (Updated)

This document provides a comprehensive structural and functional map of the `adaptive-robot-edgei-2026` codebase, including the core control stack, the legacy SHMS training pipeline, and the newly integrated **Wave 7 research benchmark subsystem** (`ncps.torch.LTC`, `ncps.torch.CfC`, PyTorch RNN controls, and rolling-window history predictors).

---

## 1. System-Level Architectural Context Graph

```mermaid
graph TD
    subgraph Config_Layer ["Central Configuration Layer"]
        CFG["config.py<br/>SimConfig / ModelConfig<br/>TrainConfig / DataConfig / SHMSConfig"]
    end

    subgraph Data_Sources ["External Data & Hazard Prior Subsystem"]
        PEND_CSV["data/external/pend-gdis-*.csv<br/>Global Disaster Hazard Events"]
        GEN_HAZARD["scripts/generate_hazard_dataset.py<br/>Synthetic 8-step Sensor Windows<br/>(X_norm.npy, y_norm.npy)"]
        SYNTH_DATA["data.py<br/>Legacy Synthetic Sequence Generator"]

        PEND_CSV --> GEN_HAZARD
    end

    subgraph Research_Models ["Research Models (PyTorch & ncps)"]
        RES_MODELS["models/research_models.py<br/>- ltc_ncp: ncps.torch.LTC (AutoNCP)<br/>- cfc: ncps.torch.CfC<br/>- lstm: nn.LSTM<br/>- gru: nn.GRU<br/>- rnn: nn.RNN"]
        NUMPY_REF["core/model.py (NumpyLTCNet)<br/>Trained 8-step Reference"]
    end

    subgraph Environment_Simulation ["Environment & Physics Simulation Layer"]
        WORLD["sim/world.py<br/>GridWorld (Occupancy Map)<br/>paper_scenario (0.6m gate)"]
        TERRAIN["sim/terrain.py & terrains.py<br/>TerrainField (Hidden Procedural)<br/>(hills, rubble, soil, mixed)"]
        PLANNER["sim/planner.py<br/>A* Global Path Planner"]

        WORLD -->|Obstacle Grid| PLANNER
    end

    subgraph Perception_Adaptation ["Closed-Loop Perception & Estimation"]
        SENSORS["sim/sensors.py<br/>SensorSuite<br/>(LiDAR raycasting, IMU, ultrasonic)"]
        TERRAIN_ID["sim/terrain_id.py<br/>TerrainIdentifier<br/>(Roughness, slip, slope, contact)"]
        ADAPTER["sim/adaptive.py<br/>OnlineTerrainAdapter<br/>(RLS Filter: Speed Bias Target)"]

        WORLD -->|Raycast Intersections| SENSORS
        TERRAIN -->|Local Surface Samples| SENSORS
        TERRAIN -->|Surface Slope/Friction| TERRAIN_ID
        TERRAIN_ID -->|TerrainCondition| ADAPTER
    end

    subgraph Decision_Control ["Control & Actuation Layer"]
        ROLLING["bench/model_compare.py<br/>- RollingWindowPredictor (Torch)<br/>- NumpyRollingPredictor (NumPy)"]
        MAPPER["deploy/command_mapper.py<br/>CommandMapper (Eq. 18)<br/>(y_pred -> steering_model)"]
        DRIVE["sim/controller.py<br/>DriveController<br/>- Heading PD<br/>- Neural Steering Bias<br/>- LiDAR Obstacle Safety<br/>- RLS Speed Throttling<br/>- Inverted Pendulum Balance"]
        BOT["sim/robot.py<br/>Beetlebot Kinematics<br/>- Differential Drive<br/>- Surface Slip Physics<br/>- Rollover Tilt Check"]

        RES_MODELS -->|Inference (W=8)| ROLLING
        NUMPY_REF -->|Inference (W=8)| ROLLING
        ROLLING -->|y_pred| MAPPER
        MAPPER -->|steering_model| DRIVE
        PLANNER -->|Lookahead Waypoint Target| DRIVE
        SENSORS -->|Clearance & Sector Minima| DRIVE
        ADAPTER -->|Slowdown Demand| DRIVE
        DRIVE -->|WheelCommands (L/R RPM)| BOT
        BOT -->|Pose & Telemetry| SENSORS
        BOT -->|Interaction Observations| TERRAIN_ID
    end

    subgraph Benchmarking_Suites ["Evaluation & Benchmarking Suites"]
        GYM["sim/gym.py<br/>TerrainGym (Gymnasium 5-Tuple Wrapper)<br/>_ActionController"]
        MAIN_BENCH["bench/runner.py<br/>Main Paired Benchmark<br/>(Proposed vs Classical Baselines)"]
        ABLATION["bench/ablate.py<br/>One-Factor Ablation Runner<br/>(w/o LTC, w/o SHMS, w/o Adapt, w/o ID)"]
        COMPARE_BENCH["bench/model_compare.py<br/>Research Model Comparison Harness<br/>(Offline Sweep & 162-Episode Nav)"]
        BASELINES["baselines/<br/>- pure_pursuit_geometric<br/>- dwa_dynamic_window<br/>- slope_costmap_nav2<br/>- terp_elevation_attention<br/>- static_ltc_no_adaptation<br/>- oracle_terrain_upper_bound"]

        GYM --> MAIN_BENCH
        GYM --> ABLATION
        GYM --> COMPARE_BENCH
        BASELINES --> MAIN_BENCH
    end

    CFG -.-> Environment_Simulation
    CFG -.-> Perception_Adaptation
    CFG -.-> Decision_Control
    CFG -.-> Benchmarking_Suites
```

---

## 2. Updated Module Correlation Matrix

The repository features two distinct model evaluation paths: the **Primary Navigation Stack** (evaluating the proposed controller against classical baselines) and the **Wave 7 Research Stack** (comparing genuine continuous-time `ncps` cells against PyTorch controls and the trained NumPy reference).

| Module Path | Core Classes / Responsibilities | Upstream Inputs | Downstream Consumers |
| :--- | :--- | :--- | :--- |
| **`src/adaptive_robot/config.py`** | Central configuration dataclasses: `SimConfig`, `ModelConfig`, `TrainConfig`, `DataConfig`, `SHMSConfig` | Leaf dependency | Injected across simulation, perception, models, and benchmarks |
| **`src/adaptive_robot/core/ltc.py`** | `LTCLayer`, `LTCCache` (NumPy discrete Elman RNN approximation) | NumPy, RNG | `core/model.py`, `models/keras_model.py` |
| **`src/adaptive_robot/core/model.py`** | `NumpyLTCNet` (3-layer discrete network with analytic BPTT gradients) | `core/ltc.py`, `config.ModelConfig` | `sim/gym.py`, `bench/ablate.py`, `bench/model_compare.py` (`NumpyRollingPredictor`) |
| **`src/adaptive_robot/models/research_models.py`** | Genuine `ncps.torch.LTC` (`AutoNCP`), `ncps.torch.CfC`, `nn.LSTM`, `nn.GRU`, `nn.RNN` | PyTorch, `ncps` library (lazy import) | `bench/model_compare.py` |
| **`src/adaptive_robot/bench/model_compare.py`** | Research harness: offline multi-model training sweep + paired navigation benchmark with rolling windows | `models/research_models.py`, `core/model.py`, `sim/gym.py`, PEND-GDIS windows | CLI `model-compare`, `docs/MODEL_BENCHMARK.md` |
| **`scripts/generate_hazard_dataset.py`** | Extracts real PEND-GDIS hazard values and synthesizes matching 8-step sensor feature sequences | `data/external/pend-gdis-*.csv` | `runs/tf_training/X_norm.npy`, `y_norm.npy` |
| **`src/adaptive_robot/data.py`** | Legacy synthetic sequence generator for SHMS optimization | `config.DataConfig` | `sim/runner.py`, `bench/ablate.py` |
| **`src/adaptive_robot/optim/shms.py`** | `SHMSOptimizer` (Spiral-Harmonic Multi-Search) | Hyperparameter search space | `sim/runner.py`, `bench/ablate.py` |
| **`src/adaptive_robot/deploy/command_mapper.py`** | `CommandMapper` (continuous scalar $y \in [0, 1] \to$ discrete command & steering correction) | `config.COMMANDS` | `sim/controller.py`, `baselines/static_ltc.py` |
| **`src/adaptive_robot/sim/world.py`** | `GridWorld`, `paper_scenario` (occupancy grid with obstacles & 0.6 m passage) | `config.SimConfig` | `sim/sensors.py`, `sim/planner.py`, `sim/gym.py` |
| **`src/adaptive_robot/sim/terrain.py`** | `TerrainField`, procedural elevation & friction surfaces | `config.SimConfig` | `sim/robot.py`, `sim/terrains.py`, `sim/gym.py` |
| **`src/adaptive_robot/sim/planner.py`** | `plan_path` (A* grid path search) | `sim/world.GridWorld` | `sim/sensors.py`, `sim/gym.py`, `sim/robot.py` |
| **`src/adaptive_robot/sim/sensors.py`** | `SensorSuite` (LiDAR, ultrasonic, IMU, feature extraction) | `sim/world.GridWorld`, `sim/robot.Pose` | `sim/robot.py`, `sim/gym.py` |
| **`src/adaptive_robot/sim/terrain_id.py`** | `TerrainIdentifier` $\to$ continuous `TerrainCondition` | `sim/robot.InteractionObservation` | `sim/adaptive.py`, `sim/gym.py`, `sim/controller.py` |
| **`src/adaptive_robot/sim/adaptive.py`** | `OnlineTerrainAdapter` (RLS filter for speed bias) | `sim/protocol.TerrainCondition` | `sim/controller.py`, `sim/gym.py` |
| **`src/adaptive_robot/sim/controller.py`** | `DriveController` (fuses heading PD, neural steering bias, safety reflex, RLS speed scaling) | `sim/sensors.SensorReading`, `deploy/command_mapper.py` | `sim/robot.py`, `sim/gym.py` |
| **`src/adaptive_robot/sim/robot.py`** | `Beetlebot` (kinematics, wheel dynamics, traction slip, rollover physics) | `sim/controller.WheelCommands`, `sim/terrain.TerrainField` | `sim/gym.py`, `sim/runner.py` |
| **`src/adaptive_robot/sim/gym.py`** | `TerrainGym`, `_ActionController` (Gymnasium API) | Wires together all `sim/*` components | `bench/runner.py`, `bench/ablate.py`, `bench/model_compare.py` |
| **`src/adaptive_robot/baselines/`** | `APurePursuitBaseline`, `DWABaseline`, `StaticLTCBaseline`, `SlopeCostmapBaseline`, `TERPAttentionBaseline` | `sim/gym.TerrainGym` observation contract | `bench/runner.py` |
| **`src/adaptive_robot/bench/runner.py`** | `BenchmarkRunner` (paired seed execution & statistical significance tests) | `sim/gym.TerrainGym`, `baselines/` | CLI `benchmark`, `docs/RESULTS.md` |
| **`src/adaptive_robot/bench/ablate.py`** | `AblationRunner` (`w/o LTC` MLP, `w/o SHMS`, `w/o adaptation`, `w/o ID`) | `sim/gym.TerrainGym`, `core/model.py` | CLI `ablate`, `docs/BENCHMARK.md` |

---

## 3. Runtime Telemetry & Rolling History Call Flow

The Wave 7 research harness introduced `RollingWindowPredictor` and `NumpyRollingPredictor`, which resolve the single-step stateless bug by accumulating an 8-step rolling history buffer ($W=8$) before invoking neural inference:

```mermaid
sequenceDiagram
    autonumber
    participant Gym as sim.gym.TerrainGym
    participant Bot as sim.robot.Beetlebot
    participant Sensors as sim.sensors.SensorSuite
    participant Predictor as bench.model_compare.RollingWindowPredictor
    participant Model as models.research_models (LTC / CfC / LSTM)
    participant Mapper as deploy.command_mapper.CommandMapper
    participant Controller as sim.controller.DriveController

    Gym->>Bot: step(model=Predictor, sensors, controller, terrain, terrain_id)
    Bot->>Sensors: read(world, pose, path, condition)
    Sensors-->>Bot: SensorReading (features[8], LiDAR ranges, min_lidar)
    
    Note over Bot,Predictor: Rolling History Ingestion (W=8)
    Bot->>Predictor: predict(features)
    Predictor->>Predictor: append features[8] to deque(maxlen=8)<br/>(pad with initial vector if length < 8)
    Predictor->>Predictor: stack window array (1, 8, 8)
    Predictor->>Model: forward(window)
    Model-->>Predictor: raw continuous output
    Predictor-->>Bot: y_pred (clipped to [0, 1])
    
    Bot->>Controller: compute(heading_err, path_err, y_pred, condition, adapter)
    Controller->>Mapper: map(y_pred) & steering(y_pred)
    Mapper-->>Controller: steering_model in [-1, 1]
    Note over Controller: Fuses: Heading PD + (0.20 * steering_model)<br/>+ LiDAR Safety Override<br/>- (0.80 * demand) Speed Reduction<br/>+ Balance Mode
    Controller-->>Bot: WheelCommands (left_rpm, right_rpm)
    Note over Bot: Integrates kinematics & terrain slip.<br/>Checks rollover & collision.
    Bot-->>Gym: Telemetry record (pose, collisions, tipped)
    Gym-->>Gym: Build 19-float observation & step reward
```

---

## 4. Key Architectural Insights Post-Wave 7

1. **Isolation of Neural Subsystems:**
   - The repository cleanly separates the lightweight NumPy/ROS2 core (which runs on Python 3.14 with zero heavy dependencies) from the research model harness (`models/research_models.py`), which uses lazy dynamic imports to load PyTorch and `ncps` only inside `.venv-research`.
2. **Resolution of the Stateless Recurrence Flaw:**
   - In earlier iterations, `model.predict()` was invoked with shape `(1, 1, 8)` and zeroed initial state, nullifying recurrent weights.
   - The introduction of `NumpyRollingPredictor` and `RollingWindowPredictor` in `bench/model_compare.py` ensures that models receive a valid temporal buffer ($T=8$), allowing recurrent matrices ($U$) and continuous-time ODE dynamics to operate on temporal trajectories.
3. **The Persistent Control Disconnect:**
   - Although rolling-window recurrence is now active, the models still predict an offline surrogate target (PEND-GDIS hazard rating) that is not causally tied to optimal vehicle trajectory curvature. The downstream `DriveController` still interprets this scalar as a steering/speed perturbation, explaining why neural navigation performance plateaus below classical geometric baselines.
