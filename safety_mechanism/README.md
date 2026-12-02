# ResilientVision-Autonomous: Multi-Sensor Safety Mechanism

## 1. Overview

The Safety Mechanism is designed to improve the reliability and safety of autonomous-vehicle perception systems under camera attacks and sensor degradation.

The system combines:

- Camera-based attack detection.
- LiDAR reliability estimation.
- Five-channel Radar reliability estimation.
- Multi-Sensor Bayesian Trust Engine.
- Dynamic sensor-weight calculation.
- Temporal attack validation.
- Fail-safe state management.
- Tamper-evident security audit logging.

Instead of relying exclusively on camera predictions, the mechanism evaluates the reliability of seven sensor channels and estimates how much trust should be assigned to each one.

### Sensor Configuration

| Sensor | Channel | Purpose |
|---|---|---|
| Camera | CAMERA | Detects visual corruption and dazzling attacks |
| LiDAR | LIDAR_TOP | Measures point-cloud reliability |
| Radar | RADAR_FRONT | Front-object sensing reliability |
| Radar | RADAR_FRONT_LEFT | Front-left sensing reliability |
| Radar | RADAR_FRONT_RIGHT | Front-right sensing reliability |
| Radar | RADAR_BACK_LEFT | Rear-left sensing reliability |
| Radar | RADAR_BACK_RIGHT | Rear-right sensing reliability |

**Total: 7 independently calibrated sensor channels.**

---

## 2. System Architecture

The system uses ROS 2 for communication between sensor publishers, reliability estimators, the trained camera detection pipeline, the Bayesian Trust Engine and the safety integration node.

### Complete System Flowchart

```mermaid
flowchart TD

    A["nuScenes Mini Dataset"]

    A --> B["Camera Frame Publisher"]
    A --> C["LiDAR and Radar Publisher"]

    B --> D["/sensors/camera"]

    C --> E["/sensors/lidar"]
    C --> F["/sensors/radar/radarfront"]
    C --> G["/sensors/radar/radarfrontleft"]
    C --> H["/sensors/radar/radarfrontright"]
    C --> I["/sensors/radar/radarbackleft"]
    C --> J["/sensors/radar/radarbackright"]

    D --> K["Trained Camera Detection Pipeline"]

    K --> L["U-Net + SSD300 + FusionMLP"]
    L --> M["Camera Attack Probability"]
    M --> N["/detector/attack_status"]

    E --> O["Live Sensor Reliability Node"]
    F --> O
    G --> O
    H --> O
    I --> O
    J --> O

    O --> P["LiDAR Reliability Score"]
    O --> Q["Five Radar Reliability Scores"]

    P --> R["/sensors/reliability"]
    Q --> R

    N --> S["Safety Integration Node"]
    R --> S

    S --> T["Multi-Sensor Bayesian Trust Engine"]

    T --> U["Camera Trust"]
    T --> V["LiDAR Trust"]
    T --> W["Five Radar Trust Values"]

    U --> X["Normalized Sensor Weights"]
    V --> X
    W --> X

    S --> Y["Temporal Attack Validator"]

    Y --> Z["Fail-Safe State Machine"]

    X --> Z

    Z --> AA["NORMAL"]
    Z --> AB["DEGRADED"]
    Z --> AC["EMERGENCY_STOP"]

    Z --> AD["SHA-256 Hash-Chain Audit Logger"]

    AD --> AE["Safety Audit JSONL"]

    S --> AF["/safety/status"]
    AF --> AG["Dashboard Bridge"]
    AG --> AH["Safety Dashboard"]
```

---

## 3. Sensor Data Acquisition

### 3.1 Dataset

The current implementation uses the nuScenes Mini dataset.

The dataset provides:

- Camera images.
- LiDAR point clouds.
- Five Radar point-cloud streams.
- Frame-level sensor correspondence.

The sensor publishers replay the dataset through ROS 2 topics.

### 3.2 LiDAR Publisher

ROS topic:

```text
/sensors/lidar
```

Message type:

```text
sensor_msgs/msg/PointCloud2
```

The LiDAR publisher sends point-cloud data containing:

- X coordinate
- Y coordinate
- Z coordinate
- Intensity

The live reliability estimator uses the XYZ coordinates and point counts.

### 3.3 Radar Publishers

Five independent Radar channels are published:

```text
/sensors/radar/radarfront
/sensors/radar/radarfrontleft
/sensors/radar/radarfrontright
/sensors/radar/radarbackleft
/sensors/radar/radarbackright
```

Radar point-cloud fields include:

| Feature | Description |
|---|---|
| x, y, z | Spatial coordinates |
| dyn_prop | Dynamic property |
| id | Detection identifier |
| rcs | Radar cross-section |
| vx, vy | Velocity components |
| vx_comp, vy_comp | Compensated velocity |
| is_quality_valid | Quality validity |
| ambig_state | Ambiguity state |
| invalid_state | Invalid-return state |
| pdh0 | Detection probability indicator |
| x_rms, y_rms | Position uncertainty |
| vx_rms, vy_rms | Velocity uncertainty |

The publisher retains all Radar return states using the configured nuScenes RadarPointCloud filters.

---

## 4. LiDAR Reliability Score (LRS)

The LiDAR Reliability Score measures how much useful spatial information is retained compared with a clean reference.

The calculation evaluates:

1. Global point retention.
2. Regional point retention.
3. Spatial coverage at different distances.

### 4.1 Spatial Regions

The point cloud is divided into four regions:

- Left
- Right
- Near-front
- Far-front

For each region, the system evaluates point retention and spatial coverage.

### 4.2 Regional Quality

For each region:

\[
Q_r =
0.50P_r+
0.30C_{1m,r}+
0.15C_{2m,r}+
0.05C_{5m,r}
\]

Where:

- \(P_r\): Point-retention ratio.
- \(C_{1m,r}\): Coverage retention at 1 m.
- \(C_{2m,r}\): Coverage retention at 2 m.
- \(C_{5m,r}\): Coverage retention at 5 m.

All retention values are calculated relative to the clean reference.

### 4.3 Average Regional Quality

\[
Q_{regional} =
\frac{1}{4}\sum_{r=1}^{4}Q_r
\]

### 4.4 Global Point Quality

\[
Q_{global} =
\operatorname{clip}
\left(
\frac{N_{corrupted}}{N_{clean}},0,1
\right)
\]

### 4.5 Final LiDAR Reliability Score

\[
\boxed{
LRS=0.20Q_{global}+0.80Q_{regional}
}
\]

The final LRS is bounded between 0 and 1.

Interpretation:

- Near 1: Similar to the clean reference.
- Lower values: Increasing loss of point-cloud information.

**Final weights used:**

| Component | Weight |
|---|---:|
| Global point quality | 0.20 |
| Regional quality | 0.80 |

---

## 5. Radar Reliability Score (RRS)

Each Radar channel is evaluated independently.

The Radar Reliability Score uses four quality indicators.

### 5.1 Valid Return Ratio

The system identifies invalid Radar return states.

Configured invalid states:

```python
INVALID_STATES = {1, 2, 3, 5, 6, 7, 13, 14}
```

The valid-return ratio is:

\[
V =
\frac{N_{valid}}{N_{total}}
\]

### 5.2 Unambiguous Doppler Ratio

The system measures the proportion of returns with unambiguous velocity information.

\[
D =
\frac{N_{ambig\_state=3}}{N_{total}}
\]

### 5.3 High-PDH0 Ratio

The system calculates the proportion of returns satisfying:

\[
pdh0 \geq 3
\]

Therefore:

\[
H =
\frac{N_{pdh0\geq3}}{N_{total}}
\]

This indicator is used in the false-alarm quality calculation.

### 5.4 Radar Quality Components

Each component compares the corrupted measurement against its clean reference.

**Return quality**

\[
Q_{return} =
\operatorname{clip}
\left(
\frac{N_{corrupted}}{N_{clean}},0,1
\right)
\]

**Validity quality**

\[
Q_{validity} =
\operatorname{clip}
\left(
\frac{V_{corrupted}}{V_{clean}},0,1
\right)
\]

**Doppler quality**

\[
Q_{doppler} =
\operatorname{clip}
\left(
\frac{D_{corrupted}}{D_{clean}},0,1
\right)
\]

**False-alarm quality**

\[
Q_{falsealarm} =
\operatorname{clip}
\left(
\frac{1-H_{corrupted}}
{1-H_{clean}},0,1
\right)
\]

### 5.5 Final Radar Reliability Score

The implementation uses equal weighting:

\[
\boxed{
RRS =
\frac{
Q_{return}+
Q_{validity}+
Q_{doppler}+
Q_{falsealarm}
}{4}
}
\]

Each Radar channel produces an independent RRS.

The result is bounded between 0 and 1.

**Final component weights:**

| Component | Weight |
|---|---:|
| Return quality | 0.25 |
| Validity quality | 0.25 |
| Doppler quality | 0.25 |
| False-alarm quality | 0.25 |

---

## 6. Camera Attack Detection

The camera detection pipeline uses the trained model components:

- U-Net
- SSD300
- FusionMLP

The trained fusion publisher processes incoming camera frames and produces an attack prediction.

The detector publishes:

```text
/detector/attack_status
```

The JSON message contains:

```json
{
    "frame_id": "example_frame",
    "label": 0,
    "confidence": 0.98,
    "clean_probability": 0.98,
    "corrupt_probability": 0.02,
    "timestamp": 0.0
}
```

The label convention is:

| Label | Meaning |
|---|---|
| 0 | Clean |
| 1 | Corrupted / attacked |

The Bayesian Trust Engine uses the raw `corrupt_probability` as its camera evidence.

**Important:** The camera's corruption probability is not inverted. The camera calibration model is trained using low corruption probabilities for clean samples and high corruption probabilities for attacked samples.

---

## 7. Multi-Sensor Bayesian Trust Engine

### 7.1 Purpose

The Bayesian Trust Engine estimates the probability that each sensor is healthy based on its observed reliability evidence.

It uses separate healthy and degraded statistical models for each sensor.

Seven channels are calibrated:

```text
CAMERA
LIDAR_TOP
RADAR_FRONT
RADAR_FRONT_LEFT
RADAR_FRONT_RIGHT
RADAR_BACK_LEFT
RADAR_BACK_RIGHT
```

### 7.2 Calibration Data

The engine uses two calibration files:

```text
paired_bayesian_calibration.csv
camera_probability_summary.csv
```

The LiDAR/Radar calibration dataset contains:

| Sensor | Healthy samples | Degraded samples |
|---|---:|---:|
| LIDAR_TOP | 39 | 468 |
| RADAR_FRONT | 39 | 624 |
| RADAR_FRONT_LEFT | 39 | 624 |
| RADAR_FRONT_RIGHT | 39 | 624 |
| RADAR_BACK_LEFT | 39 | 624 |
| RADAR_BACK_RIGHT | 39 | 624 |

Camera calibration is performed separately using the clean and attacked probability summaries.

### 7.3 Healthy Statistical Model

For LiDAR and Radar, the healthy reference model uses:

\[
\mu_H=1.0
\]

\[
\sigma_H=0.02
\]

Therefore:

\[
P(x|H)=
\frac{1}{\sqrt{2\pi}\sigma_H}
\exp
\left(
-\frac{(x-\mu_H)^2}{2\sigma_H^2}
\right)
\]

### 7.4 Degraded Statistical Model

The degraded distribution is learned from the degraded calibration samples.

\[
\mu_D =
\operatorname{mean}(X_D)
\]

\[
\sigma_D =
\max
\left(
\operatorname{std}(X_D,ddof=1),
0.015
\right)
\]

The minimum degraded standard deviation prevents an excessively narrow likelihood distribution.

The degraded likelihood is:

\[
P(x|D)=
\frac{1}{\sqrt{2\pi}\sigma_D}
\exp
\left(
-\frac{(x-\mu_D)^2}{2\sigma_D^2}
\right)
\]

### 7.5 Bayesian Posterior

The initial healthy prior is:

\[
P(H)=0.90
\]

The degraded prior is:

\[
P(D)=0.10
\]

Using Bayes' theorem:

\[
P(H|x)=
\frac{P(x|H)P(H)}
{P(x|H)P(H)+P(x|D)P(D)}
\]

The resulting posterior represents the estimated probability that the sensor is healthy given the observed evidence.

### 7.6 Temporal Trust Smoothing

To avoid sudden trust fluctuations, the engine applies exponential smoothing.

\[
\boxed{
T_t=0.70T_{t-1}+0.30P(H|x_t)
}
\]

Where:

- \(T_t\): Updated sensor trust.
- \(T_{t-1}\): Previous sensor trust.
- \(P(H|x_t)\): Current Bayesian healthy posterior.

Final implementation parameters:

| Parameter | Value |
|---|---:|
| Initial healthy prior | 0.90 |
| Healthy standard deviation (LiDAR/Radar) | 0.02 |
| Minimum degraded standard deviation | 0.015 |
| Previous trust contribution | 0.70 |
| New posterior contribution | 0.30 |
| Minimum trust bound | 0.001 |
| Maximum trust bound | 0.999 |

### 7.7 Camera Bayesian Calibration

Camera calibration uses:

```text
camera_probability_summary.csv
```

The calibration contains:

- CLEAN class statistics.
- ATTACKED class statistics.
- Sample counts.
- Mean corruption probability.
- Standard deviation of corruption probability.

The camera healthy model uses the CLEAN corruption-probability distribution.

The camera degraded model uses the ATTACKED corruption-probability distribution.

The same Bayesian posterior and smoothing approach is applied.

The input is:

\[
x_{camera}=P(\text{corrupt})
\]

A low corruption probability supports the healthy hypothesis, while a high corruption probability supports the degraded hypothesis.

---

## 8. Dynamic Sensor Weight Calculation

After updating the trust values, the engine calculates normalized sensor weights.

For sensor \(i\):

\[
\boxed{
w_i =
\frac{T_i}
{\sum_{j=1}^{7}T_j}
}
\]

Where:

- \(T_i\): Bayesian trust of sensor \(i\).
- \(w_i\): Normalized weight of sensor \(i\).

The weights satisfy:

\[
\sum_{i=1}^{7}w_i=1
\]

These weights represent the relative trust assigned to each sensor.

**Important implementation distinction:** The current implementation calculates and publishes normalized sensor weights. These weights are not yet being used to perform object-level camera-LiDAR-Radar detection fusion.

---

## 9. Temporal Attack Validation

A single incorrect camera prediction should not immediately trigger a confirmed attack.

The system uses a sliding-window temporal validator.

Final configuration:

| Parameter | Value |
|---|---:|
| Window size | 6 frames |
| Attack confirmation threshold | 4 attacked frames |

The attack is confirmed when:

\[
\boxed{
\sum_{i=t-5}^{t}L_i\geq4
}
\]

Where:

- \(L_i=1\): Attacked frame.
- \(L_i=0\): Clean frame.

This provides temporal consistency and reduces false attack confirmations caused by isolated noisy predictions.

---

## 10. Fail-Safe State Machine

The fail-safe mechanism uses:

- Temporally confirmed camera attacks.
- Bayesian camera trust.
- Health of the six LiDAR/Radar channels.

It supports three navigation states.

### 10.1 NORMAL

The system operates normally when no camera attack is confirmed.

### 10.2 DEGRADED

When the temporal validator confirms a camera attack:

```text
NORMAL → DEGRADED
```

The system moves into a degraded safety state.

### 10.3 EMERGENCY_STOP

Emergency escalation requires both:

1. A confirmed camera attack.
2. Critically low camera trust and unhealthy other sensors.

The camera trust threshold is:

\[
T_{camera}<0.05
\]

The other-sensor health threshold in the integration node is:

\[
T_i\geq0.50
\]

for every LiDAR/Radar channel.

All six non-camera sensors must have reported at least once before they can be considered healthy.

Therefore:

```text
Camera attack confirmed
        +
Camera trust < 0.05
        +
At least one other sensor trust < 0.50
        ↓
EMERGENCY_STOP
```

### 10.4 Gradual Recovery

The system avoids immediate restoration following a single clean frame.

Final configuration:

```python
restore_after = 5
```

Five consecutive clean frames are required to restore:

```text
DEGRADED / EMERGENCY_STOP
             |
             | 5 consecutive clean frames
             v
           NORMAL
```

### Fail-Safe State Flowchart

```mermaid
flowchart TD

    A["Receive Camera Prediction"] --> B["Temporal Validator"]

    B --> C{"4 or More Attacked Frames<br/>in Last 6?"}

    C -->|No| D{"Current State<br/>DEGRADED or EMERGENCY_STOP?"}

    D -->|No| E["Remain NORMAL"]
    D -->|Yes| F["Increment Clean Frame Streak"]

    F --> G{"5 Consecutive Clean Frames?"}

    G -->|No| H["Remain in Current State"]
    G -->|Yes| E

    C -->|Yes| I["Set State to DEGRADED"]

    I --> J{"Camera Trust < 0.05?"}

    J -->|No| K["Remain DEGRADED"]

    J -->|Yes| L{"All Six Other Sensors<br/>Healthy?"}

    L -->|Yes| K
    L -->|No| M["EMERGENCY_STOP"]

    E --> N["Publish Safety Status"]
    H --> N
    K --> N
    M --> N
```

**Note:** The state machine makes a safety-state decision. Actual vehicle braking or steering actuation is outside the current software integration described here.

---

## 11. Tamper-Evident Audit Logging

The system records newly confirmed attack events using a SHA-256 hash-chain logger.

File:

```text
outputs/safety_audit.jsonl
```

Each event records:

- Timestamp.
- Frame ID.
- Vehicle position field.
- CNN confidence.
- Sensor trust weights.
- Safety decision.
- Previous entry hash.
- Current entry hash.

### Hash-Chain Construction

For each entry:

\[
H_i =
SHA256(
JSON(E_i)
)
\]

Where \(E_i\) contains the event information and the previous hash.

The next entry includes:

\[
prev\_hash_i=H_{i-1}
\]

The first entry uses a genesis hash:

```python
GENESIS_HASH = "0" * 64
```

This creates a tamper-evident chain.

If a previous entry is modified, its recomputed hash will not match the stored hash, and subsequent chain verification will fail.

The logger also supports verification through:

```python
logger.verify_chain()
```

Expected valid result:

```python
{
    "valid": True,
    "total_entries": 0,
    "broken_at": None
}
```

The example above represents an empty but valid audit chain.

**Current limitation:** Vehicle position is logged as an empty dictionary until actual vehicle-position data is integrated.

---

## 12. ROS 2 Communication Architecture

### Input Topics

| Topic | Message Type | Source |
|---|---|---|
| `/sensors/camera` | Camera image message | Scene frame publisher |
| `/sensors/lidar` | PointCloud2 | Multisensor publisher |
| `/sensors/radar/radarfront` | PointCloud2 | Multisensor publisher |
| `/sensors/radar/radarfrontleft` | PointCloud2 | Multisensor publisher |
| `/sensors/radar/radarfrontright` | PointCloud2 | Multisensor publisher |
| `/sensors/radar/radarbackleft` | PointCloud2 | Multisensor publisher |
| `/sensors/radar/radarbackright` | PointCloud2 | Multisensor publisher |

### Intermediate Topics

| Topic | Message Type | Purpose |
|---|---|---|
| `/detector/attack_status` | String (JSON) | Camera prediction and corruption probability |
| `/sensors/reliability` | String (JSON) | Per-sensor reliability evidence |

### Output Topics

| Topic | Message Type | Purpose |
|---|---|---|
| `/safety/status` | String (JSON) | Bayesian trust, sensor weights and safety decision |

### Safety Status Example

```json
{
    "frame_id": "example_frame",
    "timestamp": 0.0,
    "raw_label": 1,
    "confidence": 0.97,
    "corrupt_probability": 0.95,
    "attack_confirmed": true,
    "camera_trust": 0.15,
    "sensor_trust": {
        "CAMERA": 0.15,
        "LIDAR_TOP": 0.96,
        "RADAR_FRONT": 0.95,
        "RADAR_FRONT_LEFT": 0.94,
        "RADAR_FRONT_RIGHT": 0.95,
        "RADAR_BACK_LEFT": 0.97,
        "RADAR_BACK_RIGHT": 0.96
    },
    "sensor_weights": {},
    "other_sensors_healthy": true,
    "safety_state": "DEGRADED",
    "audit_event_logged": true
}
```

The values in this example are illustrative, not measured test output. Actual sensor weights are calculated at runtime.

---

## 13. Project Directory Structure

The relevant implementation files are:

```text
capstone-project/
│
├── nuscenes/
│   │
│   ├── multisensor_publisher.py
│   ├── scene_frame_publisher.py
│   ├── trained_fusion_publisher.py
│   ├── live_sensor_reliability_node.py
│   ├── safety_integration_node.py
│   │
│   ├── bayesian_trust_engine.py
│   ├── temporal_validator.py
│   ├── failsafe_state_machine.py
│   ├── hash_chain_logger.py
│   │
│   ├── lidar_reliability.py
│   ├── lidar_reliability_score.py
│   ├── radar_reliability.py
│   ├── radar_reliability_score.py
│   │
│   ├── paired_bayesian_calibration.csv
│   ├── camera_probability_summary.csv
│   └── sensor_frame_mapping.csv
│
├── safety_mechanism/
│   └── models/
│
├── outputs/
│   └── safety_audit.jsonl
│
├── logs/
│
├── .run/
│
├── start_backend.sh
└── stop_backend.sh
```

---

## 14. Running the Complete Backend

The complete backend is managed using two shell scripts.

### Start

From the project root:

```bash
cd ~/capstone-project
./start_backend.sh
```

The startup script launches:

1. Multisensor publisher.
2. Live sensor reliability node.
3. Scene frame publisher.
4. Trained fusion publisher.
5. Safety integration node.
6. Dashboard bridge.

### Stop

```bash
./stop_backend.sh
```

This stops the six processes tracked by the startup script.

### Monitor Logs

```bash
ls logs/
```

Check the Bayesian integration:

```bash
tail -f logs/safety_integration_node.log
```

Check live sensor reliability:

```bash
tail -f logs/live_sensor_reliability.log
```

---

## 15. Testing and Validation Plan

The following tests are required to validate the complete implementation.

| Test ID | Test | Expected Result |
|---|---|---|
| T01 | Start all backend processes | All six processes start |
| T02 | LiDAR communication | LiDAR point clouds received |
| T03 | Radar communication | All five Radar channels received |
| T04 | Live LiDAR reliability | LRS continuously calculated |
| T05 | Live Radar reliability | Five RRS values continuously calculated |
| T06 | Bayesian initialization | Seven calibrated models loaded |
| T07 | Bayesian trust update | Trust changes with incoming evidence |
| T08 | Weight normalization | Sum of seven weights equals 1 |
| T09 | Temporal validation | Four attacked frames within six confirm attack |
| T10 | Camera attack response | Safety state becomes DEGRADED |
| T11 | Multi-sensor failure | Emergency condition triggers when both conditions are met |
| T12 | Recovery | Five clean frames restore NORMAL |
| T13 | Audit logging | Confirmed attack events are recorded |
| T14 | Hash verification | Unmodified chain verifies successfully |

### Useful ROS Commands

List active topics:

```bash
ros2 topic list
```

Inspect sensor reliability:

```bash
ros2 topic echo /sensors/reliability
```

Inspect camera predictions:

```bash
ros2 topic echo /detector/attack_status
```

Inspect safety decisions:

```bash
ros2 topic echo /safety/status
```

Verify audit logging:

```bash
cd ~/capstone-project/nuscenes

python -c "from hash_chain_logger import HashChainLogger; print(HashChainLogger('../outputs/safety_audit.jsonl').verify_chain())"
```

### Controlled Degradation Testing

To demonstrate that the trust engine responds correctly to degraded sensors, controlled degraded inputs should be supplied independently to each channel.

The test should compare:

- Clean-reference reliability.
- Degraded reliability.
- Bayesian healthy posterior.
- Smoothed trust value.
- Normalized sensor weight.

Testing should be performed separately for LiDAR, each Radar channel and Camera.

Do not assume that a high reliability score from a normal nuScenes playback demonstrates successful attack detection.

---

## 16. Current Implementation Scope and Limitations

The current implementation provides:

- Seven-channel sensor reliability and trust estimation.
- Separate LiDAR and Radar reliability models.
- Camera attack probability estimation.
- Bayesian sensor trust updates.
- Normalized dynamic sensor weights.
- Temporal attack confirmation.
- Fail-safe state management.
- Hash-chain audit logging.
- ROS 2 integration.

The following are separate validation or future integration tasks:

1. End-to-end testing of all seven sensor channels.
2. Controlled LiDAR and Radar degradation experiments.
3. Verification of Bayesian trust response under different attack conditions.
4. Integration of normalized weights into actual object-level multimodal perception fusion.
5. Physical vehicle actuation and braking integration.
6. Actual vehicle-position information in audit records.
7. Evaluation under broader real-world driving datasets.

---

## 17. Summary

The Safety Mechanism implements a multi-sensor trust-based safety architecture for autonomous-vehicle perception.

Its central component is the Multi-Sensor Bayesian Trust Engine, which independently estimates the health of camera, LiDAR and five Radar channels using calibrated healthy and degraded statistical models.

The resulting trust estimates are smoothed over time and converted into normalized sensor weights.

Camera attack predictions are validated temporally before being passed to a fail-safe state machine. The state machine determines whether the system should remain in NORMAL operation, move into DEGRADED operation, or enter EMERGENCY_STOP when camera trust is critically low and other sensors are also unhealthy.

Finally, confirmed attack events are recorded through a SHA-256 hash-chain audit logger, providing tamper-evident records of safety decisions.

The overall objective is to make autonomous perception more resilient by evaluating sensor reliability rather than blindly trusting a single perception source.
