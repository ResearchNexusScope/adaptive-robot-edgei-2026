# VEEROBOT / Lyra facts for the ROS 2-shaped simulation

**D-ID:** D-SIM-002 · **Scope:** code-grounded facts only, ported into this repo for our in-process, ROS 2-*shaped* simulator.

This document is a **fact ledger**, not a robot manual. It records what the read-only Lyra source pages actually show, so our simulator can borrow topic names and wiring shape **without** claiming to model, configure, launch or validate the real robot. Nothing here is a hardware claim, a launch instruction, or a report of real-robot testing.

## Confidence vocabulary (used exactly)

| Label | Meaning here |
|---|---|
| **CODE-PROVEN** | A concrete `create_publisher` / `create_subscription`, import, remap, or parameter/default assignment appears in the cited source files. |
| **INFERRED / DOTTED** | At least one end of the link is guessed from naming/ROS convention or is a launch-time probe; the source page draws it dotted. |
| **DOCSTRING / COMMENT** | Written only in a docstring, header/inline comment, or log string. It is a claim *made by the source*, not verified behaviour. |
| **OBSERVED-BY-EXTERNAL-SESSION** | Reported by a separate operator session; **not observed or reproduced here**. |

Provenance keys: **CS** = `02-components/control-safety.md`, **LS** = `02-components/localization-sensors.md`, **MN** = `02-components/mapping-navigation.md`, **DR** = `DRIFT_REGISTER.md`. The three component pages were read read-only for this D-ID. After the first pass, **mother** independently re-derived the constants and the Nav2 key-absence claim read-only from the local VEEROBOT clone; those checks are keyed **Y-BR** and **Y-NAV** below. Where a value did not appear in the lines read for the three pages, its provenance cell says so explicitly.

## 1. Topic ledger

Message types below are the ones written in Lyra code. Our simulator does **not** instantiate these ROS message classes — it only mirrors topic *names* (see §7).

| Topic | Message type (from Lyra code) | Role in Lyra | Confidence | Provenance |
|---|---|---|---|---|
| `/cmd_vel_joy` | `geometry_msgs/msg/Twist` at the gate | joystick teleop output → gate | **CODE-PROVEN** | CS (gate subscription; `publish_stamped_twist: false`) |
| `/cmd_vel_nav` | `geometry_msgs/msg/Twist` at the gate | Nav2 / autonav / avoidance output → gate | **CODE-PROVEN** | CS, MN |
| `/cmd_vel` | `geometry_msgs/msg/Twist` | gate output → bridge (intended single funnel) | **CODE-PROVEN** | CS, MN |
| `/wheel_ticks` | `std_msgs/msg/Int32MultiArray` | bridge → wheel odometry | **CODE-PROVEN** | LS |
| `/wheel_rpm` | `std_msgs/msg/Float32MultiArray` | bridge telemetry | **CODE-PROVEN** | LS |
| `/wheel/odom` | `nav_msgs/msg/Odometry` | wheel odometry → EKF (actual wheel input) | **CODE-PROVEN** | LS |
| `/imu/data_raw` | `sensor_msgs/msg/Imu` | bridge raw accel/gyro | **CODE-PROVEN** | LS |
| `/battery_voltage` | `std_msgs/msg/Float32` | bridge telemetry | **CODE-PROVEN** | LS |
| `/lyra/armed` | `std_msgs/msg/Bool` | bridge publishes telemetry armed bit; gate subscribes | **CODE-PROVEN** | CS, LS |
| `/odom` | `nav_msgs/msg/Odometry` | second odometry node; **not launched** by the cited base chain | **CODE-PROVEN** publisher, **unproven** it runs | LS |
| `/imu/data` | not declared in the read pages | EKF's configured IMU input; producer assumed to be the Madgwick filter | **INFERRED / DOTTED** | LS |
| `/odometry/filtered` | not declared in the read pages | SLAM's odom remap target; EKF output topic not configured | **INFERRED / DOTTED** | LS, MN |
| `/scan` | not declared in `lidar.launch.py` | LiDAR scan; name comes from a launch-time probe / other pages | **INFERRED / DOTTED** | LS, MN |
| `/camera/image_raw` | `sensor_msgs/msg/Image` from an upstream **README** | appears only in a commented-out remap | **INFERRED / DOTTED** | LS |
| `/cmd_vel_nav_raw` | none found in the read pages | adaptive-side name in our contract; Lyra's mux publishes `/cmd_vel_raw`, a **different** topic with no consumer | **INFERRED / DOTTED** | contract file; DR (IMPL-001) |
| `/cmd_vel_raw` | `geometry_msgs/msg/Twist` | `cmd_vel_mux` output; no subscriber found, mux not launched | **CODE-PROVEN** publisher, **dead** on the live chain | CS |

> **Type conflict, reported not resolved (DOCSTRING / COMMENT):** the VEEROBOT Docs MCP pages say the velocity topics are `geometry_msgs/TwistStamped`; the Lyra source read for **CS** uses plain `geometry_msgs/msg/Twist` everywhere (`publish_stamped_twist: false`). These describe different stacks (`VEEROS` vs `lyra_ws`). Our simulator follows the **plain `Twist`** shape, consistent with the Lyra code, but does not materialise either message type.

## 2. The `cmd_vel` chain

```
joystick  ──Twist──> /cmd_vel_joy ─┐
Nav2 / autonav / avoidance ─────────┼──> cmd_vel_gate ──Twist──> /cmd_vel ──> lyra_bridge ──UART frames──> MCU
                    /cmd_vel_nav ──┘         ▲                                   │
                                             └── /lyra/armed (Bool) ─────────────┘
```

- `teleop_twist_joy_node` is remapped to publish `/cmd_vel_joy`; Nav2 `controller_server` and `behavior_server` are remapped from `/cmd_vel` to `/cmd_vel_nav` (**CODE-PROVEN**, CS/MN).
- `cmd_vel_gate` is the **intended** funnel: it subscribes to both `/cmd_vel_joy` and `/cmd_vel_nav` and is the only publisher of `/cmd_vel` **in the documented base launch chain** (**CODE-PROVEN**, CS).
- `lyra_bridge` subscribes to `/cmd_vel` and converts `linear.x` / `angular.z` into wheel speeds, clamped to `±max_wheel_speed` before framing (**CODE-PROVEN**, CS). The serial framing uses `0xAA 0x55`, sequence, command, length, payload and CRC16-CCITT (**CODE-PROVEN** for the encoding functions; the identity "STM32" and "matches STM32 implementation" are **DOCSTRING / COMMENT** only — no firmware was read).
- **Gate is not enforced (**CODE-PROVEN** conflict, CS):** three other workspace nodes publish `/cmd_vel` directly (`beetlebot_HControl.py`, `color_follower.py`, `traffic_controller.py`). Nothing in the cited files stops them driving the bridge, which listens unconditionally. Treat the gate as the intended funnel, not a guaranteed one.
- **Comment vs code (**DOCSTRING / COMMENT** vs **CODE-PROVEN**, CS):** the gate docstring says "manual disarm → immediate STOP", but with `auto_arm_for_nav=True` the joystick branch publishes without checking `armed`; a non-zero nav command older than 2.0 s can also be republished because the nav branch has no time check. The bridge keeps its **own** armed bit from telemetry status bit 0 and sends zeros while disarmed — whether it does at a given instant was **not observed here**.
- The gate's `pub_armed` publisher on `/lyra/armed` has **no publish call in the gate file** (**CODE-PROVEN** dead code, CS); the live publisher is the bridge.

## 3. Geometry and kinematics constants

**CODE-PROVEN by mother-side, read-only YAML check** — **Y-BR** = `D:\VEEEE\BeetleBot\lyra_ws\src\lyra_bridge\config\lyra_params.yaml`. The keys below were originally task-brief-supplied; mother re-derived them from that file, closing the first-pass provenance gap. The clamping behaviour remains described in **CS**.

| Constant | YAML key | Value | Confidence / provenance |
|---|---|---|---|
| `wheel_radius` | `wheel_radius_m` | `0.065` m | **CODE-PROVEN** — Y-BR |
| `track_width` | `track_width_m` | `0.377` m | **CODE-PROVEN** — Y-BR |
| `max_wheel_speed` | `max_wheel_speed_rad_s` | `15.7` rad/s (each wheel clamped to `±15.7`) | **CODE-PROVEN** — Y-BR (value); CS (clamp) |
| Wheel order | `protocol.py` docstring | four velocity floats labelled `[FL, RL, FR, RR]` | **DOCSTRING / COMMENT** — CS (see conflict note) |

Mother's read-only check of **Y-BR**, quoted verbatim below so it is independently checkable in this doc. This worker did **not** re-open the YAML; no runtime verification was performed:

```yaml
wheel_radius_m: 0.065
track_width_m: 0.377
max_wheel_speed_rad_s: 15.7
```

> **Wheel-label conflict (DOCSTRING / COMMENT, CS):** `protocol.py`'s docstring labels the four packed floats `[FL, RL, FR, RR]`, while an inline comment in `node.py` says `[FL, BL, BR, FR]`. The physical assignment of the labels is `meaning not documented in code`. We carry `[FL, RL, FR, RR]` as the stated docstring order only.

**Our simulator's geometry is deliberately different (DOCSTRING / COMMENT in `ros2_sim.py`):** the gym uses the repo's legacy `wheel_base = 0.32` and `SimConfig.max_speed = 0.55`. Do **not** read those as Lyra geometry.

## 4. Localization / fusion shape

- `wheel_odom_node.py` subscribes to `/wheel_ticks` (**RELIABLE**, depth 10), publishes `/wheel/odom` with `header.frame_id = 'odom'` and `child_frame_id = 'base_footprint'`; defaults `wheel_diameter_m = 0.13`, `track_width_m = 0.377`, `ticks_per_rev = 3600` (**CODE-PROVEN**, LS).
- The shipped `ekf_adaptive.yaml` reads **`odom0: /wheel/odom`** (x, y, yaw, vx) and **`imu0: /imu/data`** (vyaw only) (**CODE-PROVEN** config; LS). `/odom` is a **different topic** and its publisher node is not launched by the cited chain.
- The Madgwick filter node is launched conditionally (`use_imu`), but no cited file declares its output topic; `/imu/data` as its output is **INFERRED / DOTTED** (LS).
- SLAM's `slam_toolbox` remaps `scan := /scan` and `odom := /odometry/filtered`; neither output's publisher is proven in the read pages (**INFERRED / DOTTED** for the link, MN/LS).
- The adaptive-EKF "graceful degradation", "auto-ignored if fails" and "Phase 4 SLAM global correction" statements are **DOCSTRING / COMMENT** only (LS) — no such logic was read.

## 5. Nav2 facts

- `mode:=nav` starts seven Nav2 nodes plus a lifecycle manager; only `controller_server` and `behavior_server` remap `/cmd_vel` → `/cmd_vel_nav` (**CODE-PROVEN**, MN).
- The shipped `FollowPath` controller plugin is **`nav2_regulated_pure_pursuit_controller::RegulatedPurePursuitController`**, **not MPPI** — "FollowPath" is the only entry in `controller_plugins`, no MPPI class string appears, and mother confirmed the same class string plus `desired_linear_vel: 0.4` read-only in **Y-NAV** = `D:\VEEEE\BeetleBot\lyra_ws\src\lyra_nav2\config\nav2_params.yaml` (**CODE-PROVEN**, MN + Y-NAV).
- The **`speed_limit_topic` key is absent** from the shipped `nav2_params.yaml`: mother's read-only check of **Y-NAV** found no such key (**CODE-PROVEN verified absence**, Y-NAV). This closes the first-pass gap. Note that "no key in the shipped config" does not by itself prove what a running controller's parameter resolves to on any robot — no such runtime check was performed here.
- `SpeedLimit.speed_limit = 0.0` means **NO restriction, not a stop** — this is **Nav2 API semantics**, reflected in **our adaptive code** (`src/adaptive_robot/deploy/terrain_governor.py:47,203,227-231`, which enforces a non-zero floor; and `ros2/lyra_terrain_adaptive/lyra_terrain_adaptive/terrain_adaptive_governor_node.py:10,79,130-133`). It is **not** a value from **Y-NAV** and must not be attributed to the shipped Lyra config. Confidence for the semantic rule: **CODE-PROVEN in our repo** (enforced, not just commented) plus Nav2 API meaning; provenance = our adaptive code, not the YAML.
- Planner is `nav2_navfn_planner::NavfnPlanner`; AMCL motion model is `nav2_amcl::DifferentialMotionModel`; `amcl.yaml` is **not** the loaded file (`nav2_params.yaml` is) (**CODE-PROVEN**, MN).
- Several nodes can publish `/cmd_vel_nav` (Nav2, `lyra_autonav`, `obstacle_avoidance`), and only the gate subscribes; a listener cannot attribute a given command to a producer (**CODE-PROVEN** publishers / **INFERRED** attribution, CS/MN).

Mother's read-only check of **Y-NAV**, quoted verbatim below so it is independently checkable in this doc. This worker did **not** re-open the YAML; no runtime verification was performed:

```yaml
plugin: "nav2_regulated_pure_pursuit_controller::RegulatedPurePursuitController"
desired_linear_vel: 0.4
```

`speed_limit_topic` does **not** appear anywhere in that file.

## 6. External-session blocker and implementation decision

- **LiDAR — OBSERVED-BY-EXTERNAL-SESSION only, not verified here.** A separate operator session reported that an existing LiDAR process **holds `/dev/ttyUSB0`**, publishes **no `/scan`**, and is **absent from the ROS node graph**; consequently there was **no live obstacle sensor for a motion test**. This is a hardware-side blocker reported by that session, not observed or reproduced by this work. No motion/obstacle test should be claimed on the basis of it.
- **IMPL-001 decision (DR):** `lyra_ws` is **immutable** — no copies into it, no edits to any Lyra package or launch file. Adaptive code lives in a separate directory and hooks into the existing chain by **composition only** — a wrapper launch that *includes* Lyra launch files. No robot install, no launch, and no hardware actuation without separate explicit authorization.

## 7. Mapping to our `TOPIC_CONTRACT` (`src/adaptive_robot/sim/ros2_sim.py`)

The contract is **topic-name-shaped only**; our in-process `SimBus` records payload dicts, not ROS messages.

| `TOPIC_CONTRACT` key → value | Lyra-side fact | Confidence | Note for the simulator |
|---|---|---|---|
| `final_cmd` → `/cmd_vel` | gate → bridge `Twist` | **CODE-PROVEN** | matches Lyra; remember the gate is intended, not enforced |
| `nav_cmd` → `/cmd_vel_nav` | Nav2 / autonav output | **CODE-PROVEN** | matches Lyra; multiple producers possible |
| `nav_cmd_raw` → `/cmd_vel_nav_raw` | no Lyra counterpart; Lyra's mux uses `/cmd_vel_raw` (dead) | **INFERRED / DOTTED** | adaptive-side name; do not present as a Lyra topic |
| `odom` → `/odom` | `/odom` publisher exists but is not launched; live input is `/wheel/odom` | **CODE-PROVEN** publisher / **INFERRED** live use | our `/odom` is a sim abstraction, not the launched Lyra path |
| `imu` → `/imu/data_raw` | bridge raw `Imu` | **CODE-PROVEN** | matches Lyra |
| `scan` → `/scan` | no publisher declaration in the LiDAR launch | **INFERRED / DOTTED** | matches the probed name only; treat as symbolic in sim |
| `wheel_rpm` → `/wheel_rpm` | bridge `Float32MultiArray` | **CODE-PROVEN** | matches Lyra |
| `speed_limit` → `/speed_limit` | shipped `nav2_params.yaml` has **no `speed_limit_topic` key** (**CODE-PROVEN** absence, Y-NAV); `/speed_limit` is an adaptive-side topic; `SpeedLimit 0.0` = no restriction is Nav2 API / our adaptive code, **not** from that YAML | **INFERRED / DOTTED** for the topic; **CODE-PROVEN** for the key absence (Y-NAV) | not a proven Lyra live topic; do not treat `0.0` as a stop |
| `terrain_prob` → `/terrain/probabilities` | not in the Lyra pages | **INFERRED / DOTTED** | adaptive-only, sim-internal |
| `decision` → `/terrain/decision` | not in the Lyra pages | **INFERRED / DOTTED** | adaptive-only, sim-internal |

## 8. Explicitly not claimed

- No hardware identity, firmware behaviour, serial-port binding, or real-robot validation is asserted; "STM32" appears only as a **DOCSTRING / COMMENT** in the source.
- No claim that `/scan`, `/odometry/filtered`, `/imu/data`, `/cmd_vel_nav_raw` or `/speed_limit` are code-proven live topics on the Lyra path. `/odom` is likewise **not** claimed as live: its publisher is **CODE-PROVEN** in `odom_node.py`, but that node is not launched by the cited chain and its live use is unproven.
- No claim that our simulator uses Lyra geometry, launches Lyra nodes, or reproduces the external session's LiDAR state.

## 9. Remaining risks

1. **CLOSED by mother-side re-derivation.** `wheel_radius_m = 0.065`, `track_width_m = 0.377` and `max_wheel_speed_rad_s = 15.7` are now **CODE-PROVEN** from Y-BR, and the absence of `speed_limit_topic` from the shipped config is **CODE-PROVEN** from Y-NAV (paths in §3 and §5). No runtime parameter check was performed. `SpeedLimit.speed_limit = 0.0` = no restriction remains attributed to Nav2 API semantics / our adaptive code, **not** to that YAML.
2. `/odom`, `/scan`, `/imu/data`, `/odometry/filtered`, `/cmd_vel_nav_raw`, `/speed_limit` remain **INFERRED / DOTTED**; a future worker with source access should confirm or downgrade them before any real integration claim.
3. The `Twist` vs `TwistStamped` conflict and the `[FL, RL, FR, RR]` vs `[FL, BL, BR, FR]` wheel-label conflict are recorded, not resolved.
4. The LiDAR blocker is second-hand; it must not be reused as evidence that any motion test occurred or that a sensor is live.
