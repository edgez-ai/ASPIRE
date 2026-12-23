# Mechanical arm simulations

These CPU MuJoCo examples use the in-process LwM2M resource contract from the PushT branch. The Cartesian table arm and the planar reach arm are generic simulation models. Coordinates and openings use metres. Each run resets its scene.

## Numbered grid transfer

The application maps each grid's slots 1�9 left to right, top to bottom. Its planner selects the cube, sequences approach, grasp, lift, carry, lower, release and retract, and checks all nine final poses. The table arm exposes capabilities, reset, an XYZ/opening command and measured state at `/33011/0/0` through `/33011/0/3`. A separate RGB-D observer reads a movable camera. Colour segmentation and calibrated back-projection estimate cube positions; missing detections remain unknown. Observer Execute changes its own camera pose; the arm accepts no camera commands. Simulator truth is used only for a post-task placement audit. Finger contact and friction move the free bodies in MuJoCo. This example uses a deterministic task planner and requires no API key.

From the repository root in PowerShell, with the existing PushT Python dependencies and MuJoCo installed:

```powershell
$env:PYTHONPATH = 'src;examples/pusht'
python examples/arm_sim/grid_transfer.py transfer --source 3 --target 7 --record outputs/arm_sim/grid-3-7.json
python examples/arm_sim/grid_transfer.py replay outputs/arm_sim/grid-3-7.json
```

## Planar reach demonstration

The separate two-link arm accepts table-frame XY waypoints. Sol chooses waypoints from metric state. The device adapter handles inverse kinematics and position control. Reaching requires a tip error of at most 2 mm and a joint-speed norm of at most 0.02 rad/s.

```powershell
python examples/arm_sim/reach.py record outputs/arm_sim/reach-7.json --seed 7
python examples/arm_sim/reach.py replay outputs/arm_sim/reach-7.json
```

Recording a reach demonstration requires the configured Sol API key. Both replay commands run offline.

## Three-view transfer study

The front, back and diagonal presets move one calibrated camera; each run uses one view.
Sol selects four metric grasp parameters from the front image. The task sequencer, colour
segmentation, calibration and inverse projection are provided by the application. Each
view estimates the source position again. Compare the same three slot pairs across views.
The saved trace contains the estimated objects, low-level commands and measured feedback.

```powershell
python examples/arm_sim/view_study.py outputs/arm_sim/view-study
python examples/arm_sim/view_study.py outputs/arm_sim/repeat --advice outputs/arm_sim/view-study/advice.json
```

## Closed-loop visual policy

Run `python examples/arm_sim/visual_policy.py outputs/arm_sim/policy-run` with the same
Python path. A CPU nearest-neighbour policy fits nine front-view teacher demonstrations
(81 decisions). Demonstrations come from the grid task sequencer. At test time it uses
calibrated RGB-D colour observations, the requested cube and destination slot, a known
table layout and motor encoder positions. It selects a demonstrated command relative to
the observed cube, destination, current carriage or home. The task sequencer and scene
truth are excluded from action selection. The arm is a three-prismatic-axis gantry:
the first three position-motor setpoints and jaw opening are in metres. Limits are
applied before execution and validated at the arm endpoint. Motor commands use Execute
on `/33011/0/4`; encoders use Read on `/33011/0/5`. Simulation truth scores the final
placement, open/retracted tool and preservation of the other eight cubes.

The run saves frozen weights, the training pairs, and per-action logs for three unseen
source/target combinations across three camera views, with a matched wrong-object
observation control. This tests view and slot reuse within this calibrated model.

## Unitree R1 seven-joint reference simulation

`r1_seven.py` downloads the pinned [official R1-7A model and Dex1 meshes](https://github.com/unitreerobotics/R1-7A/tree/e2faf3ec17f589db2139c51b020592a4a05f836b/assets/r1arm)
into the local output cache. Its simulated joint interface follows the [low-level SDK joint-coordinate convention](https://github.com/unitreerobotics/r1-7a_sdk/blob/a5ba3af1bce75afe3322b9b59d23e563c3b52c71/README.md).
The SDK represents q/dq/tau in URDF coordinates. The local Execute resource /33013/0/0
takes seven targets (J1–J7, radians), validates the MJCF limits and interpolates
position setpoints. /33013/0/1 takes a symmetric Dex1 finger slide displacement in
metres (one displacement per finger, independent of the arm); /33013/0/2 reads q,
dq, simulated actuator torque and both finger positions. /33001/0/0 on the separate
observer endpoint renders an RGB frame. This is a simulation-only joint-position
interface. No serial bus, hardware calibration or real motor SDK commands are used.

```powershell
$env:PYTHONPATH = 'src;examples/pusht'
python examples/arm_sim/r1_seven.py --source 3 --target 7 --video outputs/arm_sim/r1-seven-source3-target7.mp4
```

The example uses a scripted IK demonstrator with a known grid layout. The application
checks lift of the requested cube, placement and retention of the other eight cubes.
The earlier prismatic-arm visual policy has a different action space and has not
been trained on this reference arm.

### 用实测尺寸校准 R1 七轴模型

复制 [r1_dimensions.json](r1_dimensions.json)，仅填写需要覆盖的字段。长度单位为毫米。
每项是父坐标系原点到下一坐标系原点的**三维直线距离**，方向沿用官方模型。这些值来自固定版本 MJCF 的 body 偏移向量，测量时请对准关节坐标系原点；外壳总长和轴向投影不能直接代入。

| 配置项 | 测量起止点 | 默认值（mm，约） |
|---|---|---:|
| base_link | 基座原点 → J1 | 69.000 |
| Link1 | J1 → J2 | 46.900 |
| Link2 | J2 → J3 | 108.606 |
| Link3 | J3 → J4 | 87.625 |
| Link4 | J4 → J5 | 126.827 |
| Link5 | J5 → J6 | 107.202 |
| Link6 | J6 → J7 | 10.000 |
| Link7 | J7 → Dex1 安装原点 | 47.736 |

`dex1_scale` 是整个 Dex1 夹爪的等比例系数，默认 1。
`tcp_offset_mm` 是从 Dex1 安装原点到抓取中心在夹爪局部坐标系中的 [x,y,z] 偏移，原示范采用 [131,0,0]。
显式填写时按绝对毫米解释；省略时随夹爪缩放。示例部分覆盖配置：

```json
{"segment_lengths_mm": {"Link2": 110.6, "Link5": 109.0}}
```

```powershell
python examples/arm_sim/r1_seven.py --dimensions my_arm.json --source 3 --target 7
```

调整单段长度会等比例缩放该段的网格（含碰撞几何）、质心和下一个安装点；
质量与惯量使用恒定密度的相似缩放近似。关节方向和转角限位继续使用官方数据。
如果实物只有某一轴的尺寸改变，或者安装角度也不同，需要实测偏移或 CAD/URDF 进一步校准。

### Seven-axis imitation example

[Preview the trained policy](samples/r1-seven-3-to-7/r1-seven-trained.mp4) · [Evaluation results](samples/r1-seven-3-to-7/results.json) · [Saved policy](samples/r1-seven-3-to-7/policy.npz)

To reproduce the run with the default dimension profile, execute
`python examples/arm_sim/r1_imitation.py outputs/arm_sim/r1-training-new` from the repository root with the Python path above. The destination must be new.

### 从七轴示范提取参数化搬运脚本

`pick_place(env, skill, pick_position, place_position)` 使用工作台坐标系的两个三维支撑面位置（米）。示范中的工具姿态、相对偏移和夹爪动作写入 JSON，执行时通过 IK 重算七轴目标。当前示范覆盖水平台面和相同方块，工具朝向沿用示范。CLI 会检查抬起、释放、撤离以及九个方块的最终位置。

```powershell
$env:PYTHONPATH = 'src;examples/pusht'
python examples/arm_sim/r1_transfer_skill.py teach outputs/arm_sim/parameter-skill/skill.json
python examples/arm_sim/r1_transfer_skill.py run outputs/arm_sim/parameter-skill/skill.json --source 3 --target 7
```

The v2 skill file stores an ordered list of capability calls. Arguments can be a
literal, a named input, or a numeric vector relative to a named input. The
[shared runner](../../src/cap_harness/parameterized_skill.py) binds the full sequence before
dispatch. The R1 adapter determines the appropriate reference point, coordinate
frame, tool orientation, inverse kinematics and physical success checks.
Existing v1 transfer JSON files can still be passed to the same run command.

### Learn a replayable script during Sol-guided simulation

From the repository root with `src;examples/pusht` on PYTHONPATH, run
`python examples/arm_sim/sol_transfer_training.py learn-live outputs/arm_sim/live-training`
with a new output directory. Sol plans each pick and place phase from numeric
simulator observations. The runner records the actual command and before/after
state. It retries failed demonstrations with their execution history. Only
verified demonstrations are sent for script synthesis. Development failures are
fed back for up to three candidate versions. A frozen candidate runs locally on
three separate transfers; only a passing candidate is exported as `skills.json`.
Replay with `sol_transfer_training.py run <skills.json> --source 2 --target 5`.
The example supplies the phase names, geometry and gripper calibration.

For a paired memory experiment, run `examples/arm_sim/measure_training.py OUT` in
separate processes with and without `--memory DB`. Use a copy of the training
collection for the memory condition. Both use the same train and test grid
pairs. The runner counts actual response and embedding requests separately in
`requests.json`. To review either condition, run
`python examples/arm_sim/evaluate_transfer.py OUT/results.json --methods script sensor model --out OUT/evaluations.json`.
Script checks use simulation ground truth. Sensor checks use only finger and
tool readings and can abstain. The optional Sol reviewer receives measurements
without the script verdict and runs after training; its calls are additional.

### Geometry reconstructed from observations

The live R1 transfer and saved-skill execution paths use fixed calibrated RGB-D
cameras to locate six board markers and colour-coded cubes. Grid centres are
interpolated from observed markers. Tool position comes from forward kinematics
on joint encoders. While a cube is occluded, the tracker can propagate a recent
camera anchor for up to two simulation seconds under a fixed-orientation,
closed-gripper translation or stationary-object hypothesis. Reacquisition
replaces that estimate. Phase completion requires camera evidence; occlusion
can produce an uncertain result. Cached board calibration assumes stationary boards.

PushT calibrates its target from rendered images before an episode and fits the
observed T silhouette to estimate pose and coverage. Old state-based replays
retain their original adapter. Sol API calls are metered using returned token
usage. Arm demonstration attempts and skill synthesis have separate cost JSON
files; offline transfers record zero in their results. PushT includes action
selection and post-episode review in its chatgpt-cost.json.

Offline R1 execution localizes the board and cube once, then samples each
completed primitive independently. Set `run --audit-probability 0.25` (default)
and optionally `--audit-seed 4` to reproduce a sampling schedule. A sampled
check compares the predicted cube and tool positions against fresh observations
(20 mm intermediate tolerance). A confirmed deviation stops the remaining
commands. Occlusion and contact-limited jaw travel may give uncertain evidence.
The final placement check always runs with its original 8 mm tolerance.
The report separates placement verification from a witnessed lift. Without
a witnessed lift the full transfer may remain uncertain even when placement
is confirmed. Probability zero disables all intermediate task observations.
Joint feedback still operates inside the motor controller. Training validation
uses probability one.
