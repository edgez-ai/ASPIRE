# Mechanical arm simulations

These CPU MuJoCo examples use the in-process LwM2M resource contract from the PushT branch. The Cartesian table arm and the planar reach arm are generic simulation models. Coordinates and openings use metres. Each run resets its scene.

## Numbered grid transfer

The application maps each grid's slots 1�9 left to right, top to bottom. Its planner selects the cube, sequences approach, grasp, lift, carry, lower, release and retract, and checks all nine final poses. The table arm exposes capabilities, reset, an XYZ/opening command and measured state at `/33011/0/0` through `/33011/0/3`. A separate RGB-D observer reads a movable camera. Colour segmentation and calibrated back-projection estimate cube positions; missing detections remain unknown. Observer Execute changes its own camera pose; the arm accepts no camera commands. Simulator truth is used only for a post-task placement audit. Finger contact and friction move the free bodies in MuJoCo. This example uses a deterministic task planner and requires no API key.

From the repository root in PowerShell, with the existing PushT Python dependencies and MuJoCo installed:

```powershell
$env:PYTHONPATH = 'src'
python plugins/arm_sim/grid_transfer.py transfer --source 3 --target 7 --record outputs/arm_sim/grid-3-7.json
python plugins/arm_sim/grid_transfer.py replay outputs/arm_sim/grid-3-7.json
```

## Planar reach demonstration

The separate two-link arm accepts table-frame XY waypoints. Sol chooses waypoints from metric state. The device adapter handles inverse kinematics and position control. Reaching requires a tip error of at most 2 mm and a joint-speed norm of at most 0.02 rad/s.

```powershell
python plugins/arm_sim/reach.py record outputs/arm_sim/reach-7.json --seed 7
python plugins/arm_sim/reach.py replay outputs/arm_sim/reach-7.json
```

Recording a reach demonstration requires the configured Sol API key. Both replay commands run offline.

## Three-view transfer study

The front, back and diagonal presets move one calibrated camera; each run uses one view.
Sol selects four metric grasp parameters from the front image. The task sequencer, colour
segmentation, calibration and inverse projection are provided by the application. Each
view estimates the source position again. Compare the same three slot pairs across views.
The saved trace contains the estimated objects, low-level commands and measured feedback.

```powershell
python plugins/arm_sim/view_study.py outputs/arm_sim/view-study
python plugins/arm_sim/view_study.py outputs/arm_sim/repeat --advice outputs/arm_sim/view-study/advice.json
```

## Closed-loop visual policy

Run `python plugins/arm_sim/visual_policy.py outputs/arm_sim/policy-run` with the same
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
$env:PYTHONPATH = 'src'
python plugins/arm_sim/r1_seven.py --source 3 --target 7 --video outputs/arm_sim/r1-seven-source3-target7.mp4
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
python plugins/arm_sim/r1_seven.py --dimensions my_arm.json --source 3 --target 7
```

调整单段长度会等比例缩放该段的网格（含碰撞几何）、质心和下一个安装点；
质量与惯量使用恒定密度的相似缩放近似。关节方向和转角限位继续使用官方数据。
如果实物只有某一轴的尺寸改变，或者安装角度也不同，需要实测偏移或 CAD/URDF 进一步校准。

### Seven-axis imitation example

[Preview the trained policy](samples/r1-seven-3-to-7/r1-seven-trained.mp4) · [Evaluation results](samples/r1-seven-3-to-7/results.json) · [Saved policy](samples/r1-seven-3-to-7/policy.npz)

To reproduce the run with the default dimension profile, execute
`python plugins/arm_sim/r1_imitation.py outputs/arm_sim/r1-training-new` from the repository root with the Python path above. The destination must be new.

### 从七轴示范提取参数化搬运脚本

`pick_place(env, skill, pick_position, place_position)` 使用工作台坐标系的两个三维支撑面位置（米）。示范中的工具姿态、相对偏移和夹爪动作写入 JSON，执行时通过 IK 重算七轴目标。当前示范覆盖水平台面和相同方块，工具朝向沿用示范。CLI 会检查抬起、释放、撤离以及九个方块的最终位置。

```powershell
$env:PYTHONPATH = 'src'
python plugins/arm_sim/r1_transfer_skill.py teach outputs/arm_sim/parameter-skill/skill.json
python plugins/arm_sim/r1_transfer_skill.py run outputs/arm_sim/parameter-skill/skill.json --source 3 --target 7
```

The v2 skill file stores an ordered list of capability calls. Arguments can be a
literal, a named input, or a numeric vector relative to a named input. The
[shared runner](../../src/cap_harness/parameterized_skill.py) binds the full sequence before
dispatch. The R1 adapter determines the appropriate reference point, coordinate
frame, tool orientation, inverse kinematics and physical success checks.
Existing v1 transfer JSON files can still be passed to the same run command.

### Learn a replayable script during Sol-guided simulation

From the repository root with `src` on PYTHONPATH, run
`python plugins/arm_sim/sol_transfer_training.py learn-live outputs/arm_sim/live-training`
with a new output directory. Sol plans each pick and place phase from numeric
simulator observations. The runner records the actual command and before/after
state. It retries failed demonstrations with their execution history. Only
verified demonstrations are sent for script synthesis. Development failures are
fed back for up to three candidate versions. A frozen candidate runs locally on
three separate transfers; only a passing candidate is exported as `skills.json`.
Replay with `sol_transfer_training.py run <skills.json> --source 2 --target 5`.
The example supplies the phase names, geometry and gripper calibration.

For a paired memory experiment, run `plugins/arm_sim/measure_training.py OUT` in
separate processes with and without `--memory DB`. Use a copy of the training
collection for the memory condition. Both use the same train and test grid
pairs. The runner counts actual response and embedding requests separately in
`requests.json`. To review either condition, run
`python plugins/arm_sim/evaluate_transfer.py OUT/results.json --methods script sensor model --out OUT/evaluations.json`.
Script checks use simulation ground truth. Sensor checks use only finger and
tool readings and can abstain. The optional Sol reviewer receives measurements
without the script verdict and runs after training; its calls are additional.

### Geometry reconstructed from observations

The live R1 transfer and saved-skill paths use two fixed RGB cameras. Each estimates its pose from four visible source-board fiducials. Matching image points from synchronized views triangulate the board markers, base tags and cube-top squares. Missing or substantially occluded cube marks return unknown. Grid centres are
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
Replay success requires observed placement of all cubes, gripper release and tool
retraction. Witnessed lift is reported separately. Probability zero skips
intermediate checks and preserves startup and final observations.
Joint feedback still operates inside the motor controller. Training validation
uses probability one.

## 通过 LwM2M 切换到设备端点

网络回放通过 Eclipse Leshan **1.5.0 demo 管理 API** 读资源、执行命令。仿真进程向服务器注册两个独立客户端，共用一个 MuJoCo 世界。以下命令在仓库根目录运行，三个进程分别使用独立终端。Python 环境需要已有 R1 仿真依赖及 `aiocoap==0.4.17`（项目可选依赖 `lwm2m-sim`）。

```powershell
# 1. 使用 Leshan server demo 1.5.0 的 jar-with-dependencies
java -jar leshan-server-demo-1.5.0-jar-with-dependencies.jar -lh 127.0.0.1 -slh 127.0.0.1 -wh 127.0.0.1 -m plugins/arm_sim/lwm2m

# 2. 注册仿真客户端
$env:PYTHONPATH="src"
python -m cap_harness.task_plugins run r1 simulate-client --server coap://127.0.0.1:5683

# 3. 在另一个进程通过网络运行已有脚本
$env:PYTHONPATH="src"
python -m cap_harness.task_plugins run r1 run plugins/arm_sim/samples/sampled-replay-ten/skills.json --source 2 --target 5 --leshan-url http://127.0.0.1:8080 --observation-sample-rate 1
```

应用资源定义在 [lwm2m](lwm2m/) 中。机械臂和观察设备可分别用 `--arm-endpoint` 和 `--camera-endpoint` 指定。脚本与格位命令保留在 ASPIRE。设备契约如下：

| 端点 / 资源 | 操作 | 数据约定 |
|---|---|---|
| arm `/33013/0/0` | Execute | 参数 0–6 为 R1 J1–J7 的绝对位置，弧度，沿标定模型的正方向。 |
| arm `/33013/0/1` | Execute | 参数 0 为 Dex1 单侧滑轨目标行程，米。 |
| arm `/33013/0/2` | Read String | JSON，`q` 为七个实测关节角，`finger_positions` 为两个实测滑轨位置。仿真端另提供 `dq` 和 `actuator_tau`。 |
| arm `/33013/0/3` | Read String | 运动学标定 JSON：`schema=2`、`model_revision` 、底座标记在设备系中的坐标 `base_tag_centers_m` 和 `dimensions`（八段长度 mm、夹爪比例、TCP 偏移 mm）。 |
| camera `/33001/0/0` | Read Opaque | 第一台相机的 JPEG 预览。 |
| camera `/33001/0/2` | Read Opaque | 第二台相机的 JPEG 预览。 |
| camera `/33001/0/1` | Read String | JSON，`markers_m` 的键 0–2、3–5 分别代表两个板的三个基准点，次序为原点、列方向端点、行方向端点。`cubes_m` 按物体 ID 1–9 排列，未知位置为 null。另含相机实测的三个底座标记 `base_tags_m`。所有点为源板坐标系下的三维坐标，单位米。 |

真机驱动负责本地限位和动作执行；每次 Execute 在动作结束后返回 Changed，失败返回错误。脚本按此顺序读取新的观测，假定两端点在同一工位、共用标定坐标系，且回放期间由一个控制方操作。真机双 RGB 视觉网关需从实际画面生成上述观测值。端点命名、网络注册、资源数据类型、几何标定和动作完成语义都要匹配；主机从设备读取尺寸与 TCP 标定，结合相机实测的底座标记计算 IK/FK。首次对接可先读取两个端点的状态和标记资源核对。

自带的仿真客户端采用本机回环 CoAP NoSec，支持注册、续约、注销及上述单资源 Read/Execute。实际部署的设备连接及凭据由目标 LwM2M 服务器配置。网络模式目前覆盖已学脚本的回放；示教和录屏仍使用进程内仿真。

仿真端默认采用插件自带的 `r1_dimensions.json`。以 `simulate-client --dimensions <文件>` 启动时，端点公布实际用于建模的完整标定。网络回放在首个动作前读取该资源。缺少有效标定会终止启动。网络模式只接受端点提供的标定。

## 每个模拟工位独立适配

`adapt-instance` 接受显式的工位实例 ID。用已有脚本作为候选时，先在该工位执行两组开发任务，再验证另外三组搬运。全部成功后发布该工位自己的脚本版本；候选未通过时进入 Sol 示范、脚本生成和验证流程。首次没有候选时直接训练。训练使用该实例独立的 Chroma 目录。重新适配会保留旧版本，只有新版本通过验证才切换。Sol 训练需要 API 凭据并产生调用费用。

```powershell
python -m cap_harness.task_plugins run r1 adapt-instance bench-a --candidate plugins/arm_sim/samples/sampled-replay-ten/skills.json
python -m cap_harness.task_plugins run r1 replay-instance bench-a --source 2 --target 5 --audit-seed 4
```

可用 `--store` 指定根目录。每个实例保留尺寸快照、开发和验证观测，以及带版本引用的回放记录。可用 `adapt-instance --dimensions FILE` 改变工位尺寸；同一实例再次适配时默认沿用其活动版本的尺寸。相机重装后可显式分配新实例 ID。此入口目前使用本地仿真，实例 ID 由操作者指定。

工位可通过 `adapt-instance --base-offset-mm X Y` 配置底座在工作台坐标系中的水平平移，单位毫米。`--camera-yaw-deg` 单独设置相机组绕工作台中心的视角变化。两者各自保存到实例版本，回放自动加载。既有版本缺少底座配置时使用原始安装位置。安装位移只用于布置模拟设备。控制器使用视觉标记估计底座相对源板的位姿。

### 上、下工位的平移范围

上、下两处底座朝向台心，基准位置距中心 250 mm。每处沿自身前后、左右两个方向各允许 ±20 mm，范围见 [布局文件](cardinal_layouts.json)。正前指向台心，正右按面朝台心确定。平移只改变底座位置，基准安装角和相机角度保持不变。

```powershell
$env:PYTHONPATH = "src"
python plugins/arm_sim/cardinal_study.py up outputs/station-study --forward-mm 20
python plugins/arm_sim/cardinal_study.py down outputs/station-study --right-mm -20
```

### 双 RGB 回放验证进度

七轴机械臂通过 LwM2M 接收关节与夹爪指令。独立的观察端用两台普通 RGB 相机拍摄同一时刻的画面，通过格板和底座标记估计相对位姿。相机和格板在单次回放中固定，移动后需要重新标定。

**十次仿真回放全部通过。** 同一份离线脚本将源格 2 的方块搬到目标格 5，在上、下工位各测试了中心位置及前后左右各 20 mm 的偏移。每局都观察到了抬起，并在终局核对了全部九个方块的位置。搬运方块的水平落点误差为 4.7–6.0 mm。回放期间无需调用大语言模型。验证范围为带视觉标记的仿真工位，真机精度尚待测量。[逐局结果](samples/cardinal-replay/results.json)

**参考视频**：[上工位双相机同步回放（MP4，约 15 秒）](samples/cardinal-replay/up-dual-rgb.mp4)。左侧为相机 A，右侧为相机 B，可对照查看接近、夹取、抬起和放置时的遮挡。右上角在每次抽查后显示步骤编号和结果：✓ 表示符合预期，✗ 表示观测到偏差，? 表示证据不足。视频中九步均抽查，五次符合预期、四次证据不足，最终放置通过。

同一任务也保留了主相机单视角录像：[上工位](samples/cardinal-replay/up.mp4) · [下工位](samples/cardinal-replay/down.mp4)。

七轴方块技能可在示范和脚本归纳时选择工作台坐标系的 `grasp_yaw_deg`（0、90、−90、180 度）。工具始终从上方接近，一次搬运沿用同一水平朝向；已有脚本未声明角度时按 0 度回放。学习动作与离线执行使用同一旋转转换。
