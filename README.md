# ASPIRE: Agentic /Skills Discovery for Robotics

[Project Page](https://research.nvidia.com/labs/gear/aspire/) &ensp;|&ensp; [Paper](https://arxiv.org/abs/2607.00272)

<img src="assets/media/skill_discovery.gif" alt="ASPIRE discovering /skills across simulation and real-robot tasks" width="100%">

ASPIRE is a new type of continual learning: "training" is skill refinement instead of gradient descent. 

"Trained model" is a repo of sensorimotor skills instead of floating weights. 

“Distributed training” is a panel of agents each practicing a different skill instead of sharded minibatches.

## 场景插件

在安装了对应仿真依赖的 Python 环境中，从仓库根目录运行：

```powershell
$env:PYTHONPATH = "src"
python -m cap_harness.task_plugins list
python -m cap_harness.task_plugins run pusht --help
python -m cap_harness.task_plugins run r1 run plugins/arm_sim/samples/sampled-replay-ten/skills.json --source 2 --target 5 --audit-seed 4
```

插件目录包含全部场景代码、入口和专属测试。添加插件时，在 `plugins/<目录>/aspire-plugin.json` 声明 `{"api_version": 1, "id": "my-device", "entry": "main.py"}`，并将入口脚本放在同一目录。安装了宿主后，也可用 `ASPIRE_PLUGIN_PATH` 或 `--plugin-dir` 指向外部插件的父目录。插件通过 `StructuredMemory.for_plugin("observed_v1")` 打开自己的 Chroma 集合；`--memory-dir` 指定共享存储路径。插件 ID 和状态描述版本共同确定集合，成功、失败与权重在集合内筛选。

## News

- **[2026-10] ASPIRE v1.0 is out!** ASPIRE can now solve a Rubik's Cube, and it achieves 99% success on 80 LIBERO-Pro Goal / Object / Spatial / Long tasks and selected Robosuite, BEHAVIOR-1K tasks.

- **[2026-06] ASPIRE is out!** We achieve SOTA results on LIBERO-Pro, Robosuite, and BEHAVIOR-1K with Claude Opus 4.6! Also check out our table bussing sim-to-real demos!

## Real-World Results

<table>
  <tr>
    <th width="50%">Cross-embodiment sim-to-real</th>
    <th width="50%">Online real-world learning</th>
  </tr>
  <tr>
    <td><video src="https://github.com/user-attachments/assets/ce86d1c1-582e-4388-9eb8-2b9027252eec" width="100%" controls></video></td>
    <td><video src="https://github.com/user-attachments/assets/7fa4ea5c-bcae-4eb8-b0e6-3109af08c94d" width="100%" controls></video></td>
  </tr>
  <tr>
    <td><a href="https://github.com/NVlabs/ASPIRE/blob/v0.1/aspire/real/README.md">Long Horizon Table Bussing</a><br>Claude Opus 4.6 (sim), GPT-5.5 (real)</td>
    <td><a href="https://github.com/NVlabs/ASPIRE/blob/main/docs/system2.md#solve-a-rubiks-cube">Rubik's Cube</a><br>GPT-6 Astra</td>
  </tr>
</table>

<table>
  <tr>
    <td width="33%"><video src="https://github.com/user-attachments/assets/15e5946f-b26d-466e-aa44-c971e5756933" width="100%" controls></video></td>
    <td width="33%"><video src="https://github.com/user-attachments/assets/620eb33d-b9da-40cb-8d84-eb487f264585" width="100%" controls></video></td>
    <td width="33%"><video src="https://github.com/user-attachments/assets/18a8484f-a0bd-4574-9891-f5c49d906bc5" width="100%" controls></video></td>
  </tr>
  <tr>
    <td><a href="https://github.com/NVlabs/ASPIRE/blob/main/docs/system2.md#inverted-cup-nesting">Stack Cups</a><br>GPT-6 Astra</td>
    <td><a href="https://github.com/NVlabs/ASPIRE/blob/main/docs/system2.md#unscrew-and-pour">Unscrew Bottle Cap</a><br>GPT-6 Astra</td>
    <td><a href="https://github.com/NVlabs/ASPIRE/blob/main/docs/system2.md#pill-insertion-and-bottle-closure">Pill in Bottle</a><br>GPT-6 Astra</td>
  </tr>
</table>

## Model Scaling

<table>
  <tr>
    <th width="50%">Success vs. API cost</th>
    <th width="50%">LIBERO-Pro, Robosuite, BEHAVIOR-1K</th>
  </tr>
  <tr>
    <td><img src="assets/media/success_vs_api_cost.gif" alt="ASPIRE success vs. API cost across twelve coding-agent models" width="100%"></td>
    <td><img src="assets/media/benchmark_results.gif" alt="ASPIRE success rates on LIBERO-Pro, Robosuite and BEHAVIOR-1K by model" width="100%"></td>
  </tr>
  <tr>
    <th colspan="2">Stronger models discover better strategies</th>
  </tr>
  <tr>
    <td><video src="https://github.com/user-attachments/assets/f4b77674-2ada-4f10-a3de-8126d9512342" width="100%" controls></video></td>
    <td><video src="https://github.com/user-attachments/assets/9645e221-7f6c-4c6d-99b2-dce515afbf6e" width="100%" controls></video></td>
  </tr>
  <tr>
    <td><b>Book under a shelf</b><br>Opus 5.5 and Astra let go of the book and push it under the low shelf.</td>
    <td><b>Push a plate</b><br>Opus 5.5 clears the clutter first; Astra lifts the plate over it.</td>
  </tr>
  <tr>
    <td><video src="https://github.com/user-attachments/assets/d66e195f-93f8-403d-ab47-e098cba2f58b" width="100%" controls></video></td>
    <td><video src="https://github.com/user-attachments/assets/9c795d80-761a-48b4-838e-d20bcd905fd5" width="100%" controls></video></td>
  </tr>
  <tr>
    <td><b>Open the bottom drawer</b><br>Opus 5.5 and Astra tilt the gripper and hook the low handle, as the human does.</td>
    <td><b>Mug in the microwave</b><br>Opus 5.5 and Astra grasp the handle and slide the mug in upright.</td>
  </tr>
</table>

ASPIRE improves with the underlying model. On 10 LIBERO-Pro tasks, success rises from 15% (GPT-6 Luna) to 99% (Claude Opus 5.5), and the strongest models are not the most expensive: the green line marks the cost/success frontier. Across LIBERO-Pro, Robosuite and BEHAVIOR-1K, Claude Opus 5.5 reaches 97–100% success on every task.

## PushT 资源接口与脚本回放

Sol 示范与离线脚本共用同一个资源接口。图中的 endpoint 是进程内的 LwM2M 资源绑定。

```mermaid
flowchart TD
    S["Sol 示范 · ASPIRE 决策循环"] -->|选择动作| E["通用环境接口 ResourceEnvironment"]
    S -->|成功轨迹经验证后导出| R["离线回放脚本"]
    R -->|逐步重放已记录动作| E
    E -->|查询能力、执行动作、读取状态| A["执行端点 pusht-actuator"]
    E -->|读取画面| C["相机端点 pusht-camera"]
    A --> T["PushT 适配器 PushTTransport"]
    C --> T
    T <--> G["Gym PushT 仿真器"]
    T -->|返回状态或图像| E
    E -->|动作前后观测、动作、终止标志| V["任务评价器 PushTEvaluator"]
    V -->|统一 Feedback| E
    E -->|观测与反馈| S
    E -->|实测状态与反馈| R
```

动作和观测的字段由设备绑定定义。评价器把任务指标映射成统一反馈，记录来源、评价范围、步号、判定、成功与终止状态，以及可选评分。PushT 使用覆盖率和覆盖率变化；其他任务可以提供自己的指标。回放脚本从记录的初态启动，逐步核对实测状态和覆盖率，全程无需模型调用。

[通用接口与反馈结构](src/cap_harness/resource_environment.py) · [PushT 资源绑定与评价器](plugins/pusht/pusht_resources.py) · [回放实现](plugins/pusht/replay_runtime.py)

## Quick Start

### Run with a coding agent

To get started with ASPIRE, launch a coding agent such as Codex or Claude Code and enter the following prompt:

```text
Clone the main branch of https://github.com/NVlabs/ASPIRE/,
read the iterative-debugging skill (.claude/skills/iterative-debugging/SKILL.md) and
docs/libero-pro.md, and run the complete ASPIRE LIBERO-Pro Goal-Swap Quick Start for
all ten tasks in the libero_goal_swap suite.

Before executing, report the required GPUs, credentials, gated weights,
services, expected runtime, seed partitions, and output paths. Wait for
my confirmation before launching. Do not access real-robot code or instructions
(AGENTS.md, docs/system2*.md, docs/yam-real.md, src/cap_harness/yam_real/).
```

Before running, set up the host (CUDA, uv, and the Hugging Face token for the gated SAM3 weights) with [`docs/host-setup.md`](docs/host-setup.md).

**Reference agent environments:** ASPIRE is coding-agent agnostic. The simulation workflow is packaged as agent skills for Claude Code ([`.claude/skills/`](.claude/skills/)) and Codex ([`.codex/skills/`](.codex/skills/)): `iterative-debugging` and `evosearch`. [`AGENTS.md`](AGENTS.md) holds the execution rules for the real-robot System 2 agent ([operator runbook](docs/system2.md)) and is not needed for simulation runs.

### Reproduce full paper results

Name the suite and experiment explicitly. If neither is named, the agent should present this table and stop for selection.

<table>
  <thead>
    <tr>
      <th>Suite</th>
      <th>Experiment</th>
      <th>Runbook</th>
      <th>Video</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>LIBERO-Pro</td>
      <td>Iterative-debugging loop</td>
      <td><a href="https://github.com/NVlabs/ASPIRE/blob/main/.claude/skills/iterative-debugging/SKILL.md"><code>iterative-debugging/</code></a></td>
      <td rowspan="3"><video src="https://github.com/user-attachments/assets/15c0b425-9fe9-4313-8a5b-8c7da54c24b7" width="240" controls></video></td>
    </tr>
    <tr>
      <td>Robosuite</td>
      <td>Iterative-debugging loop</td>
      <td><a href="https://github.com/NVlabs/ASPIRE/blob/main/.claude/skills/iterative-debugging/SKILL.md"><code>iterative-debugging/</code></a></td>
    </tr>
    <tr>
      <td>BEHAVIOR-1K</td>
      <td>Iterative-debugging loop</td>
      <td><a href="https://github.com/NVlabs/ASPIRE/blob/main/.claude/skills/iterative-debugging/behavior/SKILL.md"><code>iterative-debugging/behavior/</code></a></td>
    </tr>
    <tr>
      <td>LIBERO-Pro</td>
      <td>Evolutionary Search</td>
      <td><a href="https://github.com/NVlabs/ASPIRE/blob/main/.claude/skills/evosearch/SKILL.md"><code>evosearch/</code></a></td>
      <td rowspan="2"><video src="https://github.com/user-attachments/assets/edd2e5e1-b7d6-408a-bb62-23729df14db2" width="240" controls></video></td>
    </tr>
    <tr>
      <td>Robosuite</td>
      <td>Evolutionary Search</td>
      <td><a href="https://github.com/NVlabs/ASPIRE/blob/main/.claude/skills/evosearch/SKILL.md"><code>evosearch/</code></a></td>
    </tr>
    <tr>
      <td>LIBERO</td>
      <td>Zero-Shot Transfer</td>
      <td><a href="https://github.com/NVlabs/ASPIRE/blob/v0.1/aspire/sim/.claude/libero/zeroshot-transfer/INSTRUCTIONS.md"><code>libero/zeroshot-transfer/</code></a></td>
      <td rowspan="4"><video src="https://github.com/user-attachments/assets/8676fa10-6719-477f-9d60-a4ad241a3de3" width="240" controls></video></td>
    </tr>
    <tr>
      <td>LIBERO-Long-Pro</td>
      <td>Library-Size Scaling</td>
      <td><a href="https://github.com/NVlabs/ASPIRE/blob/v0.1/aspire/sim/.claude/libero/library-size-scaling/INSTRUCTIONS.md"><code>libero/library-size-scaling/</code></a></td>
    </tr>
    <tr>
      <td>LIBERO-Long-Pro</td>
      <td>Inference-Time Scaling</td>
      <td><a href="https://github.com/NVlabs/ASPIRE/blob/v0.1/aspire/sim/.claude/libero/inference-time-scaling/INSTRUCTIONS.md"><code>libero/inference-time-scaling/</code></a></td>
    </tr>
    <tr>
      <td>Robosuite</td>
      <td>Debugging-Token-Ablation</td>
      <td><a href="https://github.com/NVlabs/ASPIRE/blob/v0.1/aspire/sim/.claude/robosuite/training-law/INSTRUCTIONS.md"><code>robosuite/training-law/</code></a></td>
    </tr>
  </tbody>
</table>


Before a paper-scale launch, the agent must report the selected tasks, seed schedule, expected trial count and runtime, GPU and credential requirements, services, and output paths, then wait for explicit confirmation.

### Reproduce the real-robot manipulation demos

Use the [System 2 operator runbook](docs/system2.md#reproduce-the-manipulation-demos)
to prepare a calibrated YAM station and launch a fresh agent with the appropriate
text-based task skill:

- [Rubik's Cube](examples/yam_real/rubiks_cube/TASK_CONTEXT.md).
- [Unscrew a bottle and pour](examples/yam_real/unscrew_bottle/TASK_CONTEXT.md).
- [Insert a pill and close the bottle](examples/yam_real/pill_in_bottle/TASK_CONTEXT.md).
- [Nest cups upside down](examples/yam_real/cup_stacking/TASK_CONTEXT.md).

The [manipulation skill entrypoint](.agents/skills/manipulation-tasks/SKILL.md)
routes the agent to these recipes. They provide grasp strategies, recovery, and
physical completion checks without requiring episode logs or fixed-coordinate
replays. The three new recipes are distilled from demo sessions, not a new
real-robot validation; the pill recipe explicitly distinguishes a seated cap from
verified final tightness. Re-ground the current scene and verify the actual outcome.

> [!WARNING]
> ASPIRE executes language-model-generated Python with full import access. Trial processes and watchdogs are not a security sandbox. Run generated code on an isolated host without credentials or sensitive mounts, restrict network access, and never grant a simulation agent access to physical hardware. Real-robot work requires the controls in [`aspire/real/AGENTS.md`](https://github.com/NVlabs/ASPIRE/blob/v0.1/aspire/real/AGENTS.md) and separate operator authorization.

## Contribution Guidelines

Start with [CONTRIBUTING.md](https://github.com/NVlabs/ASPIRE/blob/v0.1/CONTRIBUTING.md). Third-party contributions must include a Developer Certificate of Origin sign-off.

## License

ASPIRE material owned by NVIDIA or contributed under the project license is
available under the [Apache License 2.0](https://github.com/NVlabs/ASPIRE/blob/main/LICENSE). Third-party materials retain
their original terms. See [NOTICE](https://github.com/NVlabs/ASPIRE/blob/main/NOTICE) and the central
[licensing and compliance index](https://github.com/NVlabs/ASPIRE/blob/v0.1/LICENSES/README.md) before using or
redistributing the full stack.

## Citation

If you find ASPIRE useful in your research, please cite:

```bibtex
@article{lu2026aspire,
  title   = {ASPIRE: Agentic /Skills Discovery for Robotics},
  author  = {Runyu Lu and Yubo Wu and Ethan Kou and Haotian Lin and Letian Fu and Wenli Xiao and
             Ajay Mandlekar and Yinzhen Xu and Guanya Shi and Ken Goldberg and
             Ang Chen and Mosharaf Chowdhury and Jan Kautz and Yuke Zhu and Linxi "Jim" Fan and Guanzhi Wang},
  year    = {2026},
  journal = {arXiv preprint arXiv:2607.00272},
  url     = {https://arxiv.org/abs/2607.00272}
}
```

ASPIRE was developed by researchers from NVIDIA, the University of Michigan, the University of Illinois Urbana-Champaign, UC Berkeley, and Carnegie Mellon University.

### 从示范学习基础能力与组合脚本

设备适配器通过 LwM2M 资源读取观测、执行驱动命令。ASPIRE 的
`ToolRegistry.learn_skill(name, demonstrations)` 接收调用方已验证成功的示范。
每条示范包含任务参数 `parameters` 和有序的 `steps`，每步给出已注册的
`capability` 和实际 `arguments`。基础技能可以调用驱动能力，组合技能可用相同格式
调用已注册的基础技能。两者都可由 `ProgramExecutor` 按名称调用，执行轨迹包含子调用。

当前归纳器要求至少两条步骤对齐的示范，可学习常量、参数引用和固定向量偏移。
采集时应独立改变要泛化的参数；多种绑定都符合数据时，学习器会报告歧义。
技能发布前需在未参与归纳的输入上单独验证。设备的动作范围、成功判据及反馈由适配器和任务评价器提供。
照明设备的[两层技能示例](tests/test_parameterized_skill.py)展示了同一接口在机械臂以外的用法。

### Shared structured experience memory

The [state index](src/cap_harness/structured_memory.py) stores locally computed
coordinates in Chroma. Each adapter versions its domain, defines compatible
action/phase groups, and normalizes continuous state differences. Retrieval
filters on the group before ranking by L2 distance and evidence reliability;
successful and unsuccessful cases are queried separately. Missing coordinates
have an explicit mask. The R1 adapter represents tool, object, support and
gripper state; PushT uses its original block-frame geometry and three-step
history with a pusher-side filter. New domains define a descriptor and an
outcome evaluator. Indexing and querying require no embedding service.

Use `learn-live --memory DIR` for R1 and `direct.py --memory DIR` for PushT.
PushT's original geometry index remains available with `--memory-mode geometry`.
