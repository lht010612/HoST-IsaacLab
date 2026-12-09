# HoST 的 Isaac Lab 迁移版本

本目录对应五个独立的 G1 起身任务。Isaac Lab 接口位于 `host_lab/`，原有
Isaac Gym 代码仍在 `legged_gym/`。迁移版本使用 HoST 原来的 23 自由度模型、
6 帧观测历史、四组奖励、多 Critic PPO，以及策略和价值平滑损失。

## 运行环境

使用 Python 3.11、Isaac Sim 5.1、Isaac Lab 2.3.x，以及该环境中的 PyTorch、
Gymnasium、NumPy、trimesh、TensorBoard。不要在该环境中安装 HoST 原来的
`conda_env.yml` 或旧 PyTorch，也不需要安装 Isaac Gym。

当前机器的可用启动组合为：

```bash
conda activate env_isaaclab
cd /home/lht/HoST
export ISAACLAB_PATH=/home/lht/IsaacLab
export ISAACSIM_PATH=/home/lht/Isaacsim
```

此处显式设置源码路径，是因为原 `env_isaaclab` 的可编辑安装和激活脚本仍指向
不存在的 `/home/lht/isaaclab_g1`。启动器只为当前进程添加有效源码路径，
不会修改 Conda 环境文件。其他机器将上述路径替换为自己的安装位置；使用
pip 安装 Isaac Sim 时可以不设置 `ISAACSIM_PATH`。

默认使用当前环境的 `python`。也可以通过 `HOST_PYTHON` 指定解释器。

## 查看五个任务

```bash
./host_lab.sh -l
```

| HoST 名称 | Isaac Lab / Gymnasium ID | 内容 |
|---|---|---|
| `g1_ground` | `HoST-G1-Ground-v0` | 平地仰卧起身 |
| `g1_ground_prone` | `HoST-G1-Ground-Prone-v0` | 平地俯卧起身 |
| `g1_platform` | `HoST-G1-Platform-v0` | 平台起身 |
| `g1_slope` | `HoST-G1-Slope-v0` | 斜坡起身 |
| `g1_wall` | `HoST-G1-Wall-v0` | 靠墙起身 |

训练入口同时接受上述短名称和 Gymnasium ID。`./host.sh -l` 仍列出原来的
7 个 Isaac Gym 任务。两个列表都无需启动仿真。

## 仿真与训练

逐个检查五个任务，每个任务使用独立的 Isaac Sim 进程：

```bash
./host_lab.sh -s --task all --num_envs 4 --steps 128 --headless
```

检查包括模型加载、456 维观测、四维分组奖励、有限数值，以及部分环境重置。
加上 `--check_training` 会为每个任务运行两次 PPO 更新，并保存、重新加载
checkpoint 后核对策略输出；可以用 `--max_iterations` 修改检查时的更新次数。

先运行小规模训练验证：

```bash
./host_lab.sh -t --task g1_ground --num_envs 64 --max_iterations 2 --headless
```

这条命令只进行两次 PPO 更新，然后自动保存并退出；`--headless` 表示不显示
仿真窗口。要持续训练，去掉 `--max_iterations 2`。要观察仿真窗口，同时
去掉 `--headless`，并可以先把 `--num_envs` 降到 16。

正式训练时去掉 `--max_iterations 2`，使用原任务配置的迭代数：

```bash
./host_lab.sh -t --task g1_ground --num_envs 64 --run_name ground --headless
./host_lab.sh -t --task g1_ground_prone --num_envs 64 --run_name prone --headless
./host_lab.sh -t --task g1_platform --num_envs 64 --run_name platform --headless
./host_lab.sh -t --task g1_slope --num_envs 64 --run_name slope --headless
./host_lab.sh -t --task g1_wall --num_envs 64 --run_name wall --headless
```

这些是分别训练五个策略的命令，按需选择或依次执行。根据显存再增加
`--num_envs`。日志和权重保存在 `outputs/isaaclab/<task>/<time>_<run_name>/`。
指定 `--checkpoint_path` 可以恢复训练。

## 奖励明细与物理量

每轮 PPO 更新后，终端会按独立区块显示，每个指标单独一行并对齐：训练速度与
损失、总 reward 与四组奖励、任务因子、各组奖励明细、物理量、课程控制参数、
本轮完成的回合统计，以及总采样步数、本次训练耗时和预计剩余时间（ETA）。
恢复训练时，迭代编号继续累计，耗时和 ETA 按本次启动的训练计算。
尚未完成回合时显示等待提示，不把未取得的回合统计显示为 0。
奖励公式、权重、四组 Critic 和
训练目标保持不变。五个 G1 任务共用这套显示逻辑。

先使用本地记录试跑，不连接 W&B：

```bash
./host_lab.sh -t --task g1_ground --num_envs 64 --max_iterations 2 --headless --logger tensorboard
```

| 输出 | 含义 |
|---|---|
| `Reward groups` / `Reward/*` | 本轮所有环境、所有采样步的平均奖励，四组相加等于 `Mean step reward`；不等同于整局累计得分 |
| `Task factors` / `TaskFactor/*` | 头部高度、身体朝向等任务因子的均值；计算任务奖励时先逐样本相乘，再取均值，因此不能直接相乘这几个显示均值来还原任务奖励 |
| `regu/style/target` / `RewardTerm/*` | 每个奖励项的实际正负贡献，已包含配置权重和控制周期；同组贡献相加等于该组奖励 |
| `head_above_feet` | 头部相对双脚平均高度，单位 m |
| `base_height` | 基座在世界坐标系中的高度，单位 m |
| `upright` | 身体直立程度：1 表示直立、0 表示横躺、−1 表示倒置 |
| `v_xy`、`omega_xy` | 身体水平线速度大小（m/s）、横滚/俯仰角速度大小（rad/s） |
| `joint_speed_rms` | 每个环境的关节速度均方根，再跨环境和采样步平均，单位 rad/s |
| `torque_rms`、`torque_peak` | 力矩均方根（Nm）、本轮记录时刻的最大绝对关节力矩（Nm） |
| `action_delta_rms` | 相邻控制步策略动作变化的均方根 |
| `joint_limit_excess` | 超出关节软限制的总角度，单位 rad，越接近 0 越好 |
| `Control` | 动作缩放、每个受力刚体的辅助拉力、进入主动控制阶段的样本比例 |

奖励因子和分项直接复用奖励计算结果，物理量在自动重置前记录。统计在 GPU
上累积，每轮结束统一转到 CPU，不逐环境打印。除 `torque_peak` 取最大值外，
物理量均为本轮均值；力矩统计采样于策略步边界，不覆盖每个物理子步。

每轮完整数值同时写入训练目录的 `metrics.jsonl` 和 TensorBoard。
`Physics/above_height_gate_fraction` 仅表示超过基座高度门槛的比例，不表示
已经完成并保持站立的成功率。

播放迁移版本训练的权重，省略 `--headless` 会打开窗口：

```bash
./host_lab.sh -p --task g1_ground --num_envs 1 \
  --checkpoint_path /path/to/model_12000.pt
```

播放默认持续运行，按 `Ctrl+C` 或关闭仿真窗口退出；回合结束后环境会自动重置，
继续播放同一策略。需要限制总播放步数时，可添加 `--steps 3000`，对应约 60 秒
仿真时间。快速检查 `--mode smoke` 未指定 `--steps` 时仍默认运行 128 步。

窗口在应用初始化、着色器编译和物理初始化期间可能暂时黑屏。尤其是更新
显卡驱动后，第一次启动可能需要重新编译着色器。看到 `[HoST] Playing` 才表示
已加载 checkpoint 并开始播放。`modify_collision_properties` 的警告不等同于
进程卡死；应结合终端是否继续输出、日志及进程状态判断。

建议使用 `./host_lab.sh -p`，它会检查 Python 版本并准备本次进程的 Isaac Lab
和 Isaac Sim 路径。直接运行 Python 时需先准备好这两者的环境；若 Conda
激活脚本仍引用已经移动的目录，应使用本机有效路径。

首次运行会将仓库自带的 URDF 转换为本地 USD，缓存于
`outputs/isaaclab/assets/g1/`。它不使用在线的 G1 模型。

Isaac Sim 5.1 的 URDF 导入器会给一些没有 visual 几何的辅助 link 生成悬空
`/visuals/...` 引用。启动器会自动清理缓存中的这些空引用，保留刚体、关节、
碰撞几何和真实的视觉模型。首次设置世界坐标系辅助力时可能出现
`external wrench frame ... False to True` 警告；这是显式选择世界坐标系的提示，
不表示训练失败。终端会逐轮打印 `Iteration`，结束时会打印 checkpoint 路径。

## 代码对应关系

MuJoCo 跨仿真播放使用单独入口 `./host_lab.sh -m`，见
[MuJoCo 验证说明](MUJOCO.md)。该入口复用本机 `unitree_mujoco` 的模型资源，
不启动 Isaac Lab；当前支持两个地面起身任务。

| 文件 | 职责 |
|---|---|
| `host_lab/env_cfg.py` | Isaac Lab 场景、物理和 URDF/执行器配置 |
| `host_lab/env.py` | 五个任务共用的仿真接口、关节映射、接触传感器、施力和重置 |
| `host_lab/state.py` | 独立于仿真器的状态缓冲、控制、终止判断和课程管理 |
| `host_lab/terrain.py` | 原始平台、斜坡和靠墙高度场生成 |
| `host_lab/legacy/` | 从原始源码生成的任务数学和有效配置快照 |
| `host_lab/rl/` | 独立命名空间下的 HoST 多 Critic PPO，避免与已安装的 `rsl_rl` 冲突 |
| `host_lab/adapter.py` | Isaac Lab 观测/结束标记到 HoST 多奖励接口的转换 |
| `host_lab/runner.py` | 训练、TensorBoard、保存与加载 |
| `scripts/lab.py` | AppLauncher、任务选择、训练、播放和检查入口 |

内部任务数学继续使用 `xyzw` 四元数和 URDF 深度优先关节顺序。
Isaac Lab 2.x 接口使用 `wxyz`，边界显式转换四元数并按关节名称映射。
控制为物理频率 200 Hz、策略频率 50 Hz，保留每个物理步的显式 PD 力矩计算。

辅助关键点和脚底辅助碰撞 link 保持独立；斜坡和靠墙任务保留起步时的水平拉力，
俯卧任务保留不按朝向限制的竖直辅助拉力。域随机化默认开启，
`--disable_randomization` 仅用于排查问题。

迁移中修正了零观测的 settling 步未写入 rollout、负向关节超速漏检、
结束与超时混淆以及重置时历史观测污染。保留四组奖励并分别估计价值，
没有将算法替换为普通的单 Critic PPO。

## 更新原始配置和测试

如果修改 `legged_gym` 中的任务配置或奖励函数，重新同步快照：

```bash
python scripts/sync_lab_tasks.py
python -m unittest discover -s tests -p test_host_lab.py -v
```

同步脚本只读取原始任务源码中的配置和纯数学函数，不导入 Isaac Gym。
正常训练直接使用生成文件。编辑生成文件的修改会在同步时被覆盖。

仿真步进和短程 PPO 检查只能证明接口可运行；完整训练的收敛速度、成功率，
以及原 Isaac Gym checkpoint 的跨仿真器表现仍需要另外评估。

本机已验证的组合为 Isaac Lab 2.3.0、Isaac Sim 5.1 和 RTX 4060 Laptop。
五个任务均通过 4 个环境、128 步的 GPU 步进和部分重置检查；每个任务均
完成两次 PPO 更新及 checkpoint 保存/加载核对。另验证了正常训练入口
（16 和 64 个环境、各两次更新）与播放入口，以及 8 项 CPU 测试。测试日志位于
`outputs/isaaclab/smoke_all_isolated.log` 和 `outputs/isaaclab/training_verification.log`。
