# MuJoCo 跨仿真播放

入口位于 `scripts/mujoco_play.py`，也可用 `./host_lab.sh -m` 调用。
它加载本框架训练的 checkpoint，在 CPU 上执行 Actor 推理，直接向 MuJoCo
写入 PD 力矩，不需要启动 Isaac Lab、Isaac Sim、SDK2 或 DDS 通信程序。

## 环境与模型资源

在已经安装 HoST 所需 PyTorch、NumPy 的 Python 环境中安装：

```bash
conda activate env_isaaclab
python -m pip install -r requirements-mujoco.txt
```

默认读取 `~/unitree_mujoco/unitree_robots/g1/g1_23dof.xml` 及其网格。
可通过 `--unitree_mujoco_path /path/to/unitree_mujoco` 或环境变量
`UNITREE_MUJOCO_PATH` 修改资源位置。另一台电脑也需要准备这份资源。
程序在内存中添加平面和灯光，不改动原 `unitree_mujoco` 仓库。
原目录的 Python/C++ 仿真器配置不会被使用，也不会启用虚拟挂带。

## 播放

```bash
./host_lab.sh -m --task g1_ground \
  --checkpoint_path /path/to/model_12000.pt \
  --action_scale 0.25 --episodes 5
```

等效 Python 入口：

```bash
python scripts/mujoco_play.py --task g1_ground \
  --checkpoint_path /path/to/model_12000.pt \
  --action_scale 0.25 --episodes 5
```

默认每局运行任务配置中的完整回合长度。`--steps 1000` 可指定每局策略步数；
策略每秒执行 50 步，所以 1000 步对应 20 秒策略运行时间。
窗口打开后先等待，机器人受重力、被动关节作用和配置的关节阻尼影响，
不会执行策略推理。先点击仿真窗口使其获得键盘焦点，再按 `Enter`（主键盘或
数字键盘均可）启用策略。每一局都需要按一次 `Enter`。
按 `R` 立即重置当前局并重新等待 `Enter`，不消耗剩余局数；关闭窗口或
`Ctrl+C` 停止。等待时间不计入 `--steps`，观测历史持续更新，便于接管时
使用当前状态。无窗口 `--headless` 模式自动启动策略。

无窗口检查：

```bash
./host_lab.sh -m --task g1_ground \
  --checkpoint_path /path/to/model_10.pt \
  --action_scale 1.0 --headless --steps 100
```

必须按训练日志里的 `Control/action_scale` 选择缩放值。训练初期通常是 1.0，
课程完成后通常是 0.25；当前 checkpoint 没有保存各环境当时的缩放值，无法
从文件轮数准确推断。参数默认 0.25，不随测试回合自动调整。
每次验证都关闭辅助拉力、物理随机化、观测噪声和动作延迟，使用任务配置的
确定性初始姿态。还依赖辅助力的早期策略不应被当作自主起身策略。

## 对齐内容与结果

- 从 checkpoint 的 `env_cfg` 读取 PD 参数、动作裁剪、初始姿态和观测缩放，
  `train_cfg` 用于重建网络；兼容缺少配置元数据的旧文件时使用仓库任务配置。
- 策略输入为 6 帧 × 76 维：机体角速度、投影重力、23 个关节角、23 个关节速度、
  23 个动作及动作缩放。历史按旧到新排列，保留起步阶段的零观测和动作屏蔽。
- 按关节名称映射 23 个动作，额外 6 个 SDK 兼容电机槽位保持零控制。
- 物理步长采用配置值，通常 0.005 秒；每 4 个物理步推理一次。
  每个物理步重新计算 `q_target = q_current + action_scale * action` 和 PD 力矩，
  使用训练时的力矩上限。
- 模型保留 `unitree_mujoco` 自带的碰撞、惯量和关节被动参数。尤其是脚底碰撞
  与 HoST 的 URDF 不完全相同，跨引擎行为也可能不同。
- 平面滑动摩擦采用任务的 `terrain.dynamic_friction`，并通过接触优先级使该值
  生效。MuJoCo 的接触摩擦模型与 PhysX 的静／动摩擦模型并不完全相同。

终端显示基座高度和直立程度；汇总写到
`outputs/mujoco/<task>/<time>/summary.json`，包含资源路径、checkpoint 轮数、
动作缩放、关节映射、各局最终状态和最高基座高度。`--output` 可指定汇总路径。
汇总不声称起身成功率；需要结合窗口回放判断是否自主站起并保持稳定。

目前支持 `g1_ground` 和 `g1_ground_prone`。平台、斜坡和靠墙任务还需要
各自对应的地形和初始化，入口会拒绝这些任务，避免在平面上误测。
