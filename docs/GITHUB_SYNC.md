# 两台电脑通过 GitHub 同步代码

仓库：`https://github.com/lht010612/HoST-IsaacLab`（私有）。

使用方式为开发机写代码并推送，训练机拉取代码并训练。Git 同步提交和文件，
已运行的 Python 训练进程通常不会热更新；新版本在重新启动训练时生效。
运行中的实验应保持使用同一个代码版本，建议在下一次训练前拉取更新。

## 账号授权

私有仓库需要每台电脑分别授权。可以使用 GitHub CLI 的浏览器登录：

```bash
gh auth login --hostname github.com --git-protocol https --web
gh auth setup-git
```

如果 `gh` 不在 PATH 中，使用它的实际路径。本开发机的 CLI 位于
`/home/lht/.local/bin/gh`。登录过程由用户在浏览器完成，无需将密码或令牌
放入代码、脚本或聊天。GitHub CLI 只用于登录和初次创建仓库，日常同步依赖
Git 和 Python 3.8+。

## 开发机：自动提交并推送

```bash
cd /home/lht/HoST
./repo_sync.sh push --watch
```

该命令会自动将保存的代码修改、新文件和删除操作提交到当前分支，然后推送。
默认最多每 10 秒同步一次，文件连续 2 秒没有变化后才提交。需要保持脚本运行；
按 `Ctrl+C` 停止。自动提交不会等待你另行审查或运行测试，因此只在确实希望
自动上传当前工作目录修改时启用。

也可以只同步一次：

```bash
./repo_sync.sh push
```

## 训练机：首次克隆和自动拉取

先完成该电脑的 GitHub 授权，再克隆：

```bash
git clone https://github.com/lht010612/HoST-IsaacLab.git
cd HoST-IsaacLab
./repo_sync.sh pull --watch
```

训练机默认每 10 秒检查一次新提交，仅做快进更新。若本地存在未提交的修改，
会跳过拉取；若历史已经分叉或存在合并、变基操作，会停止并提示处理。
脚本不强制覆盖、不自动暂存到 stash、不自动处理冲突。

如果只需要在启动训练前更新一次，使用：

```bash
./repo_sync.sh pull
```

训练环境需要按 [Isaac Lab 说明](ISAACLAB.md) 在这台电脑上单独安装。各电脑的
`ISAACLAB_PATH`、`ISAACSIM_PATH` 使用本机路径，Git 不会同步安装好的 Conda
环境或 Isaac Sim 程序。

## 同步范围

同步源代码、任务配置、测试、文档、URDF 和原有机器人网格资源。训练输出
`outputs/`、`logs/`、模型权重、W&B 本地数据、Python 缓存和凭据文件已排除。
每台电脑各自保存训练生成的模型和日志。
原 HoST 仓库的提交历史保留，其中曾经提交过的原始权重仍存在于历史记录中；
本机新生成的训练权重和日志不会新增到提交中。

默认同步当前分支及其跟踪的远程仓库。为避免误推回原始 HoST 项目，脚本会
确认仓库名为 `HoST-IsaacLab`。同步间隔可调整，例如：

```bash
./repo_sync.sh pull --watch --interval 30
```

如需手动查看当前版本和修改：

```bash
git status
git log -1 --oneline
```
