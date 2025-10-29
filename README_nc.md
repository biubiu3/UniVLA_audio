# UniVLA — 数据采集、训练与推理（NC）

简要说明：本文档记录在 JT 终端和服务器上进行数据采集、训练与推理的常用流程和关键命令，包含安全提示与常见路径说明。

## 目录
1. 数据采集（在 JT 上）
2. 训练 UniVLA（在服务器上）
3. 推理（逐步测试训练效果）
4. 注意事项与常见路径

---

## 1. 数据采集（在 JT 上）
步骤概览：
- 进入指定 Docker 容器与路径
- 运行采集脚本并筛选数据
- 将筛选后的 h5 文件复制到服务器

操作示例：
1. 进入容器并切换目录
```bash
# 进入 maniskill:v0.1(test) 容器后：
cd /data/imitation/gsnet_franka_grasp_nc
```

2. 采集数据（左臂抓取瓶子任务）
```bash
python collect_nc_multicam_audio.py
```

3. 筛选数据（移除静止帧）
```bash
python filter_episode.py
```

4. 将筛选后的 h5 文件夹复制到服务器（示例）
```bash
# 示例 scp 命令，根据具体主机与路径替换，或者直接usb拷贝
scp -r filtered_h5_folder user@server:/path/to/destination
```

---

## 2. 训练 UniVLA（服务器上）
步骤概览：
- 编辑训练脚本参数（例如 batch_size、grad_accumulation_steps）
- 使用 torchrun 并行训练
- 日志与 ckpt 存放位置说明

操作示例：
1. 编辑训练脚本（finetune_realworld_multi.py），根据集群资源调整参数。

2. 启动训练（示例）
```bash
nohup torchrun --nproc_per_node=4 finetune_realworld_multi.py > train0930.log 2>&1 &
```

3. 检查模型与日志
- 训练检查点保存在：`real_world_log`
- 可通过 wandb 登录查看训练曲线（若已启用）

---

## 3. 推理（一步步测试训练效果）
流程概览：
- 本地可视化检查单个 episode
- 启动服务器端推理服务
- 使用客户端脚本进行回放或实时推理（含真实机器人推理）

步骤与说明：
1. 本地单条回放可视化
- 编辑 `real_world_deployment_chunk.py` 中的 ckpt 路径和要推理的 episode 路径，运行脚本输出图像，初步判断网络效果。

2. 启动服务端大模型推理
```bash
# 在服务器上启动
python server_inference.py
```

3. 在服务器上测试客户端回放
```bash
# 测试网络连接并查看推理结果视频
python client_terminal_replay.py
python read_data_infer.py
```

4. 在 JT 终端（机器人端）测试连接与回放
```bash
# 在终端 JT 上运行
python client_terminal_replay.py
python read_data_infer.py
```

5. 真实机器人推理（非常危险，必须有人在现场监控并准备急停）
- 编辑 `read_data_infer_realworld.py`：
  - 先用离线 episode 测试！请将 `episode` 设为具体的 h5 文件路径（机器人会按记录动作运动）。
  - 要真实在线推理，将 `episode = None`（机器人将进行真实推理并运动）。

强烈提示：任何实机推理运行前务必确认急停装置、大范围安全与现场人员就位。

---
