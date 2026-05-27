# Agent RL Playground —— RunPod 操作手册

> 计划:**先用 GSM8K 算数 agent 热身**(学会 verl 的 agent_loop / 多轮工具调用框架),
> 跑通后再在 `recipe/` 里写自己的搜索工具,做最终的搜索 agent。
>
> 本手册只覆盖第一步:**GSM8K 算数 agent**。模型解数学题时调用 `calc_gsm8k_reward`
> 工具验证答案,用 GRPO 训练。不需要检索服务、不需要下大索引。

---

## 0. 租 RunPod 机器

- **GPU**:4× A100/H100 80GB(对应现成脚本 `run_qwen2.5-3b_gsm8k_multiturn_4xgpu.sh`)。
  预算紧可租 2 卡,见 §5 的调参说明。
- **镜像**:带 CUDA 12.x 的 PyTorch 官方镜像即可(如 `runpod/pytorch:2.4.0-py3.11-cuda12.x`)。
- **磁盘**:50GB 容器盘足够(模型权重 ~6GB + 数据很小,不像搜索要 132GB 索引)。
- **网络**:能访问 HuggingFace(下模型 Qwen2.5-3B + GSM8K 数据集)。

---

## 1. 拉你的 fork(已经准备好的分支)

```bash
cd /workspace
git clone -b agent-rl-play https://github.com/XinhaoTheo/verl.git
cd verl
```

> 这个分支已经把官方删掉的 `examples/sglang_multiturn/` 示例恢复回来了。

---

## 2. 装环境

```bash
# 用 uv 更快(可选,也可直接用 pip)
python3 -m pip install uv

# 安装 verl + sglang 后端
python3 -m uv pip install -e ".[sglang]"

# flash-attn 单独装(编译慢,耐心等)
python3 -m uv pip install wheel packaging
python3 -m uv pip install flash-attn --no-build-isolation --no-deps
```

验证:

```bash
python3 -c "import verl, sglang; print('verl + sglang OK')"
```

---

## 3. (可选)接 wandb 看曲线

```bash
export WANDB_API_KEY=<你的key>
# 不想用就把启动脚本里的 logger 改成 '["console"]'
```

---

## 4. 预处理数据(很小,几秒钟)

```bash
python3 examples/data_preprocess/gsm8k_multiturn_w_tool.py --local_save_dir ~/data/gsm8k
ls ~/data/gsm8k   # 应有 train.parquet / test.parquet
```

> 这个脚本会给每条数据挂上 `calc_gsm8k_reward` 工具的 `tools_kwargs`(含 ground_truth),
> 这是 agent 能调用工具并被打分的关键。

---

## 5. 跑训练

### 5a. 先冒烟测试(确认链路不报错,~10 分钟出第一个 step)

```bash
mkdir -p logs
bash examples/sglang_multiturn/run_qwen2.5-3b_gsm8k_multiturn_4xgpu.sh \
    trainer.total_epochs=1 \
    trainer.test_freq=-1 \
    2>&1 | tee logs/smoke.log
```

看到日志里开始 rollout、有 reward 数值、loss 在更新,就说明链路通了。

### 5b. 正式跑

```bash
nohup bash examples/sglang_multiturn/run_qwen2.5-3b_gsm8k_multiturn_4xgpu.sh \
    > logs/gsm8k_$(date +%m%d_%H%M).log 2>&1 &
```

### 只有 2 卡时的调整

脚本末尾追加覆盖参数(`$@` 会透传):

```bash
bash examples/sglang_multiturn/run_qwen2.5-3b_gsm8k_multiturn_4xgpu.sh \
    trainer.n_gpus_per_node=2 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.n=8 \
    data.train_batch_size=128 \
    actor_rollout_ref.actor.ppo_mini_batch_size=128
```

### 显存不够 / 想更便宜

- 换更小模型:`actor_rollout_ref.model.path=Qwen/Qwen2.5-1.5B-Instruct`
- 降 rollout 显存占用:`actor_rollout_ref.rollout.gpu_memory_utilization=0.4`
- 开 offload:`actor_rollout_ref.actor.fsdp_config.param_offload=True`

---

## 6. 怎么判断"在学东西"

- **reward 均值随 step 上升**:模型越来越会算对题(核心信号)。
- **日志里有多轮对话 + 工具调用**:能看到模型生成答案 → 调 `calc_gsm8k_reward` → 拿到 0/1 反馈。
- **val/test 准确率上升**(`test_freq` 控制频率)。

关键文件对照:
- 工具实现:`verl/tools/gsm8k_tool.py`
- 工具声明:`examples/sglang_multiturn/config/tool_config/gsm8k_tool_config.yaml`
- 训练配置:`examples/sglang_multiturn/config/gsm8k_multiturn_grpo.yaml`
- 多轮 agent 框架:`verl/experimental/agent_loop/`

---

## 7. 下一步(热身完之后)：搜索 agent

跑通 GSM8K 后,要做搜索就在 `recipe/my_search/` 里:
1. 仿照 `verl/tools/gsm8k_tool.py` 的接口,写一个 `search_tool.py`(调你的检索服务)。
2. 写对应的 `tool_config.yaml` 和一份 `run.sh`。
3. 检索后端可以先用一个迷你 HTTP 服务(返回假/小语料结果)跑通流程,再上真索引。

> 到那一步再细化,先把这份算数热身跑出 reward 曲线。
