# 技术路线：Bonsai × NInfer × KVMem（v0.2.0）

## 目标和边界

把 27B 三值权重、单 GPU 原生推理和检索式长上下文接到同一条可运行路径，并在 8GB Windows 笔记本/台式显卡上压榨出接近硬件带宽极限的真实解码吞吐，同时向本地 Agent 提供稳定、可取消、可续接的 OpenAI 兼容 API。

本页区分实现机制、运行配置和验收证据，明确区分已完成的 SM89（RTX 4070 Laptop 8GB）实测与待补测的目标硬件（RTX 5060 / SM120）。

## 1. 权重与 artifact

源模型使用 PTQ1_0 三值表示；Native 消费 v3 `.ninfer`，不是在运行时用 GGUF 模拟另一套后端。转换器负责物理对象和逻辑绑定；loader 按实际组件绑定 Text、Vision 和 MTP。

消融变体从固定公开版本移入 98 个 writer 矩阵，保持格式和形状。其余 965 个原生对象逐字节保留；artifact ID 和缓存目录同时隔离，不能续接另一套权重计算出的 KV。

源码入口：`tools/artifact/reader.py`、`src/models/qwen3_5/load/mtp.cpp`。

## 2. 不同的 KV 页面合同

Native 以 64-token Device 页组织 KV，KVMem 本地合同使用 128-token 块/槽。`KVMemPageBackend` 实现 `kvmem::KvMemBackend`，把一个 KVMem 块映射为两个 Native 页，沿用 Native Host KV 布局归档和恢复。

代码：`src/models/qwen3_5/program/storage/kvmem_page_backend.h`、`src/models/qwen3_5/program/storage/kvmem_page_backend.cpp`。

## 3. CPU 历史与 GPU 工作集

逻辑上下文默认配置为 **128K 输入 + 16K 生成预留（147,456 总上下文）**。CPU 保留完整逻辑历史，GPU 维护选中的检索工作集和当前生成窗口；逻辑位置不因检索重排而改变。

Host 存储按 Runtime 私有、按需增长（修改保留在 `third_party/kvmem/kvmem/include/kvmem/kvmem_backend.hpp` 与 `third_party/kvmem/kvmem/src/host/kvmem_runtime.cpp`）。

针对 8GB 显卡在 Windows 桌面常驻应用占用约 1.0–1.5 GiB 显存的现实环境，v0.2.0 默认一键脚本采用 `rk2v4-e8` + `20480` GPU 物理池（`4096` 历史 + `16384` 输出预留），兼顾完整 128K/16K 逻辑规格与一把稳启；空闲显存充裕时可切换至 `rk4v4-e8` + `24576`。

## 4. 混合注意力与恢复

满注意力 KV 与线性注意力/GDN 循环状态不是同一种数据。检索到一组 KV 不足以恢复执行，还需要与精确 token/位置/媒体身份匹配的循环边界状态。

入口：`src/models/qwen3_5/program/planning/request_plan.cpp`、`src/models/qwen3_5/program/prefix_identity.cpp`、`src/models/qwen3_5/program/storage/kvmem_conversation.cpp`。

## 5. v0.2.0 CUDA Kernel 与投机解码优化

### 5.1 T5 A8 三值线性算子重写
入口：`src/ops/linear/t5/{t5_a8.cuh,t5_project.cu,t5_embedding.cu}`。
- **分解式 $H_{32}\otimes H_{32}$ 双屏障 Hadamard**：大幅削减激活预处理阶段的共享内存同步与指令开销。
- **无依赖异步装载（`load_unit_raw` / `shift_unit_raw`）**：打破原有装载与移位串行链，提升指令级并行度。
- **`kFloatMagic` 整数转浮点**：在 `gemv_kernel` 与 `small_t_kernel` 中替换 SM89 上仅 1/4 速率的 `I2F` 指令。
- **8-warp Tensor Core `small_t_kernel<1..2, 8>`**：针对窄 N / 高 K 投影（如 `mlp down 5120×17408`）以及 MTP2 + 3-gram 验证窗口（`T = 1..8`）优化调度；单算子实测 `T=3` 耗时由 `165.9 µs` 降至 `98.9 µs`（**+67.7%**，有效带宽 `197.2 GB/s`），全模型 `T=1..8` 延迟几乎平坦（`26.5–30.5 ms`）。

### 5.2 Q8 K-Split MMA 双缓冲
入口：`src/ops/linear/q8/{q8_ksplit_mma.cuh,shapes/n14336_k5120.cu}`。
- 在 `ActiveCols <= 4 && kTileCols == 8` 的解码与小批量投机场景下启用 2-stage `cp.async` 双缓冲与紧凑 4-row 激活暂存（24 KiB SMEM，0 寄存器溢出）。

### 5.3 投机解码甜点配置
- 推荐 `--spec mtp --draft-tokens 2 --ngram chain --ngram-n 3 --ngram-min 3 --ngram-max 7`：总验证窗口 `W = 8` 正好落在 `small_t_kernel<1>` 单 Tile 甜点，避免 `NTiles = 2` 的寄存器/占用率断崖。
- 明确禁用 `--lm-head-draft`：Bonsai 2 的 T5 `output_head` 仅 258 MB，而 Q4 提案头占 357 MB，启用反而在 8GB 卡上引发 WDDM 显存换页暴跌。

## 6. v0.2.0 KVMem 热路径与主机同步优化

- **16 层 GPU 融合规约内核**：新增 `ops::attention_feature_sum_layers`（`include/ninfer/ops/attention_feature_sum.h`、`src/ops/attention_feature_sum/`），消除逐层小内核启动与零碎 D2H 同步。
- **GPU 常驻 MTP Accepted Keys**：重写 `KVMemMtpAcceptedKeys`（`src/models/qwen3_5/program/storage/kvmem_mtp_accepted_keys.{h,cpp}`），将 64 KiB FP32 累加器常驻显存，仅在 128-token 块边界、取消或终态提交时刷回；同步将取消尾隐藏状态备份改为纯 GPU D2D，并将 `KVMemFeatureWorkspace` 升级为 `PinnedHostBuffer`。
- **8 MiB Pinned Ping-Pong DMA 与检查点复用**：`StateImageDevicePool::copy_to_host_pageable` 使用 8 MiB 双缓冲 Pinned DMA，`KVMemQueryBoundaryCheckpoint` 保留 1 槽预触页 144 MiB 回收池，大幅削减长上下文轮次切换抖动（`long_4k` 的 `dec_host` 从 `98.9 ms` 降至 `29.0 ms`）。

## 7. v0.2.0 稳定性与 API 修复

- **客户端超大 `max_tokens` 自动 Clamp**：`src/serve/generation_service.cpp` 在 `kvmem.enabled` 时将请求中的 `max_tokens` 与 `thinking.budget` 自动约束到 `generation_reserve_tokens + 1`，统一覆盖 OpenAI Chat/Responses 与 Anthropic Messages 协议，避免常见 Agent 客户端（默认发 32768/65536）直接失败。
- **64-token 页边界 `native_endpoint_reuse` 越界修复**：当 `--draft-tokens >= 2` 且前序会话停在 64-token 整数倍页边界（如 1024 tokens）时，`prefill.cpp` 原先在 `start_sequence` 阶段提前预映射 `initial_mtp_extent - 1` 个后端 token 导致实际页数比规划限额多 1 页（`actual=1/1/0/17` vs `expected=1/1/0/16`），且 `commit.cpp` 在独占主 KV 页为 0（全共享页）时会误判失败。v0.2.0 已在 `prefill.cpp` 中推迟至实际 prefill / exact-hit bridge 前按需扩容，并在 `commit.cpp` 中改为校验 `entitlement != 0`。
- **采样惩罚边界说明**：`src/ops/kernel/sampling_device.cuh` 中的 `frequency_penalty` 为全输出累计扣分（无滑窗衰减），在代码/SVG/长思考任务中设置正值会迅速罚死高频数字和语法标点。v0.2.0 便携脚本默认设置 `frequency_penalty=0.0, presence_penalty=0.0`。

## 8. Ada 与 Blackwell

SM89 / Ada 和 SM120 / Blackwell 的工具链、cubin、内核支持和调度分别处理；`integration/Build-Local.cmd` 已持久化 `-DNINFER_TARGET_SM_COUNT=36` 适配目标 SM 调度。SM120 产物仍需在对应架构上单独构建并在真实 RTX 5060 硬件验收。

## 9. 发布与验证

- Git 源码归档排除权重、聊天记录、个人凭据、会话缓存与原始实验日志。
- v0.2.0 增量包仅包含 SM89 引擎二进制、配套非系统 DLL 与便携版 `workbench/`，与 v0.1.0 离线权重完全解耦，方便快速迭代升级。
- 算子单测、Greedy A/B/C 零漂移核对、多场景吞吐、边界复用与一键启动冒烟已在维护机 RTX 4070 Laptop 8GB 完整闭环。
