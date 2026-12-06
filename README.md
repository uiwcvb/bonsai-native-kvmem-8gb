# Bonsai Native + KVMem · Windows / 8GB GPU

**Bonsai 27B 三值模型 × NInfer 原生推理 × KVMem 长上下文**，面向 Windows 低显存机器的原生页面集成、CUDA 热路径优化与一键部署。

## v0.2.0 实测成绩（SM89 / RTX 4070 Laptop 8GB）

相比 v0.1.0 基线，v0.2.0 在同一硬件与同一权重（`bonsai2_27b_vl_mtp.ninfer`，`--kvmem` + CUDA Graph）下的同条件端到端实测对比如下：

| 场景 | v0.1.0 基线 | v0.2.0 优化版（`MTP2/3 + 3-gram`） | 提升 |
|---|---:|---:|---:|
| `code_edit_peak`（代码局部修改） | 52.6 tok/s | **121.6 tok/s** | **2.31×** |
| `code_short`（短代码生成） | 44.8 tok/s | **63.6 tok/s** | **+42.0%** |
| `code_refactor`（代码重构） | 46.6 tok/s | **58.9 tok/s** | **+26.4%** |
| `long_4k`（9,496 prompt tokens 长上下文） | 46.0 tok/s | **55.7 tok/s** | **+21.1%** |
| Greedy SVG A/B/C 核对（`temperature=0`，1800 tok） | 28.6 tok/s（无投机） | **73.0 tok/s**（`MTP2+3-gram`） | **2.55×**（前缀与坐标逐 token 核对零漂移） |

> 边界说明：以上均为维护机 **RTX 4070 Laptop 8GB（Ada / SM89, 36 SMs, 256 GB/s）** 实测数据；`long_4k` 的 `dec_host` 同步开销从 `98.9 ms` 降至 `29.0 ms`。RTX 4060 / 5060 的实际速度随显存带宽与任务接受率变化；SM120（RTX 5060）仍需目标硬件实机验收。

## v0.2.0 核心更新

1. **T5 A8 / Q8 CUDA Kernel 深度重写**
   - `src/ops/linear/t5/{t5_a8.cuh,t5_project.cu,t5_embedding.cu}`：引入分解式 $H_{32}\otimes H_{32}$ 双屏障 Hadamard、异步无依赖 `load_unit_raw`、`kFloatMagic` 替换四分之一速率 `I2F`，并新增 8-warp Tensor Core `small_t_kernel<1..2, 8>`（`mlp down 5120x17408, T=3` 从 `165.9 µs` 降至 `98.9 µs`，**+67.7%**，带宽利用率达 `197.2 GB/s`）。
   - `src/ops/linear/q8/{q8_ksplit_mma.cuh,shapes/n14336_k5120.cu}`：新增 2-stage `cp.async` 双缓冲与紧凑 4-row 激活暂存（24 KiB SMEM，0 stack spill）。
2. **KVMem 热路径主机开销压缩**
   - 新增 16 层 GPU 融合规约内核 `ops::attention_feature_sum_layers`；将 `KVMemMtpAcceptedKeys` 64 KiB FP32 累加器常驻 GPU，仅在 128-token 块边界或终态刷回；`StateImageDevicePool` 改用 8 MiB Pinned Ping-Pong DMA，并回收 144 MiB 查询边界检查点缓冲区。
3. **关键稳定性修复**
   - **自动截断超额 `max_tokens`**：[src/serve/generation_service.cpp](Bonsai-Native-KVMem-v0.2.0-source.zip) 在开启 KVMem 时将客户端显式请求的 `max_tokens` 与 `thinking.budget` 自动 clamp 至 `generation_reserve + 1`，不再因 Agent 客户端默认发 `32768/65536` 报错 `requested output exceeds native KVMem generation reserve`。
   - **修复 MTP2+ 在 64-token 页边界复用崩溃**：修复 `draft_tokens >= 2` + `native_endpoint_reuse` 在 64-token 整数倍边界（如 1024 tokens）触发 `materialized sequence does not match its active entitlement: actual=1/1/0/17/0/0 expected=1/1/0/16/0/0` 的问题（`prefill.cpp` + `commit.cpp`）。
4. **便携一键 API 启动脚本与本地控制工作台（`workbench/`）**
   - 新增 `Start-Bonsai-API.cmd`（OpenAI 兼容 API + API Key 认证）与 `Start-Workbench.cmd`（零第三方依赖浏览器控制台）。
   - 默认提供 `128K` 逻辑上下文 + `16K` 输出预留（`rk2v4-e8` 20K GPU KV 池，桌面高显存占用下也能稳启），并修正了采样惩罚配置（保持 `frequency_penalty=0.0`，避免无滑窗累计扣分罚死数字与符号）。

## 三种发布目标

| 版本 | 架构 | 区别 |
|---|---|---|
| RTX 4060 正常包 | Ada / SM89 | 原版 Bonsai 2 27B PTQ1_0，保留 Vision/MTP（v0.2.0 提供 SM89 增量升级包） |
| RTX 4060 消融包 | Ada / SM89 | 与正常包同引擎、同容量、同运行参数，仅替换权重及缓存身份（可直接应用 v0.2.0 SM89 增量升级包） |
| RTX 5060 包 | Blackwell / SM120 | 独立架构引擎，完整档和手动小型回退档明确区分（v0.2.0 需按 SM120 独立重编） |

> 提示：完整含权重离线包（约 8.7 GiB / 包）保留在 [Release v0.1.0](https://github.com/uiwcvb/bonsai-native-kvmem-8gb/releases/tag/v0.1.0)；**v0.2.0 提供 SM89 增量引擎 + 工作台升级包（约 389 MiB，不含权重）**，已有 v0.1.0 权重的用户解压覆盖即可升级。

## 技术路线

```text
原版 / 消融 PTQ1_0 权重 → v3 .ninfer artifact
                      ↓
           SM89 / SM120 架构专用 Native 引擎（v0.2.0 T5/Q8 CUDA Kernel 重写）
                      ↓
      原生分页 KV / GDN 循环状态 / MTP2 + 3-gram 链式投机 / CUDA Graph
                      ↓
       128-token KVMem 块 ↔ 两个 64-token Native 页（16 层 GPU 融合特征归约）
                      ↓
       CPU 按需归档、历史检索、GPU 工作集与会话恢复（Pinned Ping-Pong DMA）
                      ↓
         OpenAI 兼容本机 API → 本地控制工作台 / Agent / 工具调用
```

详细技术细节请阅读：[TECHNICAL-ROUTE.md](TECHNICAL-ROUTE.md)。

## 源码与下载

- **v0.2.0 完整源码归档**：[Bonsai-Native-KVMem-v0.2.0-source.zip](Bonsai-Native-KVMem-v0.2.0-source.zip)
- **v0.2.0 SM89 增量引擎 + 工作台升级包（推荐已下载 v0.1.0 权重的用户）**：见 [Releases v0.2.0](https://github.com/uiwcvb/bonsai-native-kvmem-8gb/releases/tag/v0.2.0) 中的 `Bonsai-rtx4060-sm89-upgrade-v0.2.0.zip`
- **来源与改动清单**：[source-snapshot.json](source-snapshot.json)
- **源码归档校验和**：[SOURCE-SHA256.txt](SOURCE-SHA256.txt)

### 快速使用（SM89 升级包）

1. 解压 `Bonsai-rtx4060-sm89-upgrade-v0.2.0.zip`，将你的 `.ninfer` 模型放入 `models/` 目录（或直接将模型路径传给脚本）：
   ```cmd
   workbench\Start-Bonsai-API.cmd "D:\path\to\bonsai2_27b_vl_mtp.ninfer"
   ```
2. 默认监听 `http://127.0.0.1:8080/v1`，默认 API Key：`sk-bonsai-local`，模型 ID：`bonsai2-27b`；如需浏览器界面调参，运行 `workbench\Start-Workbench.cmd` 访问 `http://127.0.0.1:18888`。
3. 如需保留 v0.1.0 原有 `18097` 端口与脚本，仅将升级包 `bin/` 中的 `ninfer-serve.exe` 与 7 个 `.dll` 覆盖到原引擎目录即可。

### 关键调参注意事项

- **不要开启 `--lm-head-draft`**：对 Bonsai 2 T5 模型会额外占用约 357 MiB 显存并触发 Windows WDDM 换页，导致速度暴跌。
- **不要设置 `--frequency-penalty > 0`**：当前采样器为无滑窗全局累计扣分，在写代码、SVG 或长思考链中会把 `0-9` 数字与括号扣死导致退化；如需防复读，仅建议微调 `presence_penalty`。
- **8GB 显存选型**：桌面空闲显存 `< 7.2 GiB` 时推荐使用默认的 `rk2v4-e8` + `20480` 物理 KV 池（仍保留完整 128K 上下文 + 16K 输出）；桌面空闲显存充裕时可切回 `rk4v4-e8` + `24576`。
- 只监听本机；未经认证与网络安全配置不要暴露公网。

## 消融权重与验证边界

消融来源：[BoldingBuilds PTQ1_0](https://huggingface.co/BoldingBuilds/Ternary-Bonsai-2-27B-Abliterated-PTQ1_0-GGUF)，固定版本 `b5f8b912289f873f421e7cc6389d1bdda22b3721`。本地移入 98 个 writer 矩阵，不重新量化；其余 965 个原生对象逐字节保留，包含 tokenizer、Vision 和 MTP。

v0.2.0 已在 RTX 4070 Laptop 8GB（SM89）完成以下验证：
- 算子单测通过：`ninfer_linear_t5_test`、`ninfer_linear_q8_a16_test`、`ninfer_qwen3_5_state_image_test`、`ninfer_qwen3_5_kvmem_page_backend_test`。
- 端到端实测通过：多场景吞吐对比、Greedy A/B/C 精度核对、`max_tokens=32768/65536` 自动 clamp、精确 1024-token 边界 `native_endpoint_reuse`（`MTP2`）、以及无惩罚参数 4096-token 长 SVG 稳定生成。
- SM120（RTX 5060）实机验收与 128K 满载长召回评测仍待目标硬件补测。

## 归属与许可

这是基于上游的集成、优化与部署工作，不声称首次组合 NInfer、Bonsai 和 KVMem。

- Native 直接上游：[JGamboa/ninfer-4090-windows](https://github.com/JGamboa/ninfer-4090-windows)。
- KVMem core：[kvmem/kvmem-llama.cpp](https://github.com/kvmem/kvmem-llama.cpp)，固定版本 `95a2155b75f41eada1398c86b19dcf9703581b30`。
- 公开同类工作：[ninfer-fusion-kvmem](https://github.com/1314521gjy/ninfer-fusion-kvmem)、[KVMem 的 NInfer 迁移说明](https://github.com/kvmem/kvmem/blob/master/docs/ninfer-all-migration-plan.md)。

源码遵守 [LICENSE](LICENSE) 与归档内的 NOTICE / 第三方许可；模型与运行库分别遵守自身许可。
