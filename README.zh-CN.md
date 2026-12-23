# NemoChonk Nano 95B — DGX Spark 上的 E32 + MTP3 部署

[English](README.md) | [简体中文](README.zh-CN.md)

本仓库记录并提供 **E32 INT4-g32 + MTP3** 配置在 NVIDIA DGX Spark（GB10，sm_121）上的参考部署文件。

仓库只覆盖这一套部署配置，不包含模型权重、API Key、主机名、内网地址、凭据或缓存数据。

## 1. 部署拓扑

```text
API 客户端
    |
    v
TLS / API 网关
    |
    v
nginx（least_conn）
    |
    +--> Spark A: vLLM :8000，一个 E32 + MTP3 副本
    |
    +--> Spark B: vLLM :8000，一个 E32 + MTP3 副本
```

- 两个 DGX Spark 节点，每个节点运行一个独立的 vLLM 副本。
- 两个副本是 **数据并行**，不是张量并行。本 INT4 组合不使用张量并行。
- 每个副本通过 8000 端口提供 OpenAI 兼容 API。
- nginx 使用 `least_conn` 做负载均衡，并检查 `/health`。
- 最大模型长度：**1,048,576 tokens**。
- 投机解码：使用 checkpoint 自带 MTP 层的 **MTP3**。

单节点部署时运行一个副本即可；上面的双副本结构是生产拓扑。

## 2. 已验证的软件栈

| 项目 | 值 |
|---|---|
| 硬件 | DGX Spark，GB10（sm_121），128 GB 统一内存 |
| 驱动 / CUDA | 580.178.04 / CUDA 13.0 |
| 操作系统 | Ubuntu 24.04 LTS |
| 运行镜像 | `nemochonk-e32:latest` |
| Python | 3.14.11 |
| vLLM 运行版本 | `0.35.0rc1.dev1031+g5443de9e9` |
| PyTorch | `2.14.0+cu132` |
| FlashInfer | `0.7.6.post1` |
| Humming kernels | `0.1.20` |
| 引擎来源 | Mistral 的 vLLM fork 加 GB10 sm_121 补丁集 |

`nemochonk-e32:latest` **不是**原生 stock vLLM 镜像，它包含下文所述的 E32 在线量化和 GB10 调度代码。镜像 tag 是部署产物，本仓库不包含镜像文件。

引擎参考：

- Mistral vLLM fork commit：`16916ca8d880553d3fa46e40715654c1b6d2f2c3`
- 上游 vLLM/kernel wheel 基线：`vllm/vllm-openai:nightly-5443de9e975463966b139b7d0432f074b3f0cfc2`
- 参考构建配方：<https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark>

## 3. 模型

部署使用无审查 fine-tune：

- 仓库：`OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`
- 基座模型：`mistralai/NemoChonk-Nano-95B-A7B-Preview`

checkpoint 使用 Mistral 原生格式（`params.json`、`tekken.json`、`consolidated-*.safetensors`）。模型以只读方式挂载；本仓库不再分发模型权重。

架构简介：

- 72 个子层
- 32 个线性注意力（GDP）层
- 8 个稀疏 MQA 层
- 28 个 MoE 层：512 个路由专家，top-10 路由，另有共享专家
- 4 个 dense FFN 层
- 1 个 MTP 层
- 30 层视觉编码器
- 262,144 tokens 词表
- 1,048,576 tokens 最大上下文

模型权重适用 Mistral 5 Ecosystem Open-Weight License。向第三方提供服务或用于 Model-as-a-Service 业务前，请核对该许可证。

## 4. E32 组合

E32 是模型加载时应用的在线混合量化配置：

- 非对称 **INT4 W4A16，group size 32**，使用 MSE 最优范围裁剪。
- 应用于受内存带宽限制的 GDP 投影、dense FFN、共享专家、MTP 投影和 LM head。
- SparseMQA 的 `qkv_proj`/`o_proj`、`indexer.wq_b` 以及 MoE latent `down`/`up` 投影保留在 **MXFP8**。
- INT4 层使用 Humming 的 `HummingLinearKernel`；保留的 MXFP8 层使用 `HummingMxfp8LinearKernel`。
- 使用 bit-exact Triton MoE activation 替代 Humming 的输入处理 kernel。
- MTP 草稿步骤融合进一个 CUDA graph。

该配置下，MTP3 的加载内存约 **55.6 GiB**；解码时每 token 读取的权重约 **3.87 GB**。KV cache 使用 Mistral/DSA 的 `fp8_ds_mla` 布局。

## 5. 环境变量

启动容器时必须提供以下环境变量：

```bash
VLLM_ML5_ONLINE_INT4=1
VLLM_ML5_INT4_LM_HEAD=1
VLLM_ML5_INT4_GROUP_SIZE=32
VLLM_ML5_KEEP_ATTN=1
VLLM_ML5_KEEP_LATENT=1
VLLM_ML5_FAST_MOE_ACT=1
VLLM_ML5_INT4_MSE_CLIP=1
```

其他运行时设置：

```bash
VLLM_PLUGINS=""
VLLM_DISABLED_KERNELS="FlashInferCutedslMxfp8LinearKernel,FlashInferCutlassMxfp8LinearKernel,MarlinMxfp8LinearKernel,B12xNvFp4W4A16LinearKernel,FlashInferCuteDslNvFp4W4A16LinearKernel,MarlinNvFp4LinearKernel,MarlinLinearKernel,ConchLinearKernel,CutlassW4A8LinearKernel,MacheteLinearKernel,B12xMxfp8LinearKernel,EmulationMxfp8LinearKernel"
```

参考部署使用的缓存变量：

```bash
TRITON_CACHE_DIR=/cache/triton
VLLM_CACHE_ROOT=/cache/vllm
FLASHINFER_WORKSPACE_BASE=/cache/flashinfer
TORCHINDUCTOR_CACHE_DIR=/cache/inductor
CUDA_CACHE_PATH=/cache/nv
```

`/cache` 是挂载进容器的宿主机持久目录。模型目录以只读方式挂载到 `/models/model`。

## 6. 启动

设置模型路径和 API Key，然后运行仓库脚本：

```bash
export MODEL_DIR=/models/NemoChonk-Nano-95B-A7B-Uncensored
export API_KEY='replace-with-a-strong-key'
./scripts/run-e32-mtp3.sh
```

脚本默认使用 `nemochonk-e32:latest`，启动一个副本。在第二个节点上以相同模型和 API Key 运行同一个脚本；当 nginx 不终止鉴权时，两个副本必须共用同一个 Key。

### Docker Compose 方式

一个 Compose service 代表一个 vLLM 副本；在每个 Spark 节点各运行一次。

创建本地 `.env`（不要提交到版本库）：

```dotenv
IMAGE=nemochonk-e32:latest
MODEL_DIR=/models/NemoChonk-Nano-95B-A7B-Uncensored
CACHE_DIR=/var/lib/nemochonk/cache
API_KEY=replace-with-a-strong-key
```

然后：

```bash
docker compose up -d
docker compose logs -f nemochonk
```

Compose 配置使用 host network，并申请全部 NVIDIA GPU。因为使用 host network，vLLM 端口直接暴露，没有单独设置 ports 映射。

关键服务参数：

| 设置 | 值 |
|---|---|
| 投机解码 | `{"method": "mtp", "num_speculative_tokens": 3}` |
| 最大模型长度 | `1048576` |
| 最大并发序列数 | `16` |
| 最大 batched tokens | `8192` |
| GPU 内存利用率 | `0.75` |
| tokenizer/config/load 格式 | 三个均为 `mistral` |
| 多模态注意力后端 | `TORCH_SDPA` |
| reasoning/tool parser | `mistral` |
| 模型 ID | `nemochonk-nano` |

MTP3 使用 checkpoint 自带的 MTP 层，是已验证的部署设置；MTP 层不由外部 draft 模型替换。

## 7. 多副本负载均衡

参考 nginx 配置位于 `scripts/nginx-e32-mtp3.conf.example`。

- 将 `<SPARK_A>`、`<SPARK_B>` 替换为两个副本的主机名或地址。
- 将 `<API_KEY>` 替换为副本使用的同一个强 Key。
- 在边缘侧终止 TLS 并做访问控制；不要把 vLLM 的原始端口直接暴露到公网。
- `/health` 故意不鉴权，供本地探活；请限制为管理网络可访问。

如果由外部网关终止 TLS 或鉴权，请确保 nginx 与 vLLM 使用一致的 Key 策略。

## 8. 健康检查和验证

基础检查：

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS -H "Authorization: Bearer ${API_KEY}" http://127.0.0.1:8000/v1/models
curl -fsS -H "Authorization: Bearer ${API_KEY}" \
  -H 'Content-Type: application/json' \
  http://127.0.0.1:8000/v1/chat/completions \
  -d '{"model":"nemochonk-nano","messages":[{"role":"user","content":"Reply with OK."}],"max_tokens":16,"temperature":0}'
```

`docker logs` 中预期看到：

- MTP3 加载内存约 55.6 GiB。
- E32 backend 选择包括 Humming INT4 线性层、Humming MXFP8、Humming indexed experts、Mistral sparse MQA、GDN attention 和 TORCH_SDPA vision。
- `speculative_config` 显示 method 为 `mtp`、3 个 speculative tokens。
- 1M 上下文、`gpu-memory-utilization=0.75` 时，KV pool 约 5.06M–5.42M tokens。

生成过程中，`SpecDecoding metrics` 的 MTP3 平均接受长度应在约 2.3–2.4 tokens。

## 9. 参考性能

单个 DGX Spark 上的 E32 + MTP3 参考结果：

| 指标 | 结果 |
|---|---:|
| 单用户 decode，temp 0，MTP3 | 71.5 tok/s |
| 4 用户聚合 | 90.8 tok/s |
| 16 用户聚合 | 220 tok/s |
| MTP 接受长度，3 个 draft tokens | 2.32–2.36 tokens/round |
| 短 prompt 的 TTFT | 0.36 s |
| 冷 prefill，8.2K / 32.7K tokens | 3,208 / 3,341 tok/s |
| MTP3 加载权重 | 约 55.6 GiB |
| 1M 上下文、GMU 0.75 的 KV pool | 5.06M–5.42M tokens |

E32 配方的质量参考点：

- GSM8K-300：**294/300**（98.0%）
- KL 参考值：**0.9453**
- 功能检查：**17/17**
- 1M 上下文 needle 检索：131K 和 523K 均 PASS

这些参考数据基于 Preview 基座的 E32 配方。生产使用具体无审查 fine-tune 时，请重新跑同一套验证，不要直接替代 checkpoint 级验证。

已部署无审查 checkpoint 在相同设置下的观测值：三个 600-token prompt 的单流 temp 0 约为 62–71 tok/s；单节点 4 并发聚合 84.8 tok/s，8 并发聚合 144.9 tok/s。prefill 和长上下文行为需要针对生产负载另行测量。

不要随意改变投机深度或张量并行布局：已验证的 E32 部署形态是 MTP3 + 数据并行副本。

## 10. 运维与安全

- 将 `API_KEY` 保存在 secret manager 或仅属主可读的环境文件中，绝不提交到本仓库。
- 建议在边缘代理终止 TLS，并把 8000 端口限制在内网管理网络。
- 轮换 Key 时同时更新两个副本和 nginx，然后 reload nginx。
- 监控 GPU 内存、KV cache 使用率、请求延迟和投机解码接受长度。
- 单个副本的常规重启操作是 `docker restart nemochonk`。
- 使用持久化宿主机缓存目录；缓存丢失只会增加首次启动时间，不影响模型正确性。
- 升级前固定镜像 tag 和模型 revision；不要使用可变的 `latest` 进行不可追溯的滚动升级。
- 每次镜像、驱动或模型更新后，都要检查两个副本在 nginx 后面的健康状态。

## 11. 仓库结构

```text
.
├── README.md
├── README.zh-CN.md
├── docker-compose.yml
└── scripts
    ├── run-e32-mtp3.sh
    └── nginx-e32-mtp3.conf.example
```

引擎和 GB10 补丁的构建配方在配套仓库维护：
<https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark>.
