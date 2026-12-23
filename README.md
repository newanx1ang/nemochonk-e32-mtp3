# NemoChonk Nano 95B — E32 + MTP3 Deployment on DGX Spark

[English](README.md) | [简体中文](README.zh-CN.md)

This repository documents and provides reference launch files for the **E32 INT4-g32 + MTP3** deployment of NemoChonk Nano 95B on NVIDIA DGX Spark (GB10, sm_121).

Scope is deliberately limited to this deployment configuration. The repository contains no model weights, API keys, hostnames, internal addresses, credentials, or cache data.

## 1. Deployment topology

```text
API clients
    |
    v
TLS / API gateway
    |
    v
nginx (least_conn)
    |
    +--> Spark A: vLLM :8000, one E32 + MTP3 replica
    |
    +--> Spark B: vLLM :8000, one E32 + MTP3 replica
```

- Two DGX Spark nodes, each running one independent vLLM replica.
- The replicas are **data-parallel**, not tensor-parallel. Tensor parallelism is not used for this INT4 composition.
- Each replica exposes the OpenAI-compatible API on port 8000.
- nginx load-balances requests with `least_conn` and checks `/health`.
- Maximum model length: **1,048,576 tokens**.
- Speculative decoding: **MTP3** using the checkpoint's built-in MTP layer.

For a single-node deployment, run one replica; the dual-replica layout above is the production topology.

## 2. Tested software stack

| Item | Value |
|---|---|
| Hardware | DGX Spark, GB10 (sm_121), 128 GB unified memory |
| Driver / CUDA | 580.178.04 / CUDA 13.0 |
| OS | Ubuntu 24.04 LTS |
| Runtime image | `nemochonk-e32:latest` |
| Python | 3.14.11 |
| vLLM runtime | `0.35.0rc1.dev1031+g5443de9e9` |
| PyTorch | `2.14.0+cu132` |
| FlashInfer | `0.7.6.post1` |
| Humming kernels | `0.1.20` |
| Engine source | Mistral's vLLM fork plus the GB10 sm_121 patch set |

`nemochonk-e32:latest` is **not** a stock vLLM image. It includes the E32 online-quantization and GB10 dispatch code described below. The image tag is a deployment artifact; the image is not included in this repository.

Engine reference:

- Mistral vLLM fork commit: `16916ca8d880553d3fa46e40715654c1b6d2f2c3`
- Upstream vLLM/kernel wheel baseline: `vllm/vllm-openai:nightly-5443de9e975463966b139b7d0432f074b3f0cfc2`
- Reference build recipe: <https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark>

## 3. Model

The deployed checkpoint is the uncensored fine-tune:

- Repository: `OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`
- Base model: `mistralai/NemoChonk-Nano-95B-A7B-Preview`

The checkpoint is stored in Mistral native format (`params.json`, `tekken.json`, `consolidated-*.safetensors`). It is mounted read-only; this repository does not redistribute weights.

Architecture summary:

- 72 sublayers
- 32 linear-attention (GDP) layers
- 8 sparse-MQA layers
- 28 MoE layers: 512 routed experts, top-10 routing, plus shared experts
- 4 dense FFN layers
- One MTP layer
- 30-layer vision encoder
- 262,144-token vocabulary
- 1,048,576-token maximum context

Weights are governed by the Mistral 5 Ecosystem Open-Weight License. Review that license before serving the model to third parties or using it in a Model-as-a-Service business.

## 4. E32 composition

E32 is an online hybrid quantization configuration applied at model load time:

- Asymmetric **INT4 W4A16, group size 32**, with MSE-optimal range clipping.
- Applied to the memory-bound GDP projections, dense FFNs, shared experts, MTP projections, and the LM head.
- SparseMQA `qkv_proj`/`o_proj`, `indexer.wq_b`, and MoE latent `down`/`up` projections are retained in **MXFP8**.
- INT4 layers use Humming's `HummingLinearKernel`; retained MXFP8 layers use `HummingMxfp8LinearKernel`.
- A bit-exact Triton MoE activation replaces the Humming input-processing launch.
- MTP draft steps are fused into one CUDA graph.

At this configuration the loaded model uses approximately **55.6 GiB** with MTP3. Weight bytes read per decoded token are approximately **3.87 GB**. The KV cache uses the Mistral/DSA `fp8_ds_mla` layout.

## 5. Environment

The launch container must have the following environment variables:

```bash
VLLM_ML5_ONLINE_INT4=1
VLLM_ML5_INT4_LM_HEAD=1
VLLM_ML5_INT4_GROUP_SIZE=32
VLLM_ML5_KEEP_ATTN=1
VLLM_ML5_KEEP_LATENT=1
VLLM_ML5_FAST_MOE_ACT=1
VLLM_ML5_INT4_MSE_CLIP=1
```

Additional runtime settings:

```bash
VLLM_PLUGINS=""
VLLM_DISABLED_KERNELS="FlashInferCutedslMxfp8LinearKernel,FlashInferCutlassMxfp8LinearKernel,MarlinMxfp8LinearKernel,B12xNvFp4W4A16LinearKernel,FlashInferCuteDslNvFp4W4A16LinearKernel,MarlinNvFp4LinearKernel,MarlinLinearKernel,ConchLinearKernel,CutlassW4A8LinearKernel,MacheteLinearKernel,B12xMxfp8LinearKernel,EmulationMxfp8LinearKernel"
```

The cache variables used by the reference deployment are:

```bash
TRITON_CACHE_DIR=/cache/triton
VLLM_CACHE_ROOT=/cache/vllm
FLASHINFER_WORKSPACE_BASE=/cache/flashinfer
TORCHINDUCTOR_CACHE_DIR=/cache/inductor
CUDA_CACHE_PATH=/cache/nv
```

`/cache` is a persistent host directory mounted into the container. The model directory is mounted read-only at `/models/model`.

## 6. Launch

Set the model location and API key, then run the included script:

```bash
export MODEL_DIR=/models/NemoChonk-Nano-95B-A7B-Uncensored
export API_KEY='replace-with-a-strong-key'
./scripts/run-e32-mtp3.sh
```

The script defaults to `nemochonk-e32:latest` and starts one replica. On the second node, run the same script with the same model and API key (the two replicas must share the key when nginx is not terminating authentication).

### Docker Compose alternative

One Compose service represents one vLLM replica. Run it once on each Spark node.

Create a local `.env` file (do not commit it):

```dotenv
IMAGE=nemochonk-e32:latest
MODEL_DIR=/models/NemoChonk-Nano-95B-A7B-Uncensored
CACHE_DIR=/var/lib/nemochonk/cache
API_KEY=replace-with-a-strong-key
```

Then:

```bash
docker compose up -d
docker compose logs -f nemochonk
```

The compose file uses host networking and requests all NVIDIA GPUs. It does not publish a host port separately because the vLLM port is bound directly through host networking.

Key serve settings:

| Setting | Value |
|---|---|
| Speculative decoding | `{"method": "mtp", "num_speculative_tokens": 3}` |
| Max model length | `1048576` |
| Max concurrent sequences | `16` |
| Max batched tokens | `8192` |
| GPU memory utilization | `0.75` |
| Tokenizer/config/load format | `mistral` for all three |
| Multimodal attention backend | `TORCH_SDPA` |
| Reasoning/tool parser | `mistral` |
| Model ID | `nemochonk-nano` |

MTP3 uses the checkpoint's own MTP layer. It is the tested deployment setting; the MTP layer is not replaced by an external draft model.

## 7. Load balancing across replicas

The reference nginx configuration is in `scripts/nginx-e32-mtp3.conf.example`.

- Replace `<SPARK_A>` and `<SPARK_B>` with the two replica hostnames or addresses.
- Replace `<API_KEY>` with the same strong key configured in the replicas.
- Keep TLS termination and public access control at the edge; do not expose the raw vLLM port publicly.
- `/health` is intentionally unauthenticated for local probes. Restrict it to the management network.

If TLS or authentication is terminated at an external gateway, configure nginx and vLLM to use the same key policy consistently.

## 8. Health checks and validation

Basic checks:

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS -H "Authorization: Bearer ${API_KEY}" http://127.0.0.1:8000/v1/models
curl -fsS -H "Authorization: Bearer ${API_KEY}" \
  -H 'Content-Type: application/json' \
  http://127.0.0.1:8000/v1/chat/completions \
  -d '{"model":"nemochonk-nano","messages":[{"role":"user","content":"Reply with OK."}],"max_tokens":16,"temperature":0}'
```

Expected startup indicators in `docker logs`:

- Model loading memory of roughly 55.6 GiB with MTP3.
- The E32 backend selection includes Humming INT4 linear kernels, Humming MXFP8 kernels, Humming indexed experts, Mistral sparse MQA, GDN attention, and TORCH_SDPA vision.
- `speculative_config` reports method `mtp` with 3 speculative tokens.
- The KV pool at 1M context and `gpu-memory-utilization=0.75` is approximately 5.06M–5.42M tokens.

During generation, `SpecDecoding metrics` should show an average acceptance length around 2.3–2.4 tokens with MTP3.

## 9. Reference performance

Reference results for E32 + MTP3 on one DGX Spark:

| Metric | Result |
|---|---:|
| Single-user decode, temp 0, MTP3 | 71.5 tok/s |
| 4-user aggregate | 90.8 tok/s |
| 16-user aggregate | 220 tok/s |
| MTP acceptance, 3 draft tokens | 2.32–2.36 tokens/round |
| Time to first token, short prompt | 0.36 s |
| Cold prefill, 8.2K / 32.7K tokens | 3,208 / 3,341 tok/s |
| Loaded weights with MTP3 | ~55.6 GiB |
| KV pool at 1M context, GMU 0.75 | 5.06M–5.42M tokens |

Quality reference points from the E32 recipe:

- GSM8K-300: **294/300** (98.0%)
- KL reference: **0.9453**
- Functional checks: **17/17**
- 1M-context needle retrieval: PASS at 131K and 523K tokens

These reference figures were measured with the E32 recipe on the Preview base. Re-run the same validation suite for the exact uncensored fine-tune used in production; do not treat them as a substitute for checkpoint-specific validation.

Observed on the deployed uncensored checkpoint with the same settings, three 600-token prompts measured 62–71 tok/s single-stream at temperature 0; single-node aggregate was 84.8 tok/s at 4 concurrent requests and 144.9 tok/s at 8. Prefill and long-context behavior should be measured separately for the production workload.

Do not change the speculative depth or tensor-parallel layout casually: only MTP3 + data-parallel replicas are the validated E32 deployment shape.

## 10. Operations and security

- Keep `API_KEY` in a secret manager or an owner-readable environment file; never commit it to this repository.
- Prefer terminating TLS at an edge proxy and restricting port 8000 to the internal management network.
- Rotate the key on both replicas and nginx together, then reload nginx.
- Monitor GPU memory, KV-cache utilization, request latency, and spec-decoding acceptance.
- `docker restart nemochonk` is the normal restart operation for one replica.
- Use a persistent host cache directory; losing the compile cache increases first-start latency but does not change model correctness.
- Pin the image tag and the model revision for reproducible deployments before rolling forward.
- Test both replicas behind nginx after any image, driver, or model update.

## 11. Repository layout

```text
.
├── README.md
├── README.zh-CN.md
├── docker-compose.yml
└── scripts
    ├── run-e32-mtp3.sh
    └── nginx-e32-mtp3.conf.example
```

The build recipe for the engine and its GB10 patches is maintained in the companion repository:
<https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark>.
