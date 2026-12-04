# Issue #220 全分支修复进度与真机验收留档（合并版）

- **关联 Issue**：`flitai-io/gpuworks#220`（`[Bug] 推理模板与当前运行时镜像不兼容，示例请求也不符合部分模型契约`）
- **分支 / 远端**：`codex/issue-220-omni-034`（`origin`: `https://github.com/aayc123/gpuworks.git`，`HEAD = 065b1d6b0`）
- **合并基线**：已合入上游 `flitai-io:master`（`d100dddc8`），分支共包含 **15 个针对 Issue #220 的功能/修复提交**
- **更新日期**：2026-12-04

---

## 一、全三类状态总览

### 第 1 类：规格自己写错，换不换镜像都会踩（2 / 2 已完成）

| 条目 | 提交 | 当前状态与验证 |
|---|---|---|
| PPU 多模态 4 规格带 `--omni` + `hggc13.0-vllm0.23.0-r2`（`voxtral-4b-tts-2603`、`higgs-audio-v3-tts-4b`、`stable-diffusion-3.5-medium`、`wan2.2-t2v-a14b-diffusers`） | `b98fb90f4` | **已 PPU 真机复验并补充注释**：`hggc13.0-vllm0.23.0-r2` 继承 `vllm-omni 0.23.0rc2`，原钉死镜像可正常运行；仅换用不含 vllm-omni 的 `hggc13.0-vllm0.34.0-r1` 会报错。 |
| `qwen/qwen3-0.6b` PPU FP8 档（`fp8-sglang-ppu-e5be0803`）误写 `--device npu` / `--attention-backend ascend` | `13f047906`、`b98fb90f4` | **已修复并通过 PPU 真机验证**：移除 Ascend 参数，补充单测与验证注释。 |

### 第 2 类：旧 runner 换最新镜像启动失败（7 / 9 已修复或有明确退回方案，2 项 Ascend 未动）

| 条目 | 提交 | 当前状态与验证 |
|---|---|---|
| NVIDIA Omni 6 个语音模板升级 `cuda13.0-vllm-omni0.34.0-r1` | `b98fb90f4`、`01b2771ac`、`e17d4af9a` | **已修复并完善**：单卡 omni≥0.34 自动省略全局 TP；`moss-*` 迁入 `--stage-overrides` 并支持 `--stage-overrides.<stage>.<key>` 性能成本分级（预算 72→70）；记录开启 `sleepable` 时 0.34 拒绝顶层 `--enable-sleep-mode` 的已知限制。 |
| `qwen/qwen3-4b` PPU FP8 档（`--disable-piecewise-cuda-graph`） | `12be97d89` → `007908aad` | **已验证 0.5.23 写法，当前暂退回 0.5.13**：`12be97d89` 已在 PPU 真机验通 `hggc13.0-sglang0.5.23-r1` + `--cuda-graph-backend-prefill disabled`；因 0.5.23 镜像目前仅在华为 SWR 发布、缺第二个公网镜像源，`007908aad` 暂退回 `hggc13.0-sglang0.5.13-r3` 并在模板中写明待第二个公网镜像发布后的切换步骤。 |
| MinerU `opendatalab/mineru2.5-2509-1.2b` 移除 `VLLM_USE_V2_MODEL_RUNNER=0` | `12be97d89` | **已修复**：新增 Model Runner V2 logits processor 资产包；`fp16-vllm-nvidia`（Ampere+）升至 `cuda13.0-vllm0.34.0-r1`，拆出 `fp16-vllm-nvidia-turing` 保留 vLLM 0.31。 |
| Qwen3.5 NVIDIA 通用档 Mamba cache blocks 限制（`qwen3.5-9b`、`qwen3.5-397b-a17b` int4） | `0a8dcfac1` | **已修复**：`qwen3.5-9b` 设 `--max-num-seqs 64`，`qwen3.5-397b-a17b` int4 设 `--max-num-seqs 256`（含实测依据）。 |
| `mistralai/voxtral-mini-4b-realtime-2602`（vLLM 0.34 拒绝代码 sha256） | `1f3d89459` | **已修复**：NVIDIA 档升至 `cuda13.0-vllm0.34.0-r1`，realtime pre-start patch 新增 v0.34.0 源码 digest-pin 与完整 fixture 测试。 |
| `opengvlab/internvl3_5-8b`（`Cannot auto-fit max_model_len`） | `05b24919f` | **已修复**：NVIDIA 档传入 `--limit-mm-per-prompt '{"video":0}'` 并加单卡 ≥ 22 GiB placement 校验与单测。 |
| `openbmb/minicpm-v-4_5` int4 + Ascend SGLang（量化权重与 TP 不对齐） | `2591c62ba`、`0f0c52c53` | **已修复**：910B（A2）档补齐 `--json-model-override-args` 跳过 vision tower（`vpm`）与 `resampler` 的 AWQ 量化，并更新 Ascend 契约测试。 |
| `openbmb/minicpm3-4b` + Ascend SGLang（`'NoneType' object has no attribute 'view'`） | — | **未处理**（待 Ascend 真机排查）。 |
| `qwen/qwen3-asr-1.7b` + Ascend vLLM（`Conv2D` 内部 RuntimeError） | — | **未处理**（待 Ascend 真机排查）。 |

### 第 3 类：服务已经 running，按模板示例请求调用失败（4 / 4 全部完成修复或真机复验闭环）

| 条目 | 提交 | 当前状态与验证 |
|---|---|---|
| `google/translategemma-27b-it`、`google/translategemma-4b-it`（chat template 缺变量） | `68799cff1`、`065b1d6b0` | **已修复并通过 NVIDIA 真机验证**：新增 `example_content` 声明英译中语言代码文本块，并为 27B PPU 档补齐 `--chat-template-content-format openai`；NVIDIA 4B/27B 在 vLLM `0.30.0-r4` 和 `0.34.0-r1` 实测返回正常译文（27B PPU 档待真机复验，已记入 `docs/dev/ledgers/ppu-support-gaps.md`；Infomaniak HF 权重源未单独实测）。 |
| `ath-maas/ovis2.5-2b`、`ath-maas/ovis2.5-9b`（及同源 `zai-org/glm-4.1v-9b-base` 海光 callable 档） | `c33d7386d`、`a2a12ba3e` | **已修复并通过海光真机验证**：`c33d7386d` 修复 callable runtime `gpuworks_serve.py` 的流式 SSE `delta` 转换；`a2a12ba3e` 新增 `requires_inline_image: true` 生成带 32×32 纯红 PNG 的多模态示例与 Python 字面量修复。**2026-12-04 海光真机实测双模型均通过**：`ATH-MaaS/Ovis2.5-2B-ms-jwjz` 返回 200 SSE 并描述 `"The image is a solid red square..."`；`ATH-MaaS/Ovis2.5-9B-834e` 返回 200 SSE 并描述 `"The image is a solid red color with no discernible objects, patterns, or text..."`。 |
| `wan-ai/wan2.1-t2v-1.3b-diffusers`（视频接口示例缺 `prompt`） | `a2a12ba3e` | **已修复并通过真机验证**：修复 `renderPython` 的 `multipart/form-data` 经 `files=` 发送含 `prompt` 在内的全部表单字段。**2026-12-04 真机实测** `Wan-AI/Wan2.1-T2V-1.3B-Diffusers-o3w3` 调 `POST /v1/videos` 返回 200 及合法异步任务 `0feffc28-3243-4e55-8b21-a63d69bba3b4`（`status: queued`, `size: 832x480`, `seconds: 4`），`GET /v1/videos/{id}` 正常返回。 |
| `mistralai/voxtral-mini-4b-realtime-2602`（PPU：`bf16-vllm-ppu-2769294d`，探测返回 `Not Found`） | 无需改模板 | **2026-12-04 PPU 真机复验通过（原报 `Not Found` 系非 WebSocket 探测方式导致）**：以 WebSocket 协议连 `ws://<gateway>/v1/realtime?model=mistralai/Voxtral-Mini-4B-Realtime-2602-2k5o` 成功建连并收到 `session.created`；发送 `session.update` + 1s 16kHz PCM16 静音 + `input_audio_buffer.commit` 后，PPU 引擎正常返回连续 `{"type":"transcription.delta","delta":""}` 且无 `empty multimodal embeddings` 报错。（附注：部署列表页「复制 curl」`ui/src/pages/DeploymentsPage.tsx:625` 对非 chat 模型仍硬编码 `/v1/chat/completions`，误发纯文本会触发 `voxtral_realtime.py:310` 警告刷屏，可单开 UI 小单跟进。） |

---

## 二、分支提交清单（`31d7ac9c1..065b1d6b0`，按时间顺序）

1. `13f047906` — Fix Ascend arguments in the Qwen3-0.6B PPU FP8 profile
2. `b98fb90f4` — Migrate NVIDIA Omni speech templates and document PPU verification
3. `12be97d89` — Update PPU SGLang and migrate MinerU to Model Runner V2
4. `c33d7386d` — Fix streaming chat SSE delta conversion in callable runtime
5. `d100dddc8` — Merge branch `flitai-io:master` into `codex/issue-220-omni-034`
6. `a2a12ba3e` — Fix multipart Python examples and inline-image chat examples
7. `2591c62ba` — Skip AWQ on the MiniCPM-V-4.5 vision tower in the 910B SGLang profile
8. `0f0c52c53` — Require the AWQ vision skip on both MiniCPM-V-4.5 Ascend profiles
9. `01b2771ac` — Grade vLLM-Omni stage overrides as performance costs
10. `e17d4af9a` — Note that the vLLM-Omni 0.34 speech templates fail to start when sleepable
11. `1f3d89459` — Run Voxtral realtime on vLLM 0.34 and pin its patch to the 0.34 sources
12. `0a8dcfac1` — Cap `--max-num-seqs` on the Qwen3.5 NVIDIA vLLM profiles
13. `05b24919f` — Start InternVL3.5-8B on one 24 GiB card by turning video input off
14. `007908aad` — Return the Qwen3-4B PPU FP8 profile to the SGLang 0.5.13 runner
15. `68799cff1` — Send a language-coded text part in the TranslateGemma chat example
16. `065b1d6b0` — Pass `--chat-template-content-format openai` on the TranslateGemma 27B PPU profile

---

## 三、可直接复用的 Issue #220 / PR 合并说明

> ### Issue #220 整体修复与真机验证说明（分支 `codex/issue-220-omni-034 @ 065b1d6b0`）
>
> #### 1. 规格本身写错（2 / 2 已完成）
> - **PPU 多模态 4 规格（`--omni` + `hggc13.0-vllm0.23.0-r2`）**：经 PPU 真机复验，`hggc13.0-vllm0.23.0-r2` 继承 `vllm-omni 0.23.0rc2`，原钉死镜像可正常运行；仅强行换用不含 vllm-omni 的 `hggc13.0-vllm0.34.0-r1` 会失败。4 份模板已补充验证与限制注释（`b98fb90f4`）。
> - **`qwen/qwen3-0.6b` PPU FP8 档**：移除误写的 `--device npu` 和 `--attention-backend ascend`，补齐单测并完成 PPU 真机验证（`13f047906`、`b98fb90f4`）。
>
> #### 2. 旧 runner 换当前最新镜像启动失败（7 / 9 已修复/处理，2 项 Ascend 待后续）
> - **NVIDIA Omni 6 个语音模板**：升至 `cuda13.0-vllm-omni0.34.0-r1`；单卡 omni ≥ 0.34 省略全局 TP、`moss-*` 参数迁至 `--stage-overrides` 并接入性能成本分级（`perf_tradeoff_budget` 72→70）；补充开启 `sleepable` 时 0.34 拒绝 `--enable-sleep-mode` 的说明（`b98fb90f4`、`01b2771ac`、`e17d4af9a`）。
> - **MinerU `opendatalab/mineru2.5-2509-1.2b`**：迁移至 Model Runner V2 logits processor，`fp16-vllm-nvidia`（Ampere+）升至 `cuda13.0-vllm0.34.0-r1` 并移除 `VLLM_USE_V2_MODEL_RUNNER=0`；拆出 `fp16-vllm-nvidia-turing` 保留 vLLM 0.31（`12be97d89`）。
> - **Qwen3.5 NVIDIA 通用档**：`qwen3.5-9b` 增加 `--max-num-seqs 64`，`qwen3.5-397b-a17b` int4 增加 `--max-num-seqs 256`，解决 vLLM 0.34 Mamba cache blocks 报错（`0a8dcfac1`）。
> - **`mistralai/voxtral-mini-4b-realtime-2602`（NVIDIA）**：升级 `cuda13.0-vllm0.34.0-r1` 并将 realtime patch 重新 digest-pin 至 v0.34.0 源码（`1f3d89459`）。
> - **`opengvlab/internvl3_5-8b`（NVIDIA）**：通过 `--limit-mm-per-prompt '{"video":0}'` 关闭视频占位并增加单卡 ≥ 22 GiB placement 限制，解决 24 GiB 卡 `Cannot auto-fit max_model_len`（`05b24919f`）。
> - **`openbmb/minicpm-v-4_5` int4（Ascend 910B SGLang）**：补齐 `--json-model-override-args` 跳过 `vpm` / `resampler` 的 AWQ 量化，与 A3 对齐并更新契约测试（`2591c62ba`、`0f0c52c53`）。
> - **`qwen/qwen3-4b` PPU FP8 档**：`hggc13.0-sglang0.5.23-r1` + `--cuda-graph-backend-prefill disabled` 已在 PPU 真机验通，但因 0.5.23 镜像目前仅在华为 SWR 发布、缺第二个公网源，当前暂退回 `hggc13.0-sglang0.5.13-r3` 并留有切换步骤（`12be97d89`、`007908aad`）。
> - **尚未处理（2 项 Ascend）**：`openbmb/minicpm3-4b` + Ascend SGLang、`qwen/qwen3-asr-1.7b` + Ascend vLLM。
>
> #### 3. 服务 running 后按模板示例请求调用失败（4 / 4 已闭环）
> - **`ath-maas/ovis2.5-2b`、`ath-maas/ovis2.5-9b`（及 `zai-org/glm-4.1v-9b-base` 海光 callable 档）**：修复 callable runtime 流式 SSE `delta` 转换（`c33d7386d`），并在 `openai.chat` 契约新增 `requires_inline_image: true` 生成带 32×32 可解码纯红 PNG 的多模态示例与 Python 字面量修复（`a2a12ba3e`）。**海光真机实测双模型均通过**：`ATH-MaaS/Ovis2.5-2B-ms-jwjz`（`"The image is a solid red square..."`）与 `ATH-MaaS/Ovis2.5-9B-834e`（`"The image is a solid red color with no discernible objects, patterns, or text..."`）流式 `POST /v1/chat/completions` 均返回 HTTP 200 SSE 并以 `data: [DONE]` 正常结束。
> - **`wan-ai/wan2.1-t2v-1.3b-diffusers`**：修复 `renderPython` multipart 分支按 `request.Form` 经 `files=` 发送全部表单字段（`a2a12ba3e`）。**真机实测通过**：`Wan-AI/Wan2.1-T2V-1.3B-Diffusers-o3w3` 调 `POST /v1/videos` 返回 HTTP 200 与合法任务 `id`（`status: queued`），`GET /v1/videos/{id}` 正常返回。
> - **`google/translategemma-27b-it`、`google/translategemma-4b-it`**：新增 `example_content` 声明英译中语言代码文本块，并为 27B PPU 档补齐 `--chat-template-content-format openai`（`68799cff1`、`065b1d6b0`）。**NVIDIA 真机实测通过**（vLLM `0.30.0-r4` / `0.34.0-r1` 均返回正常译文；27B PPU 档真机复验已登记至 PPU 账本）。
> - **`mistralai/voxtral-mini-4b-realtime-2602`（PPU 档 `bf16-vllm-ppu-2769294d`）**：**PPU 真机 WebSocket 实测通过**（无需改模板）。使用 WebSocket 连接 `/v1/realtime?model=...` 正常收到 `session.created`，发送 `session.update`、16kHz PCM16 音频块与 `commit` 后持续返回 `{"type":"transcription.delta",...}`；原报 `Not Found` 系普通 HTTP 探测未做 WebSocket Upgrade 所致（另发现部署列表页「复制 curl」仍硬编码 `/v1/chat/completions`，可后续单开 UI 修复）。
