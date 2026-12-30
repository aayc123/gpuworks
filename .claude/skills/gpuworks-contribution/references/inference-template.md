# GPUWorks 推理模板、镜像和运行时补丁验证

先读工作分支和目标分支适用的 `build/inference-templates/CLAUDE.md`、`build/runner-images/CLAUDE.md` 和 `docs/reference/inference-catalog-spec.md`。根据改动范围选择下面的验证项。

## 1. 环境记录标准

| 类别 | 需要记录的信息 |
|---|---|
| GPUWorks | 基线、被测 commit、构建方式 |
| 硬件 | CPU 架构、GPU 型号、数量、单卡显存 |
| 软件 | 驱动、CUDA/CANN 等厂商运行环境 |
| 容器 | Runtime、镜像完整引用、实际 digest |
| 模型 | 权重来源、revision、量化方式 |
| 部署 | 规格、TP、PP、节点数量、关键启动参数 |
| 推理 | 请求类型、状态码、返回内容、异常信息 |
| 性能 | 涉及时记录吞吐、延迟、显存峰值和测量条件 |

用被测提交构建 GPUWorks，从内置模板创建新部署。核对实际使用的模板、资产摘要、镜像和容器启动命令，排除已有部署快照和旧二进制的影响。记录运行平台对应的镜像清单摘要，区分多架构索引、平台清单和本地配置 ID。

## 2. 按模型能力选择验收方式

| 模型类型 | 真机验收内容 |
|---|---|
| LLM | 文本对话、流式输出 |
| VLM | 文本对话、真实图片理解 |
| ASR | 真实音频转录 |
| Realtime ASR | WebSocket 流式转录、最终提交、断线恢复 |
| TTS | 语音合成及音频解码 |
| OCR / 文档解析 | 实际图片或 PDF 解析 |
| Embedding | 向量生成、维度及返回格式 |
| Reranker | 真实文本排序结果 |

按模板声明的接口和用户的真实调用路径发送请求。分别记录部署成功、健康检查、真实推理和 Web 端验证。直接调用引擎只能证明引擎侧行为，经过 GPUWorks 网关的请求应独立验证。

以 Voxtral Realtime 为例，使用相同的已知语音样本，分别用新连接测试正常流式转录和只发送一次最终提交。确认有非空增量、结束事件和完整的句尾，断开后可重新转录。区分识别错误和程序截断。参见[案例 7](review-lessons.md)。

## 3. 默认镜像升级检查

升级前比较新旧镜像的以下属性。

- CPU 架构支持范围。
- GPU 硬件支持范围。
- 最低驱动要求。
- 运行时版本及参数兼容性。
- 模型权重兼容性。
- 原有运行时补丁。
- 实际部署和推理结果。

例如 [Voxtral 的兼容性修复](https://github.com/flitai-io/gpuworks/pull/1516)中，`cuda13.0-vllm0.30.0-r4` 支持 amd64 和 arm64，而当时的 `cuda13.0-vllm0.34.0-r1` 仅支持 amd64。因此这次只增加兼容性支持，保留原有默认镜像。后续升级要重新核对目标镜像的实际清单。

改动模板参数时，先在默认镜像对照原始参数和修改后参数。涉及其他版本时补做同样对照。显存准入、拓扑回退、并发和跨硬件参数的检查方法见[案例 1 至 5](review-lessons.md)。

涉及模板资产时，检查配方、产物、摘要和实际挂载内容。按当前 Makefile 运行适用的构建和测试。

```bash
make test-inference-template-assets
make seed-manifest
make test-seed-catalog-build
```

这些检查验证资产和目录构建。真实硬件部署和推理结果需单独记录。

## 4. 私有变更记录

涉及内置 `model.yaml`、`build/runner-images/matrix.yaml` 等需要决策记录的改动时，提前检查 `gpuworks-artifacts` 的访问权限及对应分支。按当前 `scripts/change-record-rules.txt` 和 `scripts/changerecord/README.md` 确定触发范围与核验方式。

配套记录应包含修改原因、最终决策、未采用方案及原因、真实硬件验证结果、兼容性影响和剩余限制。核对同名分支新增或更新的 `plan.md`，确保 YAML 中的 `decision` 和 `rejected` 均非空。

在本地对照正确的目标基线和来源分支执行 `make check-change-record`。确认检查覆盖已经提交的完整变更。没有权限时，可以在公开仓库外准备草案，并明确标记尚未完成正式核验。

公开 PR 只附脱敏后的验证摘要。不要提交私有记录、凭据、内部地址或原始运行日志。
