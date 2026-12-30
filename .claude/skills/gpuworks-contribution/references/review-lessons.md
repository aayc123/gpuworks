# GPUWorks 评审案例与修复经验

下文记录评审发生时的事实。案例 1 至 5 来自 [#1504 的评审](https://github.com/flitai-io/gpuworks/pull/1504#pullrequestreview-6554445329)，对应提交 `0f03ed8e7`。案例 6 至 8 来自排查和交付过程。判断当前状态前，请重新核对实际分支、代码及验证记录。

## 案例 1：单卡判断遗漏多节点环境

来源为 [#1504，P1-1](https://github.com/flitai-io/gpuworks/pull/1504#pullrequestreview-6554445329)。

### 发现的问题

InternVL3.5-8B 使用以下逻辑判断单卡部署。

```python
if gpu.count != 1:
    return {}
```

GPUWorks 在多节点部署时，会针对每个节点分别调用 resolver。两节点各一张卡时，`gpu.count` 仍然等于 1。

原有代码因此可能拒绝正常的分布式部署，或者错误地给每张卡分配完整的单卡显存预算。原测试只改变单个节点上的卡数，遗漏了节点数变化。

### 评审建议

```python
if gpu.nnodes != 1 or gpu.count != 1:
    return {}
```

### 后续经验

凡是涉及 GPU 数量和并行策略的判断，都应该检查以下拓扑。

| 拓扑 | 节点数 | 每节点卡数 |
|---|---:|---:|
| 单机单卡 | 1 | 1 |
| 单机多卡 | 1 | 2 |
| 多机单卡 | 2 | 1 |
| 多机多卡 | 2 | 2 |

同时检查自动选卡和用户手动选卡。针对本例，给 `placement.Resolve` 传入 `NNodes=2, Count=1, MinMemoryGiB=16`，断言无错误、无拒绝原因且 `GPUMemoryMiBPerDevice == 0`，让后续调度沿用分片估算。

这项修复在上述评审版本中仍待实施和验证。

## 案例 2：使用新版镜像的实验结果修改旧版默认配置

来源为 [#1504，P1-2](https://github.com/flitai-io/gpuworks/pull/1504#pullrequestreview-6554445329)。

### 发现的问题

Qwen3.5 在 vLLM 0.34 上出现 Mamba cache blocks 不足，于是给 9B BF16 和 397B-A17B INT4 两个规格分别增加了以下参数。

```text
--max-num-seqs 64
--max-num-seqs 256
```

模板默认镜像仍然是 vLLM 0.30。上述修改会同时限制使用默认镜像的用户，包括大显存 GPU 用户。仅验证 CLI 接受参数，无法确认限制是否必要。

### 后续经验

修改默认参数前，至少需要完成以下对照。如果两个版本相同，合并重复实验。

| 镜像 | 原始参数 | 修改后参数 |
|---|---|---|
| 当前默认版本 | 验证 | 验证 |
| 出现问题的版本 | 验证 | 验证 |

固定 GPU 拓扑、权重 revision、上下文长度和显存利用率。记录引擎实际生效的并发序列数、可用缓存块、启动日志和推理结果。区分权重装不下、CUDA OOM 和 Mamba 缓存块不足。

涉及并发、缓存或显存限制时，除启动结果外，还需要评估对吞吐和延迟的影响。如果默认版本没有相关问题，应重新考虑是否适合全局修改。评审时尚无默认版本对照结果。

## 案例 3：显存模拟不能替代目标硬件验证

来源为 [#1504，InternVL3.5-8B](https://github.com/flitai-io/gpuworks/pull/1504#pullrequestreview-6554445329)。

### 发现的问题

此前使用 H20-3e 模拟 24 GiB 显存预算，并据此设置单卡启动显存要求。不同 GPU 架构的 CUDA Graph 策略、显存开销及运行时行为存在差异。H20 上的预算模拟无法充分证明 RTX 3090、RTX 4090 等物理显卡的实际行为。

### 后续经验

涉及硬件准入条件时，明确区分静态显存估算、调度器模拟、大显存卡限制预算实验和目标物理显卡实测。

按[推理目录规范](https://github.com/flitai-io/gpuworks/blob/0f03ed8e70b9a040269d1f23bff9ad3a9c9e62ee/docs/reference/inference-catalog-spec.md#L606-L615)，显存准入声明应有对应硬件、引擎版本和部署拓扑的每卡峰值测量支持。权重大小只占总峰值的一部分。

例如本例声明 20,480 MiB，默认显存占比 0.9 时，调度器需要至少 22,756 MiB 总容量。22,755 和 22,756 MiB 两侧的回归测试可以证明调度计算正确。实际启动所需的峰值仍需在默认镜像和实体 24 GiB 显卡上测量。

## 案例 4：模板参数正确，最终启动命令仍可能错误

来源为 [#1504，P2-1](https://github.com/flitai-io/gpuworks/pull/1504#pullrequestreview-6554445329)。

### 发现的问题

原有测试主要检查 `spec.Args` 中是否存在指定参数，缺少对最终启动命令和自动选卡路径的验证。

### 后续经验

按实际执行过程逐层检查。

```text
model.yaml
    ↓
TemplateArgs
    ↓
deploy.Materialize
    ↓
deploy.ResolveLaunch
    ↓
Entrypoint + Argv
    ↓
容器内实际运行命令
```

重点检查参数是否丢失、重复、被覆盖，或者在配置转换时改变语义。

例如检查 `Quick.LimitMMPerPrompt`，确认最终命令中的 `--limit-mm-per-prompt` 只出现一次，解析 JSON 后只有 `{"video":0}`，图片和文本输入仍然可用。

对自动选卡用例，保留 `GPUIndexes: nil` 和 `CardsChosen: false`。用单卡不足、双卡可用的配置验证最终选卡结果，避免所有测试都手工指定卡号而绕过自动回退。

## 案例 5：复制模板导致跨硬件参数污染

来源为 [#1504，Qwen3-0.6B PPU FP8，P2-2 和 P2-3](https://github.com/flitai-io/gpuworks/pull/1504#pullrequestreview-6554445329)。

### 发现的问题

PPU 模板中误用了昇腾参数。

```text
--device npu
--attention-backend ascend
```

该 PR 移除了这两组参数，专项测试覆盖了这一个规格。其他模板仍有复制相同错误的可能。

### 后续经验

发现复制粘贴导致的配置错误后，检查其他同类型模板是否存在相同问题。对于具有明确共性的约束，增加目录级回归测试，并检查实际遍历的规格数量大于零。

检查最终命令时，可用 `slices.Concat(launch.Entrypoint, launch.Argv)` 避免改写原切片的底层数组。核对注释、权重来源和实际运行参数。本例同时支持 HuggingFace 和 ModelScope，注释应兼顾两者。`--dtype bfloat16` 的必要性或兼容性仍需在锁定镜像的真实 PPU 上验证。

<a id="ci-baseline"></a>

## 案例 6：CI 失败可能来自主线已有问题

来源为 [#1504](https://github.com/flitai-io/gpuworks/pull/1504) 的审计测试及[同步后的 CI](https://github.com/flitai-io/gpuworks/actions/runs/52494675204)。

### 实际解决过程

该 PR 只修改了模型模板及测试，但 CI 中的审计接口测试出现 HTTP 503，错误码为 `DIAGNOSTICS_COLLECTION_TERM_ENDED`。

我们在相同的测试条件下，对 PR 分支和当时的主线分别重复执行目标用例。

| 测试条件 | PR `43e13ca24` 通过次数 | 当时主线 `b9bbca98e` 通过次数 |
|---|---:|---:|
| Go 并行度 1 | 1/10 | 0/10 |
| Go 并行度 2 | 10/10 | 10/10 |

测试中的就绪探针依赖错误字符串判断。探针查找 `leader`，而任期尚未就绪时可能返回 `stopped leading`，导致探针提前退出。

主线修复后，我们同步了上游代码，保持原有七文件补丁不变。提交 `0f03ed8e7` 上原失败子用例复测 20/20 通过，最终 GitHub 检查 15/15 通过。

### 后续经验

1. 保存失败日志、提交及运行环境。
2. 提取最小失败用例。
3. 使用相同的 build tags、覆盖率、并行度和运行参数复现。
4. 在目标分支做对照实验，记录两边的通过次数和总次数。
5. 检查主线是否已有修复。
6. 根据根因决定同步上游、修复当前代码或单独报告问题。同步后核对净差异，重跑受影响检查。

不能仅凭 PR 没有修改报错文件，就认定失败与当前改动无关。

## 案例 7：运行时补丁需要验证可重建性和重复执行

来源为 [#1516](https://github.com/flitai-io/gpuworks/pull/1516) 的[补丁配方](https://github.com/flitai-io/gpuworks/tree/26b03a444977da0042f399c1052498f655775a04/build/inference-templates/voxtral-realtime)。

### 实际解决过程

Voxtral Realtime 的预启动补丁需要同时支持多个 vLLM 版本，且修改镜像内的两份 Python 源文件。旧补丁无法识别 v0.34.0 的源码，预启动时报告 `unsupported Voxtral source`。

这次实现采取了以下措施。

- 提供可审查的补丁源码。
- 提供确定性构建脚本及 `--check`。
- 测试实际发布的压缩包。
- 对上游源码和修补后的文件分别校验 SHA-256。
- 在首次写入前完成所有源文件和生成结果的校验。
- 对已经正确修补的文件跳过重复修改。
- 保留新版运行时已经实现的逻辑。
- 验证旧版本修补结果保持一致。

### 后续经验

修改运行时补丁时，需要覆盖正常执行、未知源码、生成结果异常、重复执行、旧版本兼容及中断清理场景。对第二份输入或生成结果注入错误，确认第一份文件也未改写。逐文件替换无法保证跨文件事务，说明验证范围时应保留这条边界。

离线测试通过后，仍需单独验证实际容器启动和真实推理。新建干净容器会重新应用补丁，验证幂等性还要在已修补的文件上再次执行。

## 案例 8：CI 全绿仍可能缺少合并条件

来源为 [#1504](https://github.com/flitai-io/gpuworks/pull/1504) 和 [#1516](https://github.com/flitai-io/gpuworks/pull/1516) 的验证记录。

两条 PR 在上述版本的 GitHub 检查均为 15/15 通过，但仍存在实际硬件验证和配套决策记录方面的缺口。

按当时的 [change-record gate](https://github.com/flitai-io/gpuworks/blob/26b03a444977da0042f399c1052498f655775a04/scripts/changerecord/README.md)，GitHub Actions 对 `decision` 类型变更不会实际核验私有仓库中的配套记录。两次本地 `make test` 都因记录核验失败而退出 2，后续完整套件尚未执行。独立通过的测试可以单列。

### 后续经验

合并前分别检查 CI 结果、Review 意见、配套记录、实际硬件验收，以及 PR 描述与最终提交的一致性。任何一项缺失，都应如实说明。

<a id="new-case"></a>

## 如何补充案例

优先将可自动检测的问题转化为回归测试。对涉及设计取舍、硬件差异和跨模块影响的经验，按以下格式记录。尚未实施的修复应标为建议，后续有证据再补充结果。

```markdown
## 案例名称

附 PR 链接、具体 Review 链接和被评审的 commit。

### 发现的问题

### 为什么原来的检查没有发现

### 最终解决方案

### 验证依据

### 后续遇到类似问题时应该检查什么
```
