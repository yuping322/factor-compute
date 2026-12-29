# QSearch · 核对准入清单和监控缓存

**P0，先于跨仓验收。** 目标是让一次运行和累计结果都能说明来源，避免旧结果被当作新版本证据。无需启动挖掘、调用模型或连接真实数据湖。

## 新会话任务

> 请只在 [`qsearch`](https://github.com/yuping322/qsearch) 仓库按下文执行。已核对的版本是 [`52ea6a1d`](https://github.com/yuping322/qsearch/tree/52ea6a1dd49597b2237cc8a045c28836edd96695)，FC 对照版是 [`19b52d6`](https://github.com/yuping322/factor-compute/tree/19b52d6e820efa9247dad56d417bd617bee68aa0)。开始先读本仓 `AGENTS.md`，检查工作区、分支和远端 `main` 的后续提交。已有修复只补验收。其他仓库只读，优先使用合成样本及已有结果，禁止全量挖掘、真实大回测、生产发布和修改历史证据。

## 先复现两条输出链

1. 对照 `qsearch/engine/fe_admission_bridge.py`。`to_factor_compute_manifest` 输出的是内部 `qsearch_fe_manifest_v1`。`export_factor_manifest` 委托 FE 生成 1.0。`export_factor_manifest_v1_1` 供例行任务导出 1.1。三者分别留最小样本，不能按文件名互换。
2. 追踪 `qsearch/routine/runner.py` 的中间条目、单次 `factor_manifest.json` 与 `qsearch/routine/memory.py::export_cumulative_manifest`。基线直接写出的 1.1 看不到 `manifest_sha256`，单次版本可为空，累计可为 `unknown`。检查命令行和工作流是否有后处理，记录最终文件能否被各消费者读入。用临时目录，不能触碰真实 `state/`。
3. 从已有测试构造一条合法主池、一条限过滤、一条限入场、一条条件样本，另造一份缺证书、方向为 0、布尔方向、空状态、字符串门禁、重名冲突和被篡改的反例。只用合成报告。保留修改前失败输出及文件摘要。

## 交付一 · 生产端修正

- 区分研究草稿与可交接清单。记录实际计算方、表达式或公式版本、FE 版本、快照和配置。QSearch 自算的表达式不能伪称由 FC 计算。若没有可证明的绑定，输出研究记录并标明暂不可交接，不得随手填当天的 FC 提交。
- 核对 `route`、真实 Gate6 证据、方向 ±1、正整数期限、条件目标、证书与报告的一致性。修复默认主池、无效方向变 +1、`admitted` 或缺值变 Gate6 通过等路径。条件评估与无条件 Gate6 分列。证据缺失时隔离该条并解释原因，不把所有非主池都要求成主池通过。
- 同名跨报告先核定义、版本、方向和适用状态。完全相同可幂等合并，语义冲突禁止后写覆盖。历史累计记录按来源版本分组，缺来源留在历史索引，不统一重盖新版本。兼容读取旧状态，不原地改写旧凭证。
- 依 `factor_evaluation.admission.compute_manifest_sha256` 的规范，对最终对象去掉自身摘要字段、键排序、紧凑 UTF-8 JSON、禁止非有限值。单次和累计落盘、返回对象都要一致。固定时间和输入重导出应一致。整文件哈希另记，摘要正确仍需核证书。
- 在隔离环境把**同一份文件**给 FE `factor-eval verify-manifest`、Alpha Governor `load_factor_metas_from_manifest`、SB 与 SE 各自的 `load_factor_manifest`。分别记录结构、摘要、用途三层结果。不要为兼容放宽消费方，也不要在生产模块加入对 SB/SE 的依赖。

## 交付二 · 已有监控结果的复用

1. 读 `qsearch/routine/factor_monitor.py` 和 `monitor_state.py`。前者实际调用 FC 和 FE。后者检查 `latest_lake_date`、`config_fingerprint`、`factor_fingerprint`、`plan_reuse` 和整批跳过分支。重点是能识别末日的旧 Parquet 库。原生快照末日未知时已有保守路径。
2. 同一末日固定数据做正例，再分别改变 FC 版本、FE 版本、公式/别名、同日修订快照、母池、复权、期限、成本。整个批次和单行都不能误复用。稳定身份不可得时按未命中处理，旧缓存缺字段首次按过期处理。仅影响单项的变更验证无关项行为。
3. 本次核查 `requirements-qdata.txt` 为 `c56bacab`，FC 为 `6796db55`。先记录实际运行的版本，另测缺列过滤。`pyproject.toml` 的 monitor 依赖与 FC 开发版的版本约束也须验证。不要把升级依赖和修改结果口径混到一次对照里。

## 验收和交接

按 `.github/workflows/ci.yml` 做 AST 导入审计和 Ruff，执行 `pytest -q -m "not slow"`。交付单次/累计正反样本、生产者与接收者版本矩阵、缓存命中与拒绝表、旧状态迁移及退回方案。实际历史文件无权限时只给结构验证，不宣称旧准入全部失效。先交 FE 核验，副本给 AG、SB、SE。不要触发定时任务或改研究记忆。

## 交接

请返回实际提交号、输入版本与摘要、复现命令、通过和失败样例、尚缺证据及接收项目。缺真实数据时完成可独立执行的检查，标明未验证项。若有本仓改动，按仓库检查要求验证，提交前同步远端，整合并复验后正常推送 GitHub `main`，核对提交已包含。保护他人工作，不强推，不提交凭据或真实数据。若无需修改，报告证据即可。
