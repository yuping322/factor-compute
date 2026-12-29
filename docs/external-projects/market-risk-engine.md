# MRE · 核对风险暴露和行业历史

**按需启动。** MRE 自有计算和 FC 对照表要分开。只有在消费受影响数据、复刻公式或交付风险模型时，才继续到模型验证。

## 新会话任务

> 请只在 [`market-risk-engine`](https://github.com/yuping322/market-risk-engine) 仓库按下文执行。已核对的版本是 [`fd746752`](https://github.com/yuping322/market-risk-engine/tree/fd746752cfe3837bf61fe8effdb4aa79fc138115)，FC 对照版是 [`19b52d6`](https://github.com/yuping322/factor-compute/tree/19b52d6e820efa9247dad56d417bd617bee68aa0)。开始先读本仓 `AGENTS.md`，检查工作区、分支和远端 `main` 的后续提交。已有修复只补验收。其他仓库只读，优先使用合成样本及已有结果，禁止全量挖掘、真实大回测、生产发布和修改历史证据。

## 先找实际依赖

先读本仓 `docs/DEPENDENCIES.md` 和 `docs/ROADMAP.md`。已确认当前风格由 MRE 自行构建，FC 用于追溯和后续可能的复用。已有依赖升级演练按路线图 0.4 延续。对 5% 换手样例，行情换算、FullA 估值回退和通用 QData 估值回退曾分别得到 5、5、0.05。先核生产者、分区单位和实际回退路径，用同一份样本交 QData 核对。不能据此推断整个线上数据集都有百倍偏差。

1. 读 `docs/factor-inputs.csv`、`docs/dimension-plan.csv`、`docs/migration-status.csv`、`docs/METHODS.md` 和 `tools/qdata_panel.py`。按 `当前主名` 与 FC [兼容清单](https://github.com/yuping322/factor-compute/blob/19b52d6e820efa9247dad56d417bd617bee68aa0/docs/factor-compatibility.csv) 中 `相对5a587caf复核范围` 非空项做精确交集。基线 133 个主名中命中 30 个，28 个行业项，另有 `net_asset_growth_rate`、`total_asset_growth_rate`。这是文档交集，尚不能作为运行依赖证据。
2. 分成仅历史解释、当前独立实现、消费相同数据、读取 FC 导出、直接调用。逐项写出数据集、函数路径、方向、权重、使用日期和输出文件。找不到运行路径时停止该项。未命中的同源口径按真实依赖另补。

## 有消费证据才对照

- 同一股票在行业 A→未知→B 后出现 A 的更正。以生效和可见双时点核逐日分组、未知比例、行业暴露和中性化。静态分类不能回填，部分覆盖须显示。两种增长口径区分交易日回看和同报告期比较，核对预热和首次可见。
- 风格、风险暴露、策略过滤和预期收益分别记录。FC 中 `gate_double_high_cash_debt`、`gate_ocf_ni_divergence_2q`、`gate_ar_inv_surge_anomaly` 若有真实使用，只评估缺失、集中度、尾部和误伤，不直接并成新收益因子。先查与现有行业、质量、波动项重复程度。
- 固定样本、收益单位、年化与币种。提供切换前后暴露变化、风险贡献、覆盖、样本外诊断可用性。追加未来观测不能改变历史快照。模拟获取时间的产物保持研究隔离。

## 验收与交接

用 `pytest -q tests/test_engine.py tests/test_local.py tests/test_cloud.py` 和仓库规定的 Ruff 检查。需要文件对照时用 `examples/generate.py` 的合成数据在新目录运行 `mre run`、`mre verify`。`risk_model.json` 采用 `risk_model/2.0`。有 FPE 环境才用 `tools/verify_fpe.py` 验读取与时间约束，单列“可解析”和“适用”。不要执行优化、调度或上传。

交付现用项对照表、覆盖与模型限制、快照摘要及允许使用的范围。对外公开报告、隔离研究产物和账户数据严格分离，无可用模型则不向 FPE 传生产输入。

## 交接

请返回实际提交号、输入版本与摘要、复现命令、通过和失败样例、尚缺证据及接收项目。缺真实数据时完成可独立执行的检查，标明未验证项。若有本仓改动，按仓库检查要求验证，提交前同步远端，整合并复验后正常推送 GitHub `main`，核对提交已包含。保护他人工作，不强推，不提交凭据或真实数据。若无需修改，报告证据即可。
