# SAA · 现有策略的信号差异、净增量和执行成本

**P0 可先开工。** 先验证实际走了哪个数据源，再判断 FC 差异会不会改变入池、排序和成交。账户级研究以已冻结证据为基线。现有策略独立实现，不能因 FC 改动直接换公式。

## 新会话任务

> 请只在 [`short-alpha-admission`](https://github.com/yuping322/short-alpha-admission) 仓库按下文执行。已核对的版本是 [`c56c9eec`](https://github.com/yuping322/short-alpha-admission/tree/c56c9eec9e44b21b032bf3c3a841d9c6a552c200)，FC 对照版是 [`19b52d6`](https://github.com/yuping322/factor-compute/tree/19b52d6e820efa9247dad56d417bd617bee68aa0)。开始先读本仓 `AGENTS.md`，检查工作区、分支和远端 `main` 的后续提交。已有修复只补验收。其他仓库只读，优先使用合成样本及已有结果，禁止全量挖掘、真实大回测、生产发布和修改历史证据。

## 先固定边界和基线

先读 `docs/operations/SIGNAL_INTEGRITY.md` 和 `docs/operations/INTEGRITY_PAIRS.csv`。表中 7 组共 27 行是实验设计。Spear 历史版本读取、逐日行业、周末对齐、7 号资格与催化拆分、9 号同报告期、趋势和 BRAR 修复均已有记录。先跑已有测试再补缺口。核心层冻结，新增对照放 `extensions/` 或已有研究工具区域。不改生产配置、预算、调度、策略卡、纸盘或历史账本。

与本仓 [实盘评审升级建议稿](https://github.com/yuping322/short-alpha-admission/blob/c56c9eec9e44b21b032bf3c3a841d9c6a552c200/docs/plans/SAA_LIVE_READINESS_UPGRADE_20261229.md) 合并排期。第一批纳入 B01，订单证据和卖出核账对接 B04、B05，跨仓评估版本对接 A02、C05。建议稿优先用账户 40、42 做全流程诊断，保留原 11 本账。长矛合成反例可先完成，完整事件与成交重评归 D02，等 B01、B04、C02 齐备。区分长矛**信号序号**与 SPEAR **组合版本号**。对照 SPEAR 2.0 卡片的次日开盘与冻结入口的次日 VWAP，SPEAR 3.0 的开盘触发不能直接记为同价买入。

## 第一批 · QData 直读和回退

1. 用 QData `6796db55` 原生结构建临时小快照。检查 `src/short_alpha_admission/market_data/contracts.py` 和 `extensions/src/short_alpha_admission_extensions/data_sources/qdata_provider.py`。回购源为 `symbol / announce_date / repurchase_amount`，策略契约为 `stock_code / trade_date / repurchase_amount`。核对查询下推、股票代码、日期转换与真实公告语义，不能只在已改名的表上测。这里的 `trade_date` 表示公告日期，归属到交易日另算。
2. 每个样本分别禁用和允许回退。覆盖列全、只有公告日、缺关键列、快照未发布、已覆盖无事件、同日两笔、周末和停牌日。记录实际源、版本、首次可见和 `snapshot.fallback_datasets`。禁用时不能静默读取本地，允许时不能混同纯 QData 样本。缺数据不得静默视为零事件。
3. 读 `strategies/spear_history.py` 和 `strategies/high_attack_spear.py`，相对路径从扩展包起。采集每期来源选择。只有日期时按 SAA 日末可见约定处理。分别切断报告期末、公告交易日、修订前一日和更正日，不得借未来数据重算历史选择。

## 第二批 · 每次只改变一个定义

| 路径 | 对照项 | 观察量 |
|---|---|---|
| 长矛 3 与 FC `ha_smallmid_highroe_lowturn` | FC 的 ROE 为净利除以权益再乘 100。SAA 优先 `roe_waa` 再 `roe`。SAA 营收优先 `q_sales_yoy`、`tr_yoy`、`or_yoy`，FC 用披露的营收同比。核单季/累计、加权/期末、小数/百分点、市值元/万元及自由流通换手 | 在 ROE 2、营收 15 及上下两侧测试严格大于。比较 ROE 截顶 30 与 50，分开报资格翻转、20% 评分分项、总排名和入选变化。合法设计差异保留原策略 |
| 长矛 4、6 与 FC `ha_repurchase_intensity_mom`、`small_repurchase_val_rev_120d` | 原公告金额分组、截负和 60/120 日窗口，与可证明独立单笔或按计划累计净差并列。两条线的经济含义分别标注 | 同计划 10→25→18→撤回的净变化应为 +10、+15、−7、−18。加独立同额两笔、跨窗前史、停牌、周末、滚出日和缺行情行。无计划 ID 时阻断计划级结论 |
| 长矛 7、9 及行业 | 比较资格、催化排序、财报同期间、行业上限与行业未知状态 | FC 的 45 日预告状态不能直接替换长矛 7。旧期迟发修订、换行业前后各给一条最小轨迹 |

每个差异记录账户、策略版本、日期、股票、源列、可见时间、原值、新值、缺失原因、资格、排名、入选、目标权重和可执行时间。先分成适配缺陷、数据缺口、设计差异、无影响。只对确认的缺陷提最小修复，不强求两个项目数值相等。

## 第三批 · 只读核账

有既有 `SHA256SUMS` 封存演练目录时，指向全新输出目录执行以下审计。缺原件则输出所需文件和阻断范围，仍完成前两批合成验证。

```bash
export PYTHONPATH=src:extensions/src:.
python -m short_alpha_admission_extensions.research.paper_review.integrity \
  --review "$REVIEW" --output "$NEW_OUTPUT"
```

- 用账户、股票、信号日、执行日、方向和可得的订单 ID 逐笔对齐。核信号盘前、盘中、收盘后，区分生成时间与可证明的归档时间。盘中信号不能回填全天 VWAP。
- 分解价差、佣金及最低额、卖出税、内部转仓和外部净交易。成交价已含的滑点只计一次。核目标、可行、成交、实际持仓和现金闭合。拒单单列可规避与不可预知，拒单金额不是损失。
- 仅对文档同一封存样本复核 217 次尝试、166 买、51 拒、0 卖、约 20.03 bp 单边。其他样本不套数字，无卖出不能给往返实测。输出外部净额前后成本差、重复持仓和资金占用。

## 依赖齐备且另获研究授权后

先固定原版，再做单项修复，最后在同一修复基线上按配对表逐项消融。建议顺序为结构修复拒单的留现金与原序递补、长矛 6/7 的风格→事件资格→事件排序并查和 4 的重合、ATK 的 BRAR 与行业量价各自移除留现金及同额 15% 替换。季度 EPS 等待可追踪的单季史。保持母池、调仓相位、持仓初态、资金、费用和退出规则一致。报告成本后增量、回撤、尾部、换手、现金和分期稳定性，分列去掉 2025 年的敏感性。禁止用单因子收益替代组合贡献。

SAA 当前 `contracts/portfolio_release.py` 只接 `STRATEGY_BUDGET`，验证拒绝 `STOCK_TARGET`。跨策略数值优化交 FPE。新策略必须先有 SE 有效 PASS 凭证，本会话不新增或上线策略。

## 最小回归

```bash
export PYTHONPATH=src:extensions/src:.
python -m pytest -q tests/test_qdata_v2.py tests/test_qdata_provider_default.py \
  tests/test_signal_integrity.py tests/test_high_attack_spear.py \
  tests/test_spear_repurchase_window.py tests/test_integrity_audit.py \
  tests/test_portfolio_release.py tests/test_account_risk_projection.py
```

交给 QData 原生字段反例，交给 SE 需重评的定义，交给 FPE 经核账的成本和执行缺口。没有差异也要写所覆盖样本。

## 交接

请返回实际提交号、输入版本与摘要、复现命令、通过和失败样例、尚缺证据及接收项目。缺真实数据时完成可独立执行的检查，标明未验证项。若有本仓改动，按仓库检查要求验证，提交前同步远端，整合并复验后正常推送 GitHub `main`，核对提交已包含。保护他人工作，不强推，不提交凭据或真实数据。若无需修改，报告证据即可。
