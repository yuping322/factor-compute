# FC 外部项目独立开发计划

**建议先开四个独立环境，分别处理 QData、QSearch、FE 和 SAA。** 点开对应的任务书，把全文发到目标仓库的新会话即可。各自从现有代码、合成样本和存量证据开始，缺另一仓的真实输出也能先做反例。每个项目只改本仓。跨仓移交用不可变文件和提交号，不依赖另一台机器的工作区或本地路径。

本计划对应 [FC `19b52d6`](https://github.com/yuping322/factor-compute/tree/19b52d6e820efa9247dad56d417bd617bee68aa0)，包含 `8f29151` 的合并修复及 [QData 锁定](../requirements-qdata.txt) `6796db55`。FC 数学库仍为 `quant-core v1.0.2`。每份任务书有独立的仓库基线。后续开发先核对远端最新提交，再决定哪些工作还需做。以下全是后续任务，本轮没有修改其他项目或运行真实因子回测。

## 按仓库分派

| 优先级与任务书 | 现在能独立完成 | 等待条件和交付去向 |
|---|---|---|
| P0 [QData](external-projects/quant-data-platform.md) | 按源追财报单位和披露版本，验证回购事件键、预告、行业历史 | 先给 SAA 原生回购样本，给 FC 和研究方字段字典、版本行及可用范围 |
| P0 [QSearch](external-projects/qsearch.md) | 复现单次及累计 1.1 清单缺摘要、版本和证书兜底风险，核同日换版缓存 | 把同一组正反文件交给 FE、AG、SB、SE。无需重新挖掘 |
| P0 [Factor Evaluation](external-projects/factor-evaluation.md) | 远端 `0023daae` 已有 2.0.0 可执行裁判。用内置样本和已有清单查来源、协议、试验全集 | 收到固定面板和旧证据后才做小样本配对。把可用角色和限制交研究方 |
| P0 [Short Alpha Admission](external-projects/short-alpha-admission.md) | 按本仓 B01 核数据源，查长矛 3/4/6 信号与封存成本 | 计划级回购依赖身份和前史。真实策略重评交 SE，核实的执行成本交 FPE |
| P1 [Alpha Governor](external-projects/alpha-governor.md) | 有条件项时，核清单读取、状态外行为和历史不变性 | 与 QSearch 共用 1.1 样本，给出返回、过滤和实际权重差异 |
| P1 [Strategy Builder](external-projects/strategy-builder.md) | 核正式名、用途、方向和策略卡，仓内保留零策略 | 拿到候选清单后交 SE 同一张卡和正反用例 |
| P1 [Strategy Evaluation](external-projects/strategy-evaluation.md) | 独立复查卡片和旧凭证，列出需要重评的版本 | 有冻结策略和授权后才重评。结果给 SB/SAA，适用证据给 FPE |
| P2 [Quant Core](external-projects/quant-core.md) | 独立定位 Wilder/EMA 整数输入告警，核新旧版本 | 仅给兼容性结论，FC 和 FE 分别验证后再考虑升级 |
| 按需 [Market Risk Engine](external-projects/market-risk-engine.md) | 现用风格独立计算，先与 QData 复核换手单位，按需追历史同名项 | 可验证的风险输入交 FPE。仅文档同名可停止 |
| 按需 [Factor Portfolio Engine](external-projects/factor-portfolio-engine.md) | 有实际组合使用时核预算和股票目标边界 | 等策略、风险、成本、交易限制齐备。SAA 当前只接策略预算 |
| 暂缓 [ETF Strategy Admission](external-projects/etf-strategy-admission.md) | 仅在存在具体 ETF 数据或风险穿透依赖时查影响 | 没有真实消费链就结束。策略实验另归 ETF Lab |

## 多环境交接顺序

1. **先对来源。** QData 交财报和回购的小样本，QSearch 交清单，FE 同时复查旧证据，SAA 用已封存演练先核账。真实发布缺失时只证明合成契约，不把未采集当成无事件。
2. **再对同一份文件。** QSearch 负责生成其 1.1 文件，FE 负责规范和准入证据，AG 负责条件状态，SB 和 SE 各自校验用途。先验文件摘要，再验角色。记录每个接收者的读取、报错、过滤及允许用途。不能通过降低一个消费者的要求让整个链路看似通过。
3. **再对数值。** 研究调用方先固定快照只换 FC，再固定 FC 只换快照。若旧版本读不了同一快照，交付同源冻结面板并标明仅验证公式，不能宣称验证了数据读取。SAA 独立实现另查，不能用 FC 数值直接替换。
4. **最后才谈策略和组合。** 先出变化归因，确认数据和样本有效后另行授权研究。SE 负责离线准入，SAA 负责执行与记账，FPE 负责编制组合决策。技术验证不改生产发布、预算和历史结果。

### 每个环境返回同一份交接摘要

以下是工作报告模板，不往现有 manifest 或策略卡增加字段。无适用项写明原因。保留失败样例和上一版可用输入。

```text
项目 / 负责范围 / 接收方
起始与最终完整 Git SHA / 已核对的远端 main / 环境及依赖锁
样本类型（合成、历史原件、真实抽样）/ 来源与版本 / 快照 ID / 文件摘要
截止时间与时区 / 母池与日历 / 预热、复权、单位和缺失处理
旧版与新版唯一变量 / 复现命令 / 预期、实际、首个差异和失败原因
交付物的不可变地址 / 摘要 / 允许用途 / 阻断项 / 恢复办法
```

真实数据、凭据和账户文件留在获准环境，只交脱敏样本、可追溯引用和摘要。新环境没有旧数据时先执行可独立部分。跨仓新能力须由消费方独立采纳，禁止从另一个仓库直接改锁、改策略或发版。

## 按因子缩小范围

[170 项复核表](external-projects/review-scope.csv) 可直接按正式名筛选。它基于 `5a587caf` 与 `19b52d6` 的 `tests/data/catalog_snapshot.json` 逐项比较输入映射和回看，复核原因取 [FC 兼容清单](factor-compatibility.csv)。16 项更换输入、7 项仅调整回看、147 项登记未变但需复核公共处理。两类变化同时出现时归入更换输入。映射标记只表示 FC 代码路径。

其中 30 项与 [MRE 历史对照表](https://github.com/yuping322/market-risk-engine/blob/fd746752cfe3837bf61fe8effdb4aa79fc138115/docs/factor-inputs.csv) 的 `当前主名` 精确相同。空白仅代表没有精确同名，不能证明无间接使用。实际工作先和消费记录、准入版本取交集。默认不重跑 170 项，更不重跑全部 2,913 项。

## QData 缺口与小样本验收

以 [锁定版本](../requirements-qdata.txt) `6796db55` 的 `src/qdata/contracts/builtin_tables.json` 和 `src/qdata/providers/tushare.py` 为依据。表中数字是 FC 登记项的静态关联数，可能重叠。已声明字段仍需验证来源实际填充。

| 事项 | 已知依赖和缺口 | 最小验收 |
|---|---|---|
| 营收、净利和扣非 | Tushare 的 `_normalize_financial_income` 未直接填充 `operating_revenue_yoy`、`net_profit_yoy`、`net_profit_cut`。仅 `pit.operating_revenue_yoy` 就有 10 项直接引用，其中 7 项为高进攻公式。其他来源或加工层可能补充 | 先按源、报告期、年份查非空率、原始值与归一值。核对单季、年内累计、同比、小数和百分点。`fina_indicator.or_yoy` 需核定义，`netprofit_cut_yoy` 不能替代扣非金额。用原公告验证更正前后结果 |
| 行业历史 | 103 项关联，含 4 项间接行业聚合。当前表有 `fetch_date`，缺少成员生效历史 | 记录生效、退出和真实可见时间。覆盖上市、换行业、缺失、旧期迟发更正。禁止使用今日分类回填历史 |
| 回购与预告 | 2 项滚动回购依赖单笔流。当前回购表以股票和公告日为键，缺 `plan_id`。预告状态需核撤回和更新 | 明确事件标识、计划、金额是累计还是增量、撤回及版本时间。核对同日多笔、周末公告、跨窗首次进度和更正。分辨无事件、未发布和覆盖不足。预告归属日及随后 45 个交易日有效 |
| 分析师 | 29 项关联。缺真实 `pub_date`，只有报告期、EPS 均值、人数等基础字段 | 补预测目标财年、版本及发布时间，跨年核对 FY1、FY2。单个均值不得反推历史双财年预测 |
| 股东与审计 | 7 项关联普通股东发布时间，6 项需要 `top10_holders`，3 项需要审计公告日 | 补真实披露日和版本，十大股东需提供可查来源。公告前不可见，修订不回写历史，不用固定天数推定审计日 |
| 其他来源 | 默认未映射 46 项，含 LLM 33、ESG 5、个股涨跌停 7、评估标签 1。另有 3 项默认关闭的代理 | 仅按明确消费需求接入。限价估计与交易所实际限制分开。代理需显式同意并标明来源。标签仅评估 |

## FE 与策略复核顺序

1. 从[逐因子清单](factor-compatibility.csv)筛选“相对5a587caf复核范围”非空的 170 项，与实际使用清单和原准入版本取交集。优先核对 23 项登记差异，其中 16 项更换输入键，另 7 项仅调整回看。还要纳入后端逻辑变化但登记未变的消费者。170 项是静态线索，不代表全部历史结果发生变化。
2. 在同样的母池、交易日历、复权和快照下，用少量已知公告做旧版与新版配对。先核四季合计、同比、利润率、阈值、回购和缺失掩码。详见[口径与验收](factor-contract-review.md)。源字段未通过核对的项目保留“待验证”。
3. 待允许开展研究后，复用原样本和费率。主排序看相对既有信号的净增量与换手，过滤项看排除覆盖、误伤和尾部风险，入场项看触发后收益与机会成本。输出样本外结果及失败案例，避免把同源因子重复计作独立贡献。
4. 下游按实际实现作决策。Strategy Builder 对照 `src/strategy_builder/manifest_loader.py`。SAA 对照 `extensions/src/short_alpha_admission_extensions/strategies/high_attack_spear.py` 中的 `q_roe`、`q_sales_yoy` 和回购分组、截负、缺失补零逻辑，并回查同目录 `spear_history.py` 的逐期来源。FC 的提交不会自动改变这些实现。
