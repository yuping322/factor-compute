# QData · 核实财务、行业与公告的历史可见性

**P0，可独立开工。** 先回答每个决策日到底能读到哪一版数据。第一批交付给 SAA、FC 和做配对验证的研究方。缺字段的项目单独阻断，不拖住已核实的项目。

## 新会话任务

> 请只在 [`quant-data-platform`](https://github.com/yuping322/quant-data-platform) 仓库按下文执行。已核对的版本是 [`6796db55`](https://github.com/yuping322/quant-data-platform/tree/6796db5548708d3ba62dc0a24d78b2a8dae7c029)，FC 对照版是 [`19b52d6`](https://github.com/yuping322/factor-compute/tree/19b52d6e820efa9247dad56d417bd617bee68aa0)。开始先读本仓 `AGENTS.md`，检查工作区、分支和远端 `main` 的后续提交。已有修复只补验收。其他仓库只读，优先使用合成样本及已有结果，禁止全量挖掘、真实大回测、生产发布和修改历史证据。

## 第一批 · 财务字段和披露版本

1. 从 `src/qdata/contracts/builtin_tables.json`、`src/qdata/contracts/overlay.py`、`src/qdata/providers/tushare.py`、`src/qdata/providers/eastmoney.py`、`src/qdata/providers/sina.py` 和 `scripts/fulla_views.py` 追到快照读回。逐字段记录源列、落库列、单位、报告期、合并范围、发布时间、首次观测时间、修订序号、存储键和空值语义。读路径只用公开客户端，写路径走 `IngestionService`。用独立临时根目录，别动现有 `CURRENT`。
2. 逐项查 `financial_income.operating_revenue_yoy`、`net_profit_yoy`、`net_profit_cut`。Tushare 的 `_normalize_financial_income` 未直接填这三项。另表 `fina_indicator` 有 `or_yoy`、`netprofit_yoy`、`netprofit_cut_yoy`，先查单季或累计、归母或合并、元或百分点，不能仅凭相似命名联表。扣非同比不能替代扣非金额。EastMoney 已有 `DEDUCT_PARENT_NETPROFIT` 映射，先追实际使用链。保留来源优先顺序与冲突值。
3. 区分公告原始时间、法定推定日和抓取日。检查 EastMoney 缺 `NOTICE_DATE` 时的回退、同次抓取仅保留最新版本及新浪推定日。严格时点样本隔离推定值，旧版已丢失就标缺口。不要伪造修订前的值。日期只有日粒度时不能证明当日开盘可用。
4. 构造股票 A、B，五个连续季度，另加一份母公司报表、缺一季、迟发更正及同日两版。股票 A 各期年内累计净利依次为 10、30、60、100、次年 50。首季更正为 12，其他累计不变。按更正前后分别读回全部可见版本，另一只股票不受影响。FC 侧严格四季和应从 140 变为 138。QData 只需提供可复算的版本行，不在上游写因子公式。
5. 先查既有发布清单和少量授权样本。按来源、年、报告期、字段输出应有数、可见数、非空数、重复和冲突数、推定日占比及可用起止。缺分母写未知。验证 `6796db55` 的缺列过滤不会放宽为全表，另以契约和覆盖证据区分缺表、缺列、未发布、范围不足和已覆盖但无事件。
6. 与 MRE 共用 [换手率反例](https://github.com/yuping322/market-risk-engine/blob/fd746752cfe3837bf61fe8effdb4aa79fc138115/docs/DEPENDENCIES.md)。同一笔 5% 的普通换手率，`scripts/fulla_sessions.py` 将 5 改名为 `stock_valuation.turnover_ratio`，通用 Tushare 写入时除 100 成为 0.05。按生产者、快照和分区核实际单位及读回。明确兼容转换位置和版本，不能凭数值大小猜测，不得替代自由流通换手率。用 0.5%、5% 和缺失值检验只转换一次，并通知 MRE、SAA 与 QSearch 核各自回退路径。

## 第二批 · 与 SAA 同步的回购、预告和行业

| 对象 | 在已有功能上补查 | 验收反例 |
|---|---|---|
| 回购 | `scripts/fulla_supplement.py`、`fulla_coverage.py` 与 `contract.storage_key`。当前股票加公告日不能表达同日多笔。核实公告 ID、计划 ID、进度/独立金额、原单位、撤回、修订时间、幂等写入与历史版本读取。若演进存储键，隔离新版本并给旧快照读取测试 | 两个计划同日同额均保留，同一公告重复导入只一次。计划 A 累计 10→25→18→撤回，交给 FC 可复算 +10、+15、−7、−18。只查后半窗也须有足够前史。无计划标识不可推断累计净流 |
| 预告 | 核股票、目标报告期、披露时间、上下限单位、状态、更正和撤回。把原始事件交给下游，不能把每日填充当重复公告 | 周六公告、周一休市、周二首个交易日。FC 在归属日和随后 45 个交易日可见，第 46 日失效，期间撤回立即清空 |
| 行业 | 当前 `index_member_all(is_new='Y')` 和抓取日不足以重建历史。需要行业体系/版本、股票、成员进入、退出、公告与观测时间。定义退出日是否包含 | A 转 B 后才收到 A 的旧更正，当前仍为 B。上市前、退出空档、无历史均保留未知，禁止今日行业倒填 |

若源无法提供稳定身份，先交可用范围与不可辨别样例，避免只加一列 `plan_id` 而写入时仍丢记录。交给 SAA 一份原生 `symbol / announce_date / repurchase_amount` 脱敏结构样本，并附“已覆盖无事件”和“未发布”两份对照。

## 第三批 · 由真实消费者触发

- 审计和股东先查 `scripts/fulla_optional.py`、`fulla_coverage.py`。核实 `ann_date` 到 FC `announce_date` 的语义及可见性。股东户数需真实发布日期，区分十大股东与十大流通股东。不得用固定 120 日推定审计日。
- 分析师先查 `scripts/fulla_events.py` 的观察日当年 EPS。缺预测目标财年、发布版本、机构或人数时分别降级。跨年 FY1/FY2 不从单个均值倒推。
- 个股限价先核 `stk_limit_price` 已有双侧价格与特殊交易日覆盖。涨跌停标志须单独约定是否触及、收盘封板或不可成交。外部 LLM、ESG 和代理没有指名消费者时暂缓。

## 验证和交付

先运行 `pytest -q tests/api/test_pit.py tests/providers/test_tushare_provider.py tests/test_fulla_supplement.py tests/test_fulla_events.py tests/test_fulla_snapshot.py tests/test_post_freeze_data_correctness_audit.py`。有改动再执行仓库全量检查，包括 `ruff check src tests scripts`、`mypy --ignore-missing-imports --no-strict-optional src/qdata` 和 `pytest -q`。

交付字段映射表、版本化合成快照生成方法、逐条预期、覆盖例外及各数据集的可用结论。附固定快照 ID、清单摘要和时间约定。SAA 或 FC 需要适配的字段单列移交。在新根目录复演旧快照可读、新快照幂等、修订不改旧读取结果，再讨论发布。

## 交接

请返回实际提交号、输入版本与摘要、复现命令、通过和失败样例、尚缺证据及接收项目。缺真实数据时完成可独立执行的检查，标明未验证项。若有本仓改动，按仓库检查要求验证，提交前同步远端，整合并复验后正常推送 GitHub `main`，核对提交已包含。保护他人工作，不强推，不提交凭据或真实数据。若无需修改，报告证据即可。
