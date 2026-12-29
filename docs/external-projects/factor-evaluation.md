# FE · 恢复准入证据，区分定义变化和真实增量

**P0 先验清单，P1 才复核数值。** 远端已有可安装的 2.0.0 评估库。以 `pyproject.toml`、`AGENTS.md` 和 `docs/framework_contracts.md` 为准。只处理裁判正确性和兼容性，生产方组织研究，不在 FE 内建设研究平台。

## 新会话任务

> 请只在 [`factor-evaluation`](https://github.com/yuping322/factor-evaluation) 仓库按下文执行。已核对的版本是 [`0023daae`](https://github.com/yuping322/factor-evaluation/tree/0023daae6dc6d792ded3bdd1ef3404382df0420e)，FC 对照版是 [`19b52d6`](https://github.com/yuping322/factor-compute/tree/19b52d6e820efa9247dad56d417bd617bee68aa0)。开始先读本仓 `AGENTS.md`，检查工作区、分支和远端 `main` 的后续提交。已有修复只补验收。其他仓库只读，优先使用合成样本及已有结果，禁止全量挖掘、真实大回测、生产发布和修改历史证据。

## 第一批 · 确认旧结论可追溯

1. 读 `src/factor_evaluation/admission.py` 和 `cli.py`。固定 Python、FE、`quant-core>=1.0.2,<1.1`。验证一组自带验收样本。历史文件由研究方提供，至少包含原始 manifest、summary、执行命令、配置、原试验总数及失败试验记录、旧版输入标识和产物摘要。对研究方逐个确认到底谁计算因子、谁做准入、谁最终写清单。
2. 分别取 FE `export_admitted_factors_manifest` 导出的 1.0 与 QSearch 单次及累计 1.1。运行 `factor-eval verify-manifest "$MANIFEST"`，再检查来源。对缺摘要、篡改后未重算、非有限值、空状态、方向为布尔或零、无效期限、Gate6 字符串分别保留拒绝证据。重新计算合法摘要后再测语义反例。历史原件只读。
3. 区分格式正确、版本可定位、准入证据完整、允许具体用途四件事。不能靠摘要证明版本、收益或 Gate6 真实。若有合法旧证据，按原配置复核一个已准入和一个未通过样本。缺输入或原试验全集时，只给可复现范围和缺项，不能重新给幸存者发证。

## 第二批 · 给研究调用方的配对要求

- 取 FC [逐因子清单](https://github.com/yuping322/factor-compute/blob/19b52d6e820efa9247dad56d417bd617bee68aa0/docs/factor-compatibility.csv) 中 `相对5a587caf复核范围` 非空的 170 项。按清单实际解析名与真实消费清单取交集，先做命中的 16 项换输入及 7 项仅改回看。余下 147 项含后端变化。按来源、版本和实际使用补录未命中项。别把 170 当运行队列。
- 首批每个在用类别选一个能手算的例子，建议 `earnings_ttm`、`ha_smallmid_highroe_lowturn`、`ha_repurchase_intensity_mom`、`gate_double_high_cash_debt`。由外部调用方生成旧 FC `5a587caf` 和新 FC `19b52d6` 两份同快照面板。另做新 FC 固定、只换快照的对照。母池、复权、日历、预热、状态初值、截止时点、标签和可交易掩码保持一致。该旧版本仅为代码对照，原研究版本要另核。
- 先对照第一处差异、缺失进入/退出、全样本和共同有效样本的覆盖、分位变化、阈值翻转和 Top-K 交集。再查追加未来行后历史是否不变。单独报告由换样本带来的变化。缺报告、静态行业、推定日、无计划 ID 等不可支持的结论逐项标缺。
- 后续获准评估时由调用方显式传 `audit_factor_stream` 的方向、`eligible`、`existing_library`、`truncated_loader`、`require_pit_audit`、`total_trials`、`entry_shift`、期限及原交易约束和费率。`strict_mode=True` 不会替代这些输入。新旧结果隔离缓存，保留原多重检验口径。只跑获准的子集，不用子集规模重写试验总数。

## 第三批 · 输出给下游的判定

| 用途 | 要求研究方交付 | 禁止外推 |
|---|---|---|
| 主排序 | 同基线增量、样本外分期、换手、原成本和两倍成本、与同源信号重合 | 单项 IC 不能证明账户收益 |
| 过滤 | 被排除比例、误伤、规避的尾部损失、缺失占比 | 未知不可记作通过或安全 |
| 入场和条件 | 触发次数、有效状态、非触发对照、机会成本、状态外表现 | 不能自动晋升为通用主因子 |

输出每因子一行的版本、方向、期限、角色、来源、首差日、有效样本、限制、复现状态和结论。可选结论为沿用、限用途、暂停或证据不足。策略级净成本交 SE/SAA。FE 不导入 FC、QSearch 或策略仓库，确认生产端有误时把最小反例退回生产端。

## 仓库验证

`ruff check src tests docs/examples/acceptance.py`、`pytest -v`、`python docs/examples/acceptance.py --reference`、`python docs/examples/acceptance.py --package`。更改裁判前后要展示同一输入的异同。

## 交接

请返回实际提交号、输入版本与摘要、复现命令、通过和失败样例、尚缺证据及接收项目。缺真实数据时完成可独立执行的检查，标明未验证项。若有本仓改动，按仓库检查要求验证，提交前同步远端，整合并复验后正常推送 GitHub `main`，核对提交已包含。保护他人工作，不强推，不提交凭据或真实数据。若无需修改，报告证据即可。
