# Strategy Evaluation · 卡片复核与策略重评边界

**P1，先做契约验收。** 仅在有明确候选、证据和研究授权后评估收益。检查策略版本变化是否需要重新准入。沿用现有裁判和阈值。

## 新会话任务

> 请只在 [`strategy-evaluation`](https://github.com/yuping322/strategy-evaluation) 仓库按下文执行。已核对的版本是 [`88f43460`](https://github.com/yuping322/strategy-evaluation/tree/88f43460951e198e687ac52fa1807309338a30be)，FC 对照版是 [`19b52d6`](https://github.com/yuping322/factor-compute/tree/19b52d6e820efa9247dad56d417bd617bee68aa0)。开始先读本仓 `AGENTS.md`，检查工作区、分支和远端 `main` 的后续提交。已有修复只补验收。其他仓库只读，优先使用合成样本及已有结果，禁止全量挖掘、真实大回测、生产发布和修改历史证据。

## 现在可以做

1. 从 `src/strategy_evaluation/contracts/factor_manifest.py`、`cli.py`、`passport/schema.py` 到 `bridge/fpe_export.py` 梳理输入和输出。与 SB 使用相同的正反清单、临时策略卡和 `tests/fixtures/sizing_parity_vectors.json`。通过文件交接，不在 SE 运行时引入 FE、FC、SB、SAA 或 FPE。
2. 对因子型策略显式传入清单。先调用 `load_factor_manifest(..., require_sha256=True)` 和 `validate_card_against_manifest`，分别核摘要、FE 来源、正式名、角色、Gate6、方向、期限、状态及具体预设。1.1 缺摘要应拒绝。用摘要正确但角色错误的样本单测用途。事件或规则策略按其原有契约验收，不虚构因子依赖。
3. 对同一卡片，比较 SB 和 SE 的读取、拒绝原因和最后结果。发现分歧先区分输入不同、协议版本不同、真实规则不一致。复核 `strategy-eval verify-passport --passport "$PASSPORT" --kind strategy`。文件完整、未过期、逻辑哈希一致、获准预设一致、结果为 PASS 分别核查。仅检验旧凭证不生成新凭证。
4. 建变化表。只改说明且输入输出不变的记录证据。财报期、公告、可用池、方向、缺失回退、排序、交易时点、成本或持仓约束变化，先给目标路径和可能影响，不能继承旧绩效。冻结卡或凭证原件不改写。

## 另获授权后才做

- 由研究方提供冻结实现、策略卡、指定 FE 清单、快照 ID、初始仓位、样本和费用表。通过 `strategy-eval check --help` 核实本版参数，因子型显式指定 `--factor-manifest`。先复现原版，再跑单项变更，保持其他条件相同。
- 核对历史前缀、信号可见与下单时间、成分和复权、停复牌、涨跌停、整手、滞后 ADV、最低费用和双倍摩擦。输出可成交前后差异、样本外净增量、回撤、换手、尾部、与现有策略重合及失效区间。依据项目现有 Gate 判定，缺样本不能发 PASS。
- 通过才交付对应版本的策略凭证、获准预设、权重摘要和适用边界给 SB/SAA。向 FPE 输出使用既有 `export-fpe` 协议。数值优化属于 FPE，不在 SE 新建优化器。

## 验收与交付

`ruff check src tests` 和 `pytest -v -W error::FutureWarning -W error::RuntimeWarning --cov=strategy_evaluation --cov-fail-under=90`。交付每张卡的沿用依据、重评原因或缺项，及与 SB 的一致性矩阵。没有候选时在契约层收工。

## 交接

请返回实际提交号、输入版本与摘要、复现命令、通过和失败样例、尚缺证据及接收项目。缺真实数据时完成可独立执行的检查，标明未验证项。若有本仓改动，按仓库检查要求验证，提交前同步远端，整合并复验后正常推送 GitHub `main`，核对提交已包含。保护他人工作，不强推，不提交凭据或真实数据。若无需修改，报告证据即可。
