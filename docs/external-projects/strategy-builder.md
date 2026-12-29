# Strategy Builder · 因子用途、方向和策略卡兼容

**P1，可以先用合成清单。** 本仓仅构造和导出，保持仓内零策略。交接对象是 QSearch、FE 和 SE，SAA 只接经批准的版本。

## 新会话任务

> 请只在 [`strategy-builder`](https://github.com/yuping322/strategy-builder) 仓库按下文执行。已核对的版本是 [`05c7496d`](https://github.com/yuping322/strategy-builder/tree/05c7496dc22b260809d00b79f868cbc8c193f37d)，FC 对照版是 [`19b52d6`](https://github.com/yuping322/factor-compute/tree/19b52d6e820efa9247dad56d417bd617bee68aa0)。开始先读本仓 `AGENTS.md`，检查工作区、分支和远端 `main` 的后续提交。已有修复只补验收。其他仓库只读，优先使用合成样本及已有结果，禁止全量挖掘、真实大回测、生产发布和修改历史证据。

## 输入与任务

1. 从 `src/strategy_builder/manifest_loader.py`、`factor_bridge.py`、`contract.py`、`eval_bridge.py` 和 `saa_exporter.py` 追踪清单→依赖→权重→评估→导出的每个边界。使用临时卡和小面板，禁止新增真实策略、研究目录或跨仓运行时导入。
2. 向 FE 和 QSearch 索取带版本的 1.0、单次及累计 1.1 及其拒绝样本。先由 FE 校验，再在本仓 `load_factor_manifest(..., require_sha256=True)`。默认 1.0 可缺摘要，1.1 要求摘要。将历史宽松读取与本次正式交接分列。执行 `strategy-builder validate --card "$CARD" --factor-manifest "$MANIFEST"`。漏传清单的通过不能当作已验证因子。
3. 用 FC [逐因子清单](https://github.com/yuping322/factor-compute/blob/19b52d6e820efa9247dad56d417bd617bee68aa0/docs/factor-compatibility.csv) 和生产方的实际解析结果匹配正式名、版本、方向、期限、单位和用途。注意 `sales_growth` 实际指向 `revenue_growth`。不要按字符串模糊匹配。FC 的用途限制与证书取允许范围的交集，冲突回报来源方。无需让 SB 依赖 FC 源码。

## 验收矩阵

| 测试 | 必查结果 |
|---|---|
| 主池与主排序 | `MAIN_POOL` 任何用途及任意 `primary` 都要真实 Gate6 通过。缺因子、空 FE 提交和方向非法必须可定位。伪造的 `unknown` 还需来源核对 |
| 受限用途 | `GATE_ONLY`、`ENTRY_OVERLAY`、历史 `REGIME_SCOPED` 作主排序应拒绝。用 `gate_double_high_cash_debt` 和 `chip_lhb_inst_vs_retail_20d` 举例。`future_return_1d` 只作标签，不能作为任何决策特征 |
| 条件项 | `CONDITIONAL_REGIME` 必须有目标状态。卡片校验通过和决策日实际状态匹配分开验证。缺状态、错状态交治理方或调用方阻断 |
| 输入桥 | `apply_manifest_directions` 用两个交易日三只股票和未来一行，核对 `date/symbol`、`as_of`、负方向主列仅翻转一次、过滤与入场保留原值、缺失不变。覆盖调用方已定向导致的重复翻转 |
| 导出边界 | 仅用已有测试凭证在临时目录检查摘要、策略逻辑、获准 preset、过期与三件套完整性。不可写入实际 SAA，也不能让无效凭证生成可注册配置 |

## 验证与交付

按仓库说明运行 `ruff check src scripts tests`、`mypy src scripts`、`python scripts/check_docs.py`、`python scripts/check_infra_redlines.py`、`pytest --cov=strategy_builder --cov-fail-under=90` 和 `strategy-builder doctor --repo-root .`。

交付清单条目→实际解析名→卡片用途→方向应用点→判定的对照表，以及与 SE 共用的正反例。区分生产方错误、策略卡错误和本仓兼容缺陷。只修最后一类，不为历史文件放宽门槛。

## 交接

请返回实际提交号、输入版本与摘要、复现命令、通过和失败样例、尚缺证据及接收项目。缺真实数据时完成可独立执行的检查，标明未验证项。若有本仓改动，按仓库检查要求验证，提交前同步远端，整合并复验后正常推送 GitHub `main`，核对提交已包含。保护他人工作，不强推，不提交凭据或真实数据。若无需修改，报告证据即可。
