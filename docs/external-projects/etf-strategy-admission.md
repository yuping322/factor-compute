# ETF Admission · 确认共享数据和成分穿透边界

**暂缓。** 有具体 ETF 策略、申赎或风险报告读取 FC 衍生结果、已变化的 QData 数据或 MRE 穿透结果时再启动。仅依赖同一底层库不能证明需要迁移。

## 新会话任务

> 请只在 [`etf-strategy-admission`](https://github.com/yuping322/etf-strategy-admission) 仓库按下文执行。已核对的版本是 [`d881778a`](https://github.com/yuping322/etf-strategy-admission/tree/d881778a9e336fcfb00754032d490b6b643fa898)，FC 对照版是 [`19b52d6`](https://github.com/yuping322/factor-compute/tree/19b52d6e820efa9247dad56d417bd617bee68aa0)。开始先读本仓 `AGENTS.md`，检查工作区、分支和远端 `main` 的后续提交。已有修复只补验收。其他仓库只读，优先使用合成样本及已有结果，禁止全量挖掘、真实大回测、生产发布和修改历史证据。

## 最小核查

1. 先读 `AGENTS.md`、`docs/operations/CURRENT_STATE.md`、`dependency/etf_strategy_lab.lock.yaml` 和 `dependency/strategy_registry.lock.yaml`。列出策略版本、插件版本、实际读取字段、传入信号和证据文件。若仅共享环境，给“无直接影响”及搜索范围，结束任务。
2. 若使用成分穿透，构造两次成分发布、行业切换、迟发修订及成分缺失。区分指数成分、ETF 披露持仓和代理指数。核持仓基准日、披露日、可见日、覆盖权重、现金与未覆盖残余。历史信号不使用最新成分倒填。风险报告变化与目标持仓变化分开交付。
3. 若使用跨市场或宏观输入，核时区、交易日错位、节假日、可获得时间和字段单位。仅在确有消费时对照缺列过滤与空表处理。若信号公式、池、阈值、调仓日或执行价变化，退回 `etf-strategy-lab` 独立版本化和重新验收，不能在本仓直接开发策略。

## 验收与交接

仅验收核心兼容问题。先 `pytest -q -m "not requires_strategy_lab"`，安装既定插件后执行 `etf-admission registry-verify --installed --lock dependency/strategy_registry.lock.yaml` 与 `pytest -q -m requires_strategy_lab`。有变动时按本仓要求补齐 Ruff、mypy、摘要与脚本检查。

交付消费证明、输入差异、是否影响信号/交易/会计、需要重验的版本及责任仓库。不更新插件锁、例行工作流、`paper-state/*`、历史账本或发布标签。本次没有明确消费链时不启动 ETF 研究。

## 交接

请返回实际提交号、输入版本与摘要、复现命令、通过和失败样例、尚缺证据及接收项目。缺真实数据时完成可独立执行的检查，标明未验证项。若有本仓改动，按仓库检查要求验证，提交前同步远端，整合并复验后正常推送 GitHub `main`，核对提交已包含。保护他人工作，不强推，不提交凭据或真实数据。若无需修改，报告证据即可。
