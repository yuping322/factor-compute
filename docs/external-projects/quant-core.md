# Quant Core · Wilder 与 EMA 的整数输入兼容

**P2，可独立做。** FC 的合成测试在锁定的 `v1.0.2` 出现 9 次同类 pandas FutureWarning。目标是找出整数列写入小数初值的兼容问题，保留数值约定。本任务不升级其他仓库。

## 新会话任务

> 请只在 [`quant-core`](https://github.com/yuping322/quant-core) 仓库按下文执行。已核对的版本是 [`193f117f`](https://github.com/yuping322/quant-core/tree/193f117f809245f9b663a14a931f2237daef8295)，FC 对照版是 [`19b52d6`](https://github.com/yuping322/factor-compute/tree/19b52d6e820efa9247dad56d417bd617bee68aa0)。开始先读本仓 `AGENTS.md`，检查工作区、分支和远端 `main` 的后续提交。已有修复只补验收。其他仓库只读，优先使用合成样本及已有结果，禁止全量挖掘、真实大回测、生产发布和修改历史证据。

## 复现和定位

1. 分开记录当前 main 与 FC 锁定的 `v1.0.2`（提交 `6dbe3f67`）的 Python、pandas、NumPy 和函数实现。不要在其他环境正在使用的分支上切换版本。基线 main 与下游版本跨大版本，先查后续修复和可用补丁。
2. 从 `src/quant_core/indicators/wilder.py` 的 `ema_seeded` 检查 `tail.iloc[0] = seed`，同时排查 `wilder_mean_smooth`、`wilder_sum_smooth`。用整数 1 至 8、窗口 8，初始均值应为 4.5。比较整数和显式浮点输入。测试 `Series`、多列整型和混合浮点 `DataFrame`、有索引名、缺值、跳过前缀和历史过短。用 `-W error::FutureWarning` 将警告定位为失败。
3. 仅在当前版本仍能复现时做最小兼容修复。检查用于写初值的临时对象能否保存小数，不修改调用者输入，不统一更改所有算子的数据类型，不压制告警。保留各自的预热、skip、初始求和或均值、递推系数、缺失掩码和列索引。
4. 用手算递推和原浮点输出对照，检查追加未来行后历史不变。若仅历史版本有问题，交付受影响版本范围、可选的兼容补丁路径和下游验证建议。不要改写旧标签或自行发布版本。

## 验证与交付

按当前 CI 运行 Ruff、格式、mypy、`scripts/check_docs.py`、`scripts/check_catalog.py`、带基线的 `scripts/check_api_snapshot.py`，并覆盖单元、属性、数值基准和已有差分测试。明确哪些可选环境未验证。

向 FC 和 FE 提供整数/浮点对照、警告位置、适用版本与候选修订。FC 在独立会话复跑 `tests/test_run_factors_provider_default.py`、指标指纹及全套回归。FE 当前要求 `quant-core>=1.0.2,<1.1`。在没有兼容版本和复验结果前，FC 保持原锁。

## 交接

请返回实际提交号、输入版本与摘要、复现命令、通过和失败样例、尚缺证据及接收项目。缺真实数据时完成可独立执行的检查，标明未验证项。若有本仓改动，按仓库检查要求验证，提交前同步远端，整合并复验后正常推送 GitHub `main`，核对提交已包含。保护他人工作，不强推，不提交凭据或真实数据。若无需修改，报告证据即可。
