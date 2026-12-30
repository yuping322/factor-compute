# factor-compute

独立的、面板原生的因子计算仓库。原 `analysis_v2` 不作为运行时依赖，也不被修改。

## 边界

- `quant-core`：无状态指标、因子算子和统计计算。
- `factor-compute`：因子清单、输入字段映射、PIT/复权/缓存适配和业务入口。
- 数据源、Parquet/数据库和策略仍由调用方提供。

[口径变更与验收](docs/factor-contract-review.md) · [逐因子兼容清单](docs/factor-compatibility.csv) · [外部依赖与后续计划](docs/external-dependencies-plan.md) · [数据源接口](docs/provider-factor-contract.md)

## 模块地图

```
factor_compute/
├── api.py              # get_factors / list_factors，稳定业务入口
├── model.py             # FactorSpec 核心模型；不 import 包内任何其它模块
├── catalog/
│   ├── catalog.py       # FactorCatalog 查询类（唯一允许碰 _by_name/_aliases 的地方）
│   ├── inventory.py     # legacy_manifest.json 唯一解析入口 + alias 查询封装
│   ├── compiler.py      # CatalogCompiler：alias 归属解析 + 冻结 catalog
│   └── default.py       # 默认 CATALOG 组装（active -> provider -> pending 三段）
├── authoring/           # 因子声明的通用能力：families（族参数化）/ expressions（表达式因子）
│                         # （只依赖 model）
├── execution/           # runner（执行入口）/ inputs（panels·loader 适配 + 加载缓存）/ validation
├── factors/             # 因子公式：technical / momentum / volatility / volume / sentiment /
│                         # financial / alpha / risk / production / parameterized / expression_factors
│                         # （只依赖 model + authoring + quant-core，不 import catalog/migration）
├── migration/           # legacy adapter（compute_batch 兼容）/ pending 占位符 / 迁移状态与报告
│                         # （可以依赖 model 和 catalog，model/catalog/execution/factors 不得反向依赖它）
└── provider_specs.py    # provider-backed（外部数据直通）因子契约
```

依赖方向由 `tools/check_architecture.py` 强制检查（`uv run python tools/check_architecture.py`）。

## 唯一因子写法

每个正式因子都是一个 `FactorSpec`，计算函数只接收对齐好的宽面板并返回一个宽面板：

```python
from factor_compute.catalog import factor
from quant_core.factors import momentum


@factor(
    name="momentum_20",
    inputs={"close": "daily.close"},
    lookback=20,
    category="momentum",
)
def momentum_20(close):
    return momentum(close, window=20)
```

业务调用统一为：

```python
from factor_compute import get_factors

frame = get_factors(
    ["momentum_20", "rsi_14"],
    panels={"daily.close": close_panel},
)
```

返回值是 `MultiIndex(date, symbol)`、列为因子名的 DataFrame。

连接 `quant-data-platform` 时使用 `get_factors_from_qdata`，它会固定一个
qdata snapshot，并按因子输入规范读取日线、估值和已治理的 PIT 财务字段：

```python
from factor_compute import get_factors_from_qdata

frame = get_factors_from_qdata(
    ["MA5", "PE"], "/data/qdata",
    start="2025-01-01", end="2025-03-31", symbols=["000001.SZ"],
)
```

更完整的字段、来源和缺口见 quant-data-platform 项目的
`docs/design/factor_data_source_mapping_v1_20260916.md`。

若下游本身要的是宽面板（`date` 索引、`(factor, symbol)` 两级列），传
`output="wide"` 可以跳过 `long` 格式的 `stack()` 重塑；这一步在批量计算
一组低成本因子时能占到调用总耗时的一半以上：

```python
wide = get_factors(
    ["momentum_20", "rsi_14"],
    panels={"daily.close": close_panel},
    output="wide",
)
```

## 状态

当前仓库包含统一运行时和 2913 个 active factors（`pending=0`、`provider=1`、`pure=2912`）。用 `factor_compute.migration_report()`（`migration/report.py`）拿精确数字，不要依赖本段文字里的整数——其中 `pure_specs` 由 quant-core 纯函数计算，`provider_specs`（当前为 1）是明确输入契约的 provider 直通。`migration.report.provider_breakdown()` 把 provider 部分按数据依赖拆成 `pit_field`（披露时点财务/审计字段直通）、`intraday`（分钟频）、`external`（新闻/宏观/analyst/ESG/LLM 等真正外部数据源）和 `unclassified`（尚未归类）四类。legacy manifest 已覆盖 2919 个 literal canonical 名称（56 个重复注册已显式归并，41 个无法静态命名的注册点保留在审计记录中），目前 `manifest_pending=0`、`pending_specs=0`。覆盖技术、动量、波动率、风险、成交量、情绪、财务/PIT、生产组合、新闻/宏观、事件、风格与 Alpha 家族。
目录保留 `PendingFactorError` 保护机制：若未来引入尚未迁移的清单项，调用会明确抛出
`PendingFactorError`，不会偷偷回退到旧实现。旧名称、别名和缓存列名由 manifest/契约测试锁定；
旧 `analysis_v2` 仓库不作为运行时依赖，也不被修改。

## qdata v2

在项目环境执行 `python -m pip install -r requirements-qdata.txt`，安装与 `routine-lake-v2-r1` 一致的固定版本。
将 `QDATA_ROOT` 指向包含 `snapshots/CURRENT` 和 `canonical/` 的库根目录。可用 `QDATA_SNAPSHOT_ID` 固定具体快照，跨进程复现时请显式指定。发布指针或清单损坏时停止读取。
默认提供器在创建时固定快照，命令行可用 --snapshot 指定历史版本。允许部分覆盖也会拒绝无法读取的分区和不可用的复权因子。

### quant-core v2.0.0 数值迁移

依赖标签为 `v2.0.0`，锁定提交 `20244b48b6d54d43bb3f12a463eb6af726a792f8`。
极值位置算子在整个窗口都缺失时返回 NaN。已有的合成样本中，
`alpha101_001`、`alpha101_096`、`alpha101_098` 的缺失位置和部分日期排序改变。
升级后须按新的版本重算相关输入，避免混用旧缓存和旧准入证据。
历史重放请使用原仓库提交及其锁文件。
`tests/test_numeric_snapshot.py` 用独立的逐窗口计算对照新行为，同时复核旧版整组指纹。

### 固定 CSI800 研究面板

`QDataPanelProvider.from_root` 支持 pit.close、pit.amount、pit.ep、pit.quality、pit.flow、pit.event 与 pit.eligible。使用明确的已提交快照、hfq、包含预热期的固定 start 和截止交易日 end。start 是整份研究面板的起点，改变起点会改变预热与可选池。输出标的筛选不改变截面。要求规范分区有显式带时区 known_at、每日停复牌状态和完整的 300/500 成分。缺少这些输入时停止计算，禁止按分区日期推断已知时间。
