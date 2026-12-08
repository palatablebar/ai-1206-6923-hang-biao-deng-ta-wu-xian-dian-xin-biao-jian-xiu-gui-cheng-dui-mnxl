# 航标灯塔无线电信标检修规程检索系统 规格契约 (`SPEC`)

## 1. 数据结构与字段契约

### 1.1 多轮对话与字符偏移映射 (`beacon_dialog_lexer`)
- `RawDialogTurn`: `turn_id (str)`, `speaker (str)`, `text (str)`, `timestamp_utc (str)`
- `CharOffsetSpan`:
  - `[norm_start, norm_end)`：NFKC 归一且剔除零宽字符（`\u200b`、`\u200c`、`\u200d`、`\ufeff`、`\u2060`、`\u00ad`）后的半开区间
  - `[orig_start, orig_end)`：原始未清洗字符串半开区间，保证 `raw_text[orig_start:orig_end]` 精确还原实体表面形式
  - `[utf8_start, utf8_end)`：UTF-8 编码字节偏移区间，满足 `raw_text.encode("utf-8")[utf8_start:utf8_end].decode("utf-8") == raw_text[orig_start:orig_end]`

### 1.2 海区 ACL 与通告生效窗 (`sea_acl_pruner`)
- `InspectorContext`: `inspector_id`, `allowed_sea_zones`, `allowed_stations`, `clearance_tier`, `query_utc`
- 密级偏序：`PUBLIC_COASTAL (1) < REGIONAL_CREW (2) < SENIOR_INSPECTOR (3) < RESTRICTED_COMMAND (4)`
- 生效时间窗语义：所有 ISO-8601 时间（含 `+08:00` 与 `Z`）折算为 UTC 整数秒，严格遵循半开区间 `start_epoch <= query_epoch < end_epoch`。
- 同海区同信标类型活跃通告若满足 `max(s1, s2) < min(e1, e2)`，触发 `TIME_WINDOW_OVERLAP` 诊断。

### 1.3 规程修订链 (`navaid_rev_resolver`)
- 修订图边定义：`doc_id -> supersedes` 以及由 `superseded_by` 推导的替代有向边。
- 环路诊断：使用迭代式 Tarjan 强连通分量算法识别多节点环与自引用环，标记原因码 `REVISION_CYCLE_DETECTED` 并隔离环内节点及依赖环的下游节点。
- 屏蔽规则：任何 `REVOKED`、`SUPERSEDED` 或处于全局作废集合中的 `doc_id` 均从 `effective_doc_ids` 中剔除。

### 1.4 多轮追问的设备消歧与读数绑定 (`beacon_dialog_lexer` / `rag_pipeline`)
- 俗称歧义：`灯笼`、`灯器`（`ROTATING_OPTIC` 与 `SOLAR_LED_LANTERN`）、`信标`、`无线电信标`（`DGPS_BEACON` 与 `AIS_ATON`）、`应答器`（`RACON` 与 `AIS_ATON`）等俗称单独出现时不得直接召回。
- 读数名称歧义：`电压`、`频点`、`功率`、`周期` 可能指代不同指示量（如 `浮充电压` / `发射管阴极电压` / `蓄电池端电压`），未指明具体读数时不得直接出单。
- 免追问条件：同一会话前序轮次已唯一确定该设备族或读数，或授权且有效的候选条文中仅剩单一设备族可达时，可直接沿用，不再追问。
- 决策三态：`EMIT_CHECKLIST`（出单）、`ASK_CLARIFICATION`（追问，且不得同时输出任何核对句）、`REFUSE`（拒答）。仅提及灯塔等航标词但与检修无关的请求（如餐厅、收银、咖啡机、天气）必须拒答。
- 核对单比较方向核验：句中数值限值的比较方向（`不大于`/`不小于`、`≤`/`≥`、`小于`/`大于` 等）必须与所绑定条文一致；方向反转的句子判定为 `LIMIT_DIRECTION_INVERTED`，不得通过核验。条文中不存在的数值判定为 `UNSUPPORTED_NUMERIC_LIMIT`。

## 2. 数学公式与数值容限

### 2.1 多路融合 (`beacon_clause_fuser`)
- **BM25**：
  $$\text{BM25}(q, d) = \sum_{t \in q} \ln\left(\frac{N - \text{df}(t) + 0.5}{\text{df}(t) + 0.5} + 1\right) \cdot \frac{\text{tf}(t, d)(k_1 + 1)}{\text{tf}(t, d) + k_1\left(1 - b + b \cdot \frac{|d|}{\text{avgdl}}\right)}$$
  默认参数：$k_1 = 1.45, b = 0.72$。
- **尺度不变 RRF 融合**：
  $$\text{RRF}(d) = \frac{w_{\text{bm25}}}{k_{\text{rrf}} + \text{rank}_{\text{bm25}}(d)} + \frac{w_{\text{vec}}}{k_{\text{rrf}} + \text{rank}_{\text{cos}}(d)}$$
  默认参数：$k_{\text{rrf}} = 60.0, w_{\text{bm25}} = 0.58, w_{\text{vec}} = 0.42$。任意正倍数缩放 `bm25_scale_factor > 0` 或 `vector_scale_factor > 0` 不改变输出排序。
- **IPS 位置纠偏权重**：$\text{propensity}(r) = r^{-\gamma}$，$\text{weight}(r) = 1 / \text{propensity}(r)$，$\gamma = 0.68$。

### 2.2 域外拒答与稳定性 (`optic_ground_check`)
- **平移 LogSumExp 与温度缩放 Softmax**：
  $$\text{LSE}(x) = m + \ln\sum_i \exp(x_i - m), \quad m = \max_i x_i$$
  保证在 $\pm 500$ 量级极端 Logits 下无 `OverflowError` 或 `NaN`，与 60 位高精度参考实现绝对误差 $< 10^{-6}$。
- **Helmholtz 自由能**：
  $$F(z; T) = -T \cdot \text{LSE}\left(\frac{z}{T}\right)$$
  当 `domain_overlap < min_domain_overlap`、`F(z; T) > free_energy_max` 或 `max(p) < min_calibrated_prob` 时触发 `REFUSED_OOD`。

## 3. 事务与原因码表
| 原因码 | 触发模块 | 含义 |
|---|---|---|
| `STALE_EDITION_CONFLICT` | `marine_edition_vault` | 并发写入携带过期 `expected_version`，事务回滚拒绝 |
| `TIME_WINDOW_OVERLAP` | `sea_acl_pruner` | 同海区同设备类型活跃通告存在半开时间窗重叠 |
| `REVISION_CYCLE_DETECTED` | `navaid_rev_resolver` | 修订继承图存在环路或自引用 |
| `OOD_FREE_ENERGY_EXCEEDED` | `optic_ground_check` | Helmholtz 自由能超限触发域外拒答 |
| `OOD_LOW_DOMAIN_OVERLAP` | `optic_ground_check` | 航标领域词汇覆盖不足触发域外拒答 |
| `REVOKED_CITE_BLOCKED` | `optic_ground_check` | 拦截引用已作废航标通告的核对句 |
| `OOD_MAINTENANCE_UNRELATED` | `optic_ground_check` | 仅提及灯塔但话题与检修无关，触发拒答 |
| `LIMIT_DIRECTION_INVERTED` | `optic_ground_check` | 核对句数值限值比较方向与条文相反，不得通过核验 |
| `UNSUPPORTED_NUMERIC_LIMIT` | `optic_ground_check` | 核对句含条文未声明的数值限值，不得通过核验 |
| `AMBIGUOUS_DEVICE_NICKNAME` | `beacon_dialog_lexer` | 俗称可指代多个设备族，需追问澄清 |
| `AMBIGUOUS_READING_NAME` | `beacon_dialog_lexer` | 读数名称可指代多个指示量，需追问澄清 |
| `EMPTY_AUTHORIZED_POOL` | `beacon_clause_fuser` | 权限与时间窗裁剪后无可用条文 |
| `EMPTY_RETRIEVAL_SET` | `navaid_rag_eval` | 评测样本检索返回集为空 |
| `NO_RELEVANT_DOCS` | `navaid_rag_eval` | 评测样本标注相关文档集为空 |
| `NO_CLAIMS_GENERATED` | `navaid_rag_eval` | 评测样本未生成可核验核对句 |
