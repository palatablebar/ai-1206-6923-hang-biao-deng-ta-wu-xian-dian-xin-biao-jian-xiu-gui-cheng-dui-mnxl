# 航标灯塔无线电信标检修规程对话检索与海区权限失效系统 设计文档

## 1. 项目定位与核心目标
- 应用领域：AI/ML - 搜索与推荐（海事航标规程对话检索与权限失效控制）
- 工程定位：基于 Python 3.11 纯标准库构建多轮检修对话解析、海区 ACL 前置裁剪、修订链消环、BM25 与工况余弦 RRF 融合、逐句溯源核验及 SQLite WAL 版本失效传播引擎。
- 目标场景：海事航标检修员在海上或台站现场发起多轮灯塔与无线电信标检修追问，系统结合海区与台站权限、航标通告半开有效时间窗和最新有效规程版本，生成零越权泄漏、零作废引用的检修核对单并落盘 SHA-256 哈希链审计台账。

## 2. 系统模块划分与调用入口
| 子系统模块 | 核心职责 | 对外入口 | 核心实现 | 测试套件 |
|---|---|---|---|---|
| `beacon_dialog_lexer` | 多轮指代消解、零宽与全半角清洗、原串字符及 UTF-8 字节偏移映射 | `POST /api/dialog/parse` | `src/lighthouse_ops_rag/beacon_dialog_lexer/service.py` | `tests/test_beacon_dialog_lexer.py` |
| `sea_acl_pruner` | 检索前置海区/台站/密级 ACL 裁剪与严格半开 `[start, end)` 时间窗校验 | `POST /api/acl/prune` | `src/lighthouse_ops_rag/sea_acl_pruner/service.py` | `tests/test_sea_acl_pruner.py` |
| `navaid_rev_resolver` | 规程修订继承链 Tarjan 强连通分量消环与废止/替代通告强制屏蔽 | `POST /api/revisions/resolve` | `src/lighthouse_ops_rag/navaid_rev_resolver/service.py` | `tests/test_navaid_rev_resolver.py` |
| `beacon_clause_fuser` | 词法 BM25 与工况向量余弦经尺度不变 RRF 融合及 IPS 权重计算 | `POST /api/rag/retrieve` | `src/lighthouse_ops_rag/beacon_clause_fuser/service.py` | `tests/test_beacon_clause_fuser.py` |
| `optic_ground_check` | 逐句证据锚点绑定核验、作废引用阻断与 Helmholtz 自由能域外拒答 | `POST /api/rag/ground` | `src/lighthouse_ops_rag/optic_ground_check/service.py` | `tests/test_optic_ground_check.py` |
| `marine_edition_vault` | SQLite WAL 乐观锁发版/作废/回切与下游缓存 `config_hash` 广播失效 | `CLI publish` / `POST /api/editions/publish` | `src/lighthouse_ops_rag/marine_edition_vault/service.py` | `tests/test_marine_edition_vault.py` |
| `beacon_cite_ledger` | SHA-256 哈希链审计台账写入、全链完整性校验与 `os.replace` 原子导出 | `GET /api/ledger/entries` / `POST /api/ledger/export` | `src/lighthouse_ops_rag/beacon_cite_ledger/service.py` | `tests/test_beacon_cite_ledger.py` |
| `navaid_rag_eval` | Recall@K、MRR、证据绑定率、零泄漏率与空检索集防除零离线评测 | `CLI eval` / `POST /api/eval/run` | `src/lighthouse_ops_rag/navaid_rag_eval/service.py` | `tests/test_navaid_rag_eval.py` |

## 3. 关键边界条件与防错设计
| 边界场景 | 潜在风险 | 本项目设计策略 | 代码实现 | 验证测试 |
|---|---|---|---|---|
| 混排全角字符、零宽空格与四字节 Emoji 文本切片 | 归一后索引直接切原串导致字符偏移与 UTF-8 字节偏移错位 | 逐字符建立 `norm -> [orig_start, orig_end)` 与 UTF-8 累加字节偏移双射表 | `src/lighthouse_ops_rag/beacon_dialog_lexer/service.py` | `tests/test_beacon_dialog_lexer.py` |
| 航标通告混用 `+08:00` 与 `Z` 时区且首尾时间边界接续 | 闭区间判定导致接续通告同时生效或临界时刻重复命中 | 统一折算 UTC Epoch 并严格按 `[start, end)` 半开校验，同步扫描同域重叠区间 | `src/lighthouse_ops_rag/sea_acl_pruner/service.py` | `tests/test_sea_acl_pruner.py` |
| 规程修订链存在相互替代环路或自引用边 | 递归遍历修订链触发栈溢出或无限循环 | 使用迭代式 Tarjan SCC 检测自环与多节点环并隔离环内文档 | `src/lighthouse_ops_rag/navaid_rev_resolver/service.py` | `tests/test_navaid_rev_resolver.py` |
| 词法 BM25 与向量余弦原始分数量纲差异及单路缩放 | 原始分直接相加使高量纲通道垄断排序 | 采用仅依赖名次的 RRF 秩融合，确保单路任意正倍数缩放排序完全不变 | `src/lighthouse_ops_rag/beacon_clause_fuser/service.py` | `tests/test_beacon_clause_fuser.py` |
| 域外无关提问或平坦低证据 Logits 进入核对单生成 | 未校准概率盲目放行导致编造航标检修步骤 | 结合温度缩放平移 LogSumExp、Helmholtz 自由能门限与领域词重叠度联合拒答 | `src/lighthouse_ops_rag/optic_ground_check/service.py` | `tests/test_optic_ground_check.py` |
| 并发发版或作废通告时携带过期版本号 | 后提交请求静默覆盖最新规程或已作废通告重新生效 | 在 SQLite WAL `BEGIN IMMEDIATE` 事务内校验 `expected_version == active_version` 并广播失效下游三处缓存 | `src/lighthouse_ops_rag/marine_edition_vault/service.py` | `tests/test_marine_edition_vault.py` |
| 离线评测中出现空检索集、无相关文档或无断言生成 | 计算 Recall、Grounding 或 ECE 时发生 `ZeroDivisionError` | 显式区分空态状态码并返回有界结果与空态统计计数 | `src/lighthouse_ops_rag/navaid_rag_eval/service.py` | `tests/test_navaid_rag_eval.py` |
| 俗称（灯笼、信标）或读数简称（电压、频点）跨设备族可指代多义 | 直接召回把另一种设备的读数拼进核对单，召回失真 | 结合对话前序与授权有效候选池判定能否唯一绑定，否则输出追问而不出单 | `src/lighthouse_ops_rag/beacon_dialog_lexer/service.py` / `src/lighthouse_ops_rag/rag_pipeline.py` | `tests/test_beacon_dialog_lexer.py` / `tests/test_end_to_end.py` |
| 核对句把规程限值比较方向说反（不大于→不小于） | 检修员按错误方向整定，造成设备损坏或漏检 | 提取数值限值比较方向并与绑定条文逐一比对，不一致判 `LIMIT_DIRECTION_INVERTED` 阻断 | `src/lighthouse_ops_rag/optic_ground_check/service.py` | `tests/test_optic_ground_check.py` |
| 仅提及灯塔但与检修无关的提问（餐厅、咖啡机、天气） | 领域词重叠度被动拉高，误生成航标检修步骤 | 在领域重叠门限之外增加检修话题判定，命中 `OOD_MAINTENANCE_UNRELATED` 拒答 | `src/lighthouse_ops_rag/optic_ground_check/service.py` | `tests/test_optic_ground_check.py` |

## 4. 核心一致性与工程不变式
- **前置权限零泄漏不变式**：海区、台站与密级 ACL 裁剪以及半开 UTC `[start, end)` 时间窗过滤在任何检索打分前执行，未授权文档永不进入候选集。
- **版本单调与缓存广播一致性**：`marine_edition_vault` 每次提交发版、作废或回切均严格单调递增 `active_version`，生成确定性 `config_hash` 并同步失效 `sea_acl_pruner`、`navaid_rev_resolver` 与 `beacon_cite_ledger` 缓存。
- **台账防篡改与原子持久化**：所有核对单结果以 SHA-256 链式哈希写入 SQLite WAL 台账，快照导出通过同目录临时文件落盘加 `os.fsync` 与 `os.replace` 原子替换完成。并发记账与导出共用一次 WAL 读快照，导出回执的 `entry_count`/`head_hash` 与归档 JSON 的 `entries` 对应同一批记录。

## 5. 当前范围与运行边界
- 纯 Python 3.11 标准库实现，零第三方运行时包依赖，离线自足运行，兼容 `linux/arm64` 与 `linux/amd64` 容器环境。
- 已知非目标范围：不包含实时 AIS 射频硬件串口采集驱动或外部向量数据库集群连接器。
