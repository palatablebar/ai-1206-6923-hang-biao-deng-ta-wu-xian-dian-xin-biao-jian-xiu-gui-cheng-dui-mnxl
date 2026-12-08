> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# lighthouse_ops_rag

航标灯塔无线电信标检修规程对话检索与海区权限失效引擎（Python 3.11 纯标准库实现）。

## 核心能力

- **多轮检修对话解析 (`beacon_dialog_lexer`)**：指代消解（`它`、`该信标`、`这座灯塔` 等）、零宽字符剔除、全半角 NFKC 归一，以及原字符串 `[start, end)` 与 UTF-8 字节偏移精确映射；多轮追问中俗称/读数多义时给出 `AMBIGUOUS_DEVICE_NICKNAME` / `AMBIGUOUS_READING_NAME` 诊断，由流水线判定出单还是追问。
- **海区 ACL 前置裁剪 (`sea_acl_pruner`)**：严格在召回之前按海区、航标站与密级完成权限裁剪，结合 UTC `[start, end)` 半开航标通告生效窗校验与配置哈希缓存失效。
- **规程修订链消环与废止屏蔽 (`navaid_rev_resolver`)**：基于 Tarjan 强连通分量检测修订继承链环路与自引用，强制屏蔽已废止与被替代条文。
- **多路融合检索 (`beacon_clause_fuser`)**：词法 BM25 与无线电信标工况向量余弦经尺度不变 Reciprocal Rank Fusion (RRF) 融合，并支持 IPS 位置去偏权重。
- **逐句溯源核验与域外拒答 (`optic_ground_check`)**：逐句绑定有效条文证据锚点，结合温度缩放校准与 Helmholtz 自由能检测拒绝域外提问并阻断作废引用；校验数值限值比较方向（反转即 `LIMIT_DIRECTION_INVERTED` 不通过），并对仅提及灯塔却与检修无关的请求拒答。
- **版本仓库与广播失效 (`marine_edition_vault`)**：基于 SQLite WAL `BEGIN IMMEDIATE` 乐观锁实现规程发版、通告作废与版本回切，并通过 `config_hash` 广播失效下游缓存。
- **防篡改核对单台账 (`beacon_cite_ledger`)**：SHA-256 哈希链审计台账与同目录 `os.replace` 原子 JSON 快照导出；并发记账与导出共用同一 WAL 读快照，回执与归档对应同一批记录。
- **检索与安全评测探针 (`navaid_rag_eval`)**：计算 Recall@K、MRR、证据绑定率、越权零泄漏率与作废引用率，内置空检索集与零相关文档防除零保护。

## 快速运行

```bash
# 运行全套单元测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 运行标准检修演示与脏数据退化演练
PYTHONPATH=src python3 -m lighthouse_ops_rag.cli demo
PYTHONPATH=src python3 -m lighthouse_ops_rag.cli degraded

# 启动 HTTP API 服务 (默认端口 8000，Compose 映射 19423:8000)
PYTHONPATH=src python3 -m lighthouse_ops_rag.cli serve --host 0.0.0.0 --port 8000
```

## API 路由清单

- `GET /healthz`：服务健康检查与当前激活规程版本
- `GET /routes`：全部可用接口清单
- `POST /api/dialog/parse`：多轮对话清洗、指代消解与字符/UTF-8 偏移映射
- `POST /api/acl/prune`：海区 ACL 与半开 UTC 生效窗前置裁剪
- `POST /api/revisions/resolve`：规程修订链 Tarjan SCC 消环与作废屏蔽
- `POST /api/rag/retrieve`：BM25 + 工况余弦 RRF 多路融合召回
- `POST /api/rag/ground`：逐句证据绑定核验与 Helmholtz 自由能域外拒答
- `POST /api/rag/query`：完整多轮航标检修核对单生成与台账入账
- `POST /api/editions/publish`：乐观锁发布新规程版本并广播失效下游缓存
- `POST /api/editions/revoke`：作废指定航标通告并触发缓存失效
- `POST /api/editions/rollback`：回切至指定历史规程版本
- `GET /api/ledger/entries`：查询 SHA-256 哈希链核对单台账
- `POST /api/ledger/export`：原子导出台账 JSON 快照
- `POST /api/eval/run`：运行 Recall@K / Grounding / 零越权泄漏离线评测
