> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# Clinical RAG Guard (`clinical_rag_guard`)

面向医院临床诊疗指南多轮对话检索的纯后端检索与权限-版本治理引擎（Python 3.11 纯标准库、SQLite WAL 持久化、CLI + `ThreadingHTTPServer` HTTP API）。

核心输入为医生多轮诊疗追问、临床指南多版本修订本以及科室/职称/密级访问控制（ACL）策略；核心产物为**权限前置过滤、零引用废止指南、带逐句原文字符偏移引用与可追溯摘要链的问答证据单**。

## 架构与模块边界

项目下设 7 个物理隔离的领域子包，严格满足有向无环依赖（DAG），跨模块仅通过公开契约（`contracts.py` / `service.py` / `__init__.py`）交互：

1. `guideline_clause_splitter`（M1）：中英混排、全角剂量单位、组合变音符与医学缩写的原文字符级 `[start, end)` Offset 保形切分。
2. `dialogue_coref_resolver`（M2）：医生多轮追问的药物/病症指代消解、省略继承与受控医学术语扩展。
3. `dept_acl_prefilter`（M3）：基于 SQLite WAL 的科室/职称/密级 ACL 规则持久化、检索前硬裁剪与确定性优先级裁决（同优先级拒绝优先于放行）。
4. `clinical_hybrid_search`（M4）：仅在有效且授权池内执行的 BM25 + 稠密语义 RRF 秩融合、IPS 曝光偏置纠偏、LogSumExp 稳定相关性归一化与上游摘要联动缓存失效。
5. `edition_revocation_hub`（M5）：基于 SQLite WAL 的临床指南半开生效窗 `[effective_from, effective_until)` 管理、重叠版本隔离、乐观锁版本切换与复合缓存失效键生成。
6. `evidence_cross_reranker`（M6）：跨段落证据精排、温度缩放校准（ECE 降低）、OOD 分布外拒识与逐句原文引用核验。
7. `clinical_rag_ledger`（M7）：跨模块权限拦截与废止剔除审计、零泄露不变量断言、SQLite WAL 证据单落盘与原子 JSON 导出。
8. `abstain_threshold_hub`（M8）：医生采纳/驳回复核的幂等摄入、班次批次累积、Beta-二项分层收缩的科室拒答门限校准、单活动门槛版本发布与晚到撤销隔离；每张问答回执绑定实际使用的门槛版本，台账导出附带本次发布依据。

## 快速运行

### 1. 运行完整单元测试与端到端测试

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

### 2. CLI 命令

```bash
# 运行标准多轮临床诊疗对话演示（心内科/内分泌科/肿瘤科）
PYTHONPATH=src python3 -m clinical_rag_guard.cli demo

# 运行退化与安全边界验证（越权访问、废止旧版诱导、OOD拒答、Unicode偏移、极端Logits、100x缩放、重叠版本、乐观锁、热废止缓存失效）
PYTHONPATH=src python3 -m clinical_rag_guard.cli degraded

# 执行单次医生追问并返回可溯源问答证据单
PYTHONPATH=src python3 -m clinical_rag_guard.cli ask \
  --department CARDIOLOGY \
  --rank ATTENDING \
  --query "非瓣膜性房颤患者CrCl 38 mL/min时利伐沙班怎么减量？"

# 通过乐观锁废止指定指南版本
PYTHONPATH=src python3 -m clinical_rag_guard.cli --db ./clinical_rag.sqlite3 revoke \
  --edition-id GL-CARD-AF-2025-V2 \
  --expected-version 1 \
  --reason "药监安全更新废止旧版"

# 查看并原子导出问答证据单台账（含 threshold_governance 发布依据与逐回执门槛绑定）
PYTHONPATH=src python3 -m clinical_rag_guard.cli --db ./clinical_rag.sqlite3 ledger \
  --export-json ./exports/clinical_rag_ledger.json

# 回传医生对某张回执的采纳/驳回结论（review_id 为幂等键，重传不重复计数，按班次累积）
PYTHONPATH=src python3 -m clinical_rag_guard.cli --db ./clinical_rag.sqlite3 review \
  --review-id REV-20261205-001 --receipt-id RCP-xxxx --decision REJECT \
  --shift-id SHIFT-2026-12-05-NIGHT --reject-reason "漏检老年低体重减量条件"

# 晚到撤销一条复核（仅未封存批次会被修正；已发布门槛与既有回执不改写）
PYTHONPATH=src python3 -m clinical_rag_guard.cli --db ./clinical_rag.sqlite3 review-revoke \
  --review-id REV-20261205-001 --reason "医生撤回复核单"

# 封存班次批次并发布下一版拒答门槛（不满足全院样本/驳回门限时阻断，现行版本继续生效）
PYTHONPATH=src python3 -m clinical_rag_guard.cli --db ./clinical_rag.sqlite3 threshold-publish \
  --shift-id SHIFT-2026-12-05-NIGHT

# 查看当前唯一活动门槛版本、分组层级与复核计数
PYTHONPATH=src python3 -m clinical_rag_guard.cli --db ./clinical_rag.sqlite3 threshold-status
```

### 3. 启动 HTTP API 服务

```bash
PYTHONPATH=src CLINICAL_RAG_HOST=0.0.0.0 CLINICAL_RAG_PORT=8000 python3 -m clinical_rag_guard.api
```

Docker Compose 一键部署（容器端口 `8000`，宿主机映射端口 `18218`）：

```bash
docker compose up --build -d
curl http://127.0.0.1:18218/healthz
curl http://127.0.0.1:18218/routes
```

M8 门槛治理 HTTP 端点（与 CLI 等价，均在同一 SQLite WAL 上事务化执行）：

| 端点 | 作用 |
| --- | --- |
| `POST /api/threshold/reviews` | 幂等摄入医生 `ACCEPT/REJECT` 复核，自动归入班次开放批次 |
| `POST /api/threshold/reviews/revoke` | 晚到撤销复核；封存批次只留审计，不回写已发布版本 |
| `POST /api/threshold/publish` | 封存班次批次并发布唯一活动门槛版本（门限不满足返回 409 阻断） |
| `GET /api/threshold/active?department=` | 查看活动版本及某科室生效门限绑定 |
| `GET /api/threshold/batches` / `GET /api/threshold/versions` | 批次发布决定/分组依据与全部不可变版本 |

校准分组与发布条件由系统自动裁定（见 `docs/SPEC.md` 2.6）：样本不足科室回退全院池化，充足且有驳回信号的科室保留本地信号并做 Beta-二项收缩；单班门限移动受 `max_shift_delta` 与上下界护栏约束。示例反馈数据见 `sample_data/doctor_shift_review_feedback.json`。

## 规格与深度文档

- 数据契约、数学公式与原因码清单见 [docs/SPEC.md](docs/SPEC.md)
- `docs/ARCHITECTURE.md`：子系统边界、关键工程约束与回归测试索引。
