# MiniVectorDB

一个用 C++20 编写的轻量向量数据库，起源于 OceanBase 数据库大赛的 MiniVectorDB 项目。它在单机、单进程下运行，支持基础 SQL、精确 L2 TopK、事务和崩溃恢复。核心实现只使用 C++ 标准库、Linux 系统调用和按 CPU 能力启用的 SIMD 指令。

数据库通过标准输入和标准输出交换 JSON Lines。每行是一个请求或响应，进程就绪后主动发出 `{"type":"ready"}`。容器使用 `/data` 保存数据，诊断写入标准错误。

## 快速开始

需要能够运行 Linux/amd64 容器的 Docker。以下示例使用一个新建数据卷，先写入、回滚一次更新并执行 TopK 查询，再启动新容器检查数据是否保留。

```bash
git clone https://github.com/sunrain-h/minivectordb.git
cd minivectordb
docker build --platform linux/amd64 -t minivectordb .
docker volume create minivectordb-demo
docker run --rm -i -v minivectordb-demo:/data minivectordb < examples/quickstart.jsonl
docker run --rm -i -v minivectordb-demo:/data minivectordb < examples/reopen.jsonl
```

在 PowerShell 中，用下面两条命令替换 Bash 示例中的两个 `docker run` 调用。

```powershell
Get-Content examples/quickstart.jsonl | docker run --rm -i -v minivectordb-demo:/data minivectordb
Get-Content examples/reopen.jsonl | docker run --rm -i -v minivectordb-demo:/data minivectordb
```

两次运行都会返回主键 `1` 和 `3`，距离分别为 `1` 和 `2`。主键 `2` 虽然距查询向量更近，但它的类别不符合过滤条件。

```json
{"id":"top-k","ok":true,"columns":["id","distance"],"rows":[[1,1],[3,2]]}
```

在 Linux x86-64 上，也可以用 GCC 13 直接构建调试版本。Dockerfile 包含发布镜像采用的编译参数、内存预算和固定的基础镜像摘要。

```bash
g++ -O3 -DNDEBUG -std=c++20 main.cpp -o minivectordb
./minivectordb ./demo-data < examples/quickstart.jsonl
./minivectordb ./demo-data < examples/reopen.jsonl
```

## SQL 与请求协议

- 建表支持 `BIGINT` 主键、普通 `BIGINT` 列、`VARCHAR(n)` 和固定维度的 `VECTOR(d)`。
- 支持多行 `INSERT`、`SELECT`、`UPDATE`、`DELETE`、比较条件、`AND`、`ORDER BY` 和 `LIMIT`。
- 用 `L2_DISTANCE(embedding, '[0,0]')` 排序并加 `LIMIT` 取得 TopK。过滤先于排序，数学等距时按主键确定结果。
- `BEGIN`、`COMMIT` 和 `ROLLBACK` 管理显式事务。执行 `shutdown` 会回滚仍未提交的事务，然后退出。

每个 `execute` 请求携带 `id`、`op` 和 `sql`，可用 `search_mode` 显式选择 `exact`。响应回传相同类型和值的 `id`，并以布尔值 `ok` 表示执行状态。查询结果包含 `columns` 和 `rows`，失败响应包含 `error.code` 和 `error.message`。

## 实现结构

| 模块 | 职责 |
| --- | --- |
| `main.cpp`、`sql.hpp` | SQL 解析、执行、事务控制和重放 |
| `log.hpp`、`row_index.hpp` | 追加式日志、文件映射以及主键到行偏移的目录 |
| `distance.hpp`、`quantized_cache.hpp`、`ball_index.hpp` | 精确距离比较、保守量化筛选和球形分区 |
| `compact_vector.hpp`、`column_for.hpp` | 无损向量编码，以及按批次选择的列式位打包 |
| `protocol.hpp`、`stdin_fd.hpp` | JSON Lines 协议、输入分帧和响应输出 |

查询根据数据规模、维度、过滤条件和内存预算选择筛选路径。量化或分区只用于排除能够证明进不了 TopK 的候选，剩余向量用原始值比较。浮点误差范围重叠时使用精确平方距离比较。列式编码启用前会估算整批开销，解码按位恢复原始 float32。

自动提交在日志持久化后应答。显式事务的日志包含待提交帧和提交标记，重启只重放完整提交。MiniVectorDB 面向学习与实验，支持单个客户端和最多一个显式事务，SQL 覆盖上述子集。数据日志随写入增长。
