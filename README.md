# 缺陷分类器归一化校准（Flask + NumPy）

新相机上线前对缺陷分类器重做归一化校准的操作页。训练员在网页分批录入特征，
服务端只保留批统计量；候选均值/总体方差由当前各批合并计算，分类器支持同一向量
在现用与候选统计量下的对照试跑，试跑通过后才能发布，发布后推理整组切换。

## 启动

```bash
docker compose up --build
# 打开 http://localhost:8000
```

容器以 gunicorn 单 worker + 多线程运行（状态保存在进程内存，多 worker 会各自
持有状态，故固定 1 worker）。

本地无 Docker 时：

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python -m flask --app app.server run --port 8000
```

## 实现要点

- **只留批统计**：每批只保存 `n / mean / M2`（`app/stats.py`），原始特征行
  录入后即丢弃。单批用 Welford 在线算法，多批用 Chan 并行算法合并；
  合并结果与把各批原始行拼成整体后一次 `np.mean / np.var(ddof=0)` 的结果
  一致（自测以 `np.allclose` 核对，rtol 1e-10~1e-12）。方差为总体方差 M2/n。
- **批次可长可短、同号替换**：`POST /api/batches` 接收任意行数的二维数组，
  特征数固定 4；同 `batch_id` 重传直接替换旧批，并使旧试跑失效。
- **试跑与发布闸门**：`POST /api/trial` 用同一向量分别在现用、候选统计量下
  分类（标准化空间最近质心，`app/classifier.py`），并记录当前批次集合的
  内容指纹。批次任何增删改都会清空指纹；`POST /api/publish` 要求试跑指纹与
  当前集合一致，否则返回 409 且**现用统计量原样保留**。发布成功则 revision
  递增，`POST /api/infer` 整组使用新统计量。
- **内置分类器**：固定随机种子的 4 类高斯训练数据（intact/scratch/dent/
  discoloration），初始现用统计量在该训练集上一次计算得到（revision 0）。

## API

| 方法/路径 | 作用 |
| --- | --- |
| `GET /api/state` | 全量状态：批次、现用/候选统计、指纹、试跑有效性 |
| `POST /api/batches` | 录入或替换一批 `{batch_id, rows:[[4个特征], ...]}` |
| `DELETE /api/batches/<id>` | 删除批次（旧试跑同步作废） |
| `GET /api/candidate` | 当前合并候选 mean/variance 与指纹 |
| `POST /api/trial` | `{vector:[4个数]}` 现用 vs 候选对照试跑 |
| `POST /api/publish` | 发布候选；无批次/未试跑/试跑过期均 409 拒绝 |
| `POST /api/infer` | 用当前现用统计量对单向量推理 |

## 自测

```bash
.venv/bin/python -I tests/selftest.py
```

实测 39 项全部通过，覆盖：不等长批次（13/29/7/41 行）合并等价、单批退化、
同号替换后等价、HTTP 全流程（录入/错误输入拒绝/未试跑拒绝/旧试跑发布拒绝且
现用量不变/重新试跑后发布成功/推理使用新统计量并与独立复算一致）。

## 余项

- 状态为单进程内存态：重启即恢复内置基线，无持久化；横向扩容需换共享存储
  （如 Redis/数据库），当前 compose 固定单 worker 已保证语义正确。
- 本沙箱无 Docker 守护进程，compose 文件已做 YAML/字段校验，未实际构建镜像；
  gunicorn 启动命令已在宿主虚拟环境实测通过。
- 分类器为内置最近质心规则演示实现，未接入产线真实模型与鉴权。
