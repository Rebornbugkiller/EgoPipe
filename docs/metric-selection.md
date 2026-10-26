# 按数值条件选数据

这个功能只回答“哪些数据满足你写的条件”。它不打质量等级，不默认屏蔽标注，不启动标注或训练。

在原工作台打开“条件选数”，或访问 `/metrics`。启动服务时配置 raw/post 结果根目录；没有配置的一类不能用于联合查询。批次必须是新版 raw 数值结果或 `ego.hand_qc.v4`。

## 写条件

先固定 raw/post 批次，选择视频、帧或连续区间，再添加 AND 条件。没有条件时保留记录，不暗中排除 `inferred`。

- `stage`：`raw` 或 `post`。
- `level`：`video` 汇总或 `frame`。视频汇总明确 `aggregate`，如 mean/max/p95/count。
- `metric`：从目录选；post 可指定 `side`、`elements`（关节/骨段编号）。多个元素明确 `reducer: any|all`。
- `op`：lt/lte/gt/gte/eq/ne/between/is_missing。范围含边界。数值缺测不匹配；要查缺测就显式选 is_missing。
- 单位和尺度可额外限定。同一米制/相对单位不能混比，尺度身份不明不能合并统计成同一量纲。

用户输入的数值不是平台推荐阈值。原始抽样值只在实际采样帧上有效，不插值、不向后填充。画面指标、模型分数和几何残差都不等于正确概率。

## API

| 请求 | 用途 |
| --- | --- |
| `GET /api/metrics/catalog` | 批次、指标、单位、元素与CSRF令牌 |
| `POST /api/metrics/selections` | 提交条件，返回固定编号和后台任务 |
| `GET /api/metrics/selections/{id}` | 状态和固定输入/条件 |
| `GET /api/metrics/selections/{id}/rows?kind=frames&offset=0&limit=200` | 分页；kind为videos/frames/intervals |
| `GET /api/metrics/selections/{id}/export?kind=manifest` | 导出；kind为manifest/videos/frames/intervals/details/csv |

POST使用 `Content-Type: application/json`、`X-Metrics-CSRF`。只接受本机同源请求；请求不接受任意文件路径或SQL。

```json
{"post_run_id":"example-v4","target":"frame","details_scope":"all","conditions":[{"stage":"post","level":"frame","metric":"bone_length","side":"left","elements":[8],"reducer":"all","op":"is_missing"}]}
```

示例仅演示查询缺测，批次编号应从目录取得。`details_scope: conditions`导出本次条件涉及的元素，`all`导出选中帧的raw画面与当前exported标注全部指标。原始手姿对照几何值通过条件的`variant: raw`与`details_scope: conditions`导出。纯视频汇总不展开整视频逐帧明细，视频统计保存在videos的summaries中。

## 来源、连续范围与导出

联合查询按 `import_id + video_id + 整原片SHA-256` 对齐；帧还核对源帧号与PTS。裁片SHA与抽帧指纹不能替代整原片摘要。来源不匹配拒绝联合。

连续区间只合并源帧连续、同坐标段、同对象且无PTS缺口的命中；未观察、计算失败和缺口位置断开。区间保留原始左闭右开范围，不剪原片。

结果在后台完成后才提供分页及下载。manifest绑定输入批次/分片摘要、标注摘要、指标定义、查询和结果数；原片与原标注不变。服务中断的任务标为中断，不把未完成数据当成空结果。

选中数量与时长只表示命中条件，不代表标注准确率或真正进入训练损失的监督量。旧结果或旧链接已清理时明确报错，不切到另一个批次。
