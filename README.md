# 第 09 题 · 仅凭几何识别房间中的物体

输入是一堆没有名称和分组的三角面。程序从中找出地板、墙、门、窗、画框和椅子，把部件指回原始面，并给出门窗与画框的宿主墙、椅子所在的房间。官方房间的 **924 个面恢复为 14 个几何区域、8 个物体实例**。窗和画框的外框相似，窗后 25 条射线全部穿过墙洞，画框后 25 条全部命中墙体。所有结果保留在输入位置。

[65 秒演示视频](results/demo.mp4) · [完整技术与实验报告](REPORT.md) · [官方房间查看器](results/room.html) · [相距 2 厘米的两把椅子](results/crowded/room.html) · [标注 GLB](results/room-labeled.glb) · [逐面 JSON](results/result.json)

下载 HTML 后在浏览器本地打开即可。点选门查看附件和宿主，选择椅子可单独显示支撑。双椅示例的右栏列出拆开、合并两种解释及实际模型分数。

## 方法与贡献

1. **从面恢复结构。** 读取器把各局部坐标变换到世界坐标，随后拼成一个 `N × 3 × 3` 坐标数组。识别入口只收这个数组及运行配置。按共享边重建连通壳体，从地板确定局部坐标，按尺寸比例和空间邻接恢复墙、门及附件。窗和画框再用宿主墙射线核验。输出编号由程序重新生成。
2. **让 AI 做出影响结果的判断。** 将候选表面按面积采样成 10,000 个点，送入预训练 OpenShape 点编码器，与 12 个固定文本向量比较。椅子需要满足落地、位于地板范围、形状首选为椅子且分差达标。置物架等证据不足的候选可输出未知。模型的颜色输入是常数。类别词只定义输出选项，对所有输入相同。
3. **让模型比较实例边界。** 原版本用一个距离阈值合并邻近壳体，会把近距离双椅认成一件，也会丢掉略微分离的椅背。新版本对同一邻域提出多个划分，以支撑和水平面几何筛选，再选各组中最弱椅子分差最高的划分。一个候选的模型分数在当前场景内只计算一次。方案、分差和最终选择可在输出中复查。
4. **校验输入约束。** 识别过程只能看到形状和位置。实现和测试覆盖了删除原有分组、注入误导名称／类别／材质／自定义宿主，以及打乱面序并重建虚假父子关系。三组等几何输入均恢复了相同的实例、部件面集与宿主。[输入约束测试](test_geometry_only.py) · [逐项结果](results/geometry-only.json)

## 测试结果怎么读

| 评委关心的问题 | 对照 | 本机结果 |
|---|---|---|
| 换椅型和干扰家具后，AI 是否改善识别？ | 25 个场景，同一套实例匹配和宿主指标 | 尺寸规则 **195/200**，支撑规则 **196/200**，混合方法 **200/200**。三个方法的宿主墙关系均为 **75/75**。 |
| 固定家具边界后，分类还有提升吗？ | 对相同的 17 个椅子、8 个非椅候选逐件比标签 | 尺寸规则 **20/25**，支撑规则 **21/25**，OpenShape＋几何核验 **25/25**。 |
| 换壳体间距后，能否恢复每把椅子的全部面？ | 16 个专门测试分合的场景，三个方法均用相同 OpenShape 做最终分类 | 旧距离分组 **7/16**，几何选择划分 **13/16**，模型选择划分 **13/16**。拆合候选确有收益，当前样本中两种选择方式打平。 |
| 混排椅子和其它家具后，AI 选边界更准确吗？ | 12 个场景，忽略类别，逐面比对两件家具的实例边界 | 旧距离分组 **6/12**，几何选择 **8/12**，模型选择 **6/12**。当前模型要求每组都像椅子，会否决一些正确拆分。 |
| 加入大房间、独立高柜和整体倾斜后呢？ | 全部 32 个压力场景，异常计失败；要求实例数、全部实例匹配、三条宿主墙关系同时正确 | 旧分组 **17/32**，新几何划分 **23/32**，完整方法 **23/32**。12 厘米悬离椅背、双模块落地椅、部分大房间、独立高柜和整体倾斜仍会失败。 |

25 场景是本项目构造的基准，含主办方原始模型。32 场景是围绕已观察到的问题设计的压力测试，16 个拆合样例属于这 32 个。混排另设 12 例。多组测试复用房间或椅型。详细报告列出了测试范围、失败样例和逐案解释。[25 场景原始记录](results/benchmark.json) · [32 场景原始记录](results/stress-results.json) · [固定面集分类、混排和缺面扰动试验](results/audit-experiments.json)

## 复现

在仓库根目录执行以下 PowerShell 命令。已验证 Windows、Python 3.10、PyTorch 2.7.1，推理使用 CPU。核心程序只需 `requirements.txt` 中的依赖。克隆仓库后首次运行下载约 101 MB 的固定版本权重并校验 SHA-256。本地离线交付包已含权重、文本向量与官方输入，已有上述 Python 依赖时可断网运行。

```powershell
python -m pip install -r requirements.txt
python fetch_weights.py
$package = "$env:USERPROFILE/Downloads/AI-Geometry-Models.zip"
python recognize.py $package --out results
python evaluate.py $package
python stress_test.py --package $package
python test_geometry_only.py $package
python audit_experiments.py $package
```

- 离线包中可将 `$package` 改为 `"input/AI-Geometry-Models.zip"`。仅有代码仓库时，可先运行 `python recognize.py results/room-labeled.glb --out local/smoke`，读取器会丢弃已有标签再识别。镜像下载方式为 `python fetch_weights.py --direct --endpoint https://hf-mirror.com`。
- 正常入口支持官方 ZIP、静态单缓冲 GLB、glTF 搭配同目录的二进制缓冲，以及只含 `triangles` 的 NPZ。坐标单位米，Y 向上。`--baseline` 运行尺寸规则版本。`evaluate.py`、`stress_test.py` 使用官方 ZIP 构造带真值的测例。
- `results/result.json` 中 `regions[].faces` 是输入打平后的零基面序号，`part_regions` 记录椅子细分面，`host` 给出宿主。`evidence` 包含射线计数、形状分数或候选划分。GLB 用颜色展示识别结果，HTML 可离线旋转、隔离和检查物体。
- 重新录制视频需额外安装 Pillow、Playwright、本机 Edge、FFmpeg 和中文字体。先执行上面的评测生成双椅场景，再运行 `python make_demo.py $package`。

## 对应实现与开放资料

| 要核查的环节 | 入口 |
|---|---|
| 读取坐标、重建壳体、地板坐标系、射线与三角形求交 | [geometry.py](geometry.py) |
| 点采样、邻域分组、OpenShape Transformer 推理 | [encoder.py](encoder.py) |
| 邻域拆合、候选几何检查、分差评分和选择 | [grouping.py](grouping.py) |
| 实例识别、部件划分、宿主与逐面输出 | [recognize.py](recognize.py) · [viewer.py](viewer.py) |
| 测例、匹配与消融 | [evaluate.py](evaluate.py) · [rooms.py](rooms.py) · [stress_test.py](stress_test.py) · [audit_experiments.py](audit_experiments.py) |

使用了 **OpenShape: Scaling Up 3D Shape Representation Towards Open-World Understanding** 的官方 B/32 预训练权重，复现范围为点编码器推理。三份几何输入在同一起始采样点下与上游比较，12 类余弦分数最大绝对差为 **4.74 × 10⁻⁷ 以内**。权重版本、官方 Demo、第二篇相关论文及其与本题的区别见报告。[OpenShape 论文与项目](https://colin97.github.io/OpenShape/) · [上游比对记录](results/upstream-parity.json) · [技术报告](REPORT.md)
