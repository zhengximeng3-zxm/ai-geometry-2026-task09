# 只看几何的房间识别

AI + Geometry 2026 · 第 09 题。输入模型 C 的几何，输出物体实例、部件对应的三角面、门窗和画框的宿主墙、椅子所属房间及判断证据。

**直接看作品**：用浏览器打开 [离线三维查看器](results/room.html)，拖动旋转，选择物体或部件。右栏可以隔离物体和查看模型分数。另有 [60 秒带字幕演示](results/demo.mp4)、[标注模型](results/room-labeled.glb)、[逐面结果](results/result.json) 和 [逐场景对照实验](results/benchmark.json)。

## 在本机运行

进入本目录，在 PowerShell 执行。离线提交包已附 OpenShape 点编码器和预计算的 CLIP 类别向量。此机器当前 Python 3.10 环境已验证。新机器建议创建虚拟环境后安装 requirements.txt，运行模式只需 CPU。

```powershell
python fetch_weights.py
python recognize.py "$env:USERPROFILE/Downloads/AI-Geometry-Models.zip" --out results
python evaluate.py "$env:USERPROFILE/Downloads/AI-Geometry-Models.zip"
```

评委可直接复用仓库内标注模型的几何做冒烟测试，运行 `python recognize.py results/room-labeled.glb --out local/smoke`。程序重新打平三角面并丢弃标注，已验证可恢复八个实例。完整评测仍使用主办方原始包。本地离线包另含 input/AI-Geometry-Models.zip，可用该相对路径替换命令中的下载目录。

仅克隆源代码时，第一条命令会下载约 101 MB 的权重并验证 SHA-256。需要直连镜像时可使用 `python fetch_weights.py --direct --endpoint https://hf-mirror.com`。无网络时将随提交包提供的 local/model.pt 放在同一位置即可。源码内的 text_b32.npy 为 12 个类别的文本特征，其词表与顺序在 encoder.py 中。

recognize.py 可直接接受官方 ZIP、单独 GLB、与 bin 同目录的 glTF 或匿名三角面 NPZ。NPZ 的 triangles 形状为 (N,3,3)，坐标单位米、Y 向上。官方 glTF 和 GLB 实测几何一致。当前读取器支持这批模型所用的单缓冲、三角面、静态几何格式。保留原始输入。加 --baseline 可运行尺寸规则版本，evaluate.py 还比较自适应几何规则。

## 实现与实际工作分配

1. **读取和匿名化**。geometry.py 仅使用几何缓冲及应用坐标变换所必需的节点信息。输入识别器前将全部实体打平为三角面。识别器无法访问对象名、材质、语义类别、源对象边界、父子身份或自定义属性。房间用水平地板候选及空间范围定位。原始包 A、B 对象不参与最终判定。
2. **恢复区域**。按几何顶点位置和共享边建立连通关系，从地板水平边确定房间局部轴。区域重新分配中性编号。物体最终采用原场景坐标输出。JSON 中 faces 是打平输入后的零基三角面位置，便于回查，识别时不将其数值作为特征。
3. **墙、门和附件**。提取落地大平面和竖直薄壁。门扇通过高度、落地位置和跨度生成候选，通过几何接近程度归入宿主墙。侧框、顶框和把手按实际尺寸与邻接归组。门扇也运行形状编码，用于展示可审查的语义证据。
4. **窗与画框**。沿候选宿主墙的法线，仅向墙体发射 5×5 条射线。测试网格覆盖框中心区域。命中不超过 2 条判为贯通开口，至少 23 条判为实墙，其余输出未知。用几何嵌套关系标出外框、窗面板或内嵌画芯。“窗面板”描述几何角色，材料成分无法由此推断。原始窗的单框形状分数最高项是画框，墙体证据纠正了这一歧义。
5. **OpenShape 实际决策**。对剩余相邻壳体生成整体候选，按三角面面积采样 10,000 点，质心居中、缩放至单位球，所有颜色通道填固定 0.4。加载 OpenShape B/32 官方权重，输出与 12 个 CLIP 类别向量的余弦相似度。目标椅子须位于房间地板范围内、接触地面、类别首选为 chair，并与第二名相差超过 0.004。否则标为未知，保留分数和原因。关闭模型后，这一步由几何规则代替。当前阈值是工程选择，尚未做概率校准。
6. **部件与导出**。用水平面的面积及高度估计座面，将支撑区域按连通性拆分，并给上方靠背区域分配面。官方椅子输出座面、上部靠背和四个支撑。GLB 用类色材质高亮，在节点或 primitive 中记录关联信息。细分到椅子支撑的面索引在 JSON 和查看器中可选。
7. **对照和演示**。evaluate.py 使用同一候选生成器、几何核验器和真值比较三个方法。标注只在评估脚本中读取。make_demo.py 实际打开离线查看器、选物体和部件，录制字幕视频。识别器不使用录屏或标注作为输入。

## OpenShape 复现范围

复现官方 OpenShape PointBERT ViT-B/32 的预训练推理。encoder.py 针对单场景小批量 CPU 实现了 NumPy 最远点采样、邻域分组和 PyTorch 编码，保留 64 个中心、0.4 邻域半径、256 近邻上限和 12 层 Transformer。固定 FPS 起点以便重算。模型权重未微调。实验未重跑论文训练或 Objaverse-LVIS 基准。

本机还运行了官方 openshape.B32 和真实 DGL 运算。三份输入取自椅子、画框、窗框。使用相同输入、权重、类别向量及 FPS 起点时，12 个类别的余弦分数最大绝对差低于 5×10⁻⁷。上游默认采样起点另行测试，三例首选类别均与本机版本一致。[完整对比记录](results/upstream-parity.json)

- [OpenShape 论文](https://proceedings.neurips.cc/paper_files/paper/2023/file/8c7304e77c832ddc70075dfee081ca6c-Paper-Conference.pdf) 和 [官方研究代码](https://github.com/kangtengjia/OpenShape)
- [官方推理库，固定提交 70dbc29](https://huggingface.co/OpenShape/openshape-demo-support/tree/70dbc29fa30520cb78b4982de671f90600c08685)，[点编码器权重](https://huggingface.co/OpenShape/openshape-pointbert-vitb32-rgb/tree/47e04daac585b2ce1cbbc72a42c0bf11971acddd)，[官方 Demo 源码](https://huggingface.co/spaces/OpenShape/openshape-demo/tree/main)
- [匹配的 CLIP 文本编码器](https://huggingface.co/openai/clip-vit-base-patch32)。若需重新生成文本向量，将其 config.json、merges.txt、vocab.json、pytorch_model.bin 放入 local，安装 transformers（实测 5.20.2），运行 python make_text.py。
- 如需重跑官方对照，将官方推理库以上述提交克隆到 local/upstream-verification，在独立环境安装 dgl==1.1.2、torch-redstone==0.0.6、einops、huggingface_hub，运行 python verify_openshape.py <官方ZIP>。本机实测 Windows、Python 3.10、PyTorch 2.7.1 的 CPU 路径。仅固定采样起点的对照向 DGL 显式指定 start_idx=0。

## 比赛结果

原始房间有 924 个三角面，恢复为 14 个区域、8 个实例。每个输入房间面只归属一个实例，回读导出的 GLB，顶点坐标与相应输入面最大绝对差为 0 m。原始门归属 I002、窗归属 I003、画框归属 I004，椅子归属 room-1。编号是本次局部编号。

| 方法 | 判对实例 / 期望实例 | 正确宿主墙关系 |
|---|---:|---:|
| 尺寸、座面和高度带规则 | 195 / 200 | 75 / 75 |
| 改用支撑数量和上部区域的自适应规则 | 196 / 200 | 75 / 75 |
| OpenShape 加几何核验 | 200 / 200 | 75 / 75 |

“判对”要求类别正确、预测实例与参考实例的表面积 IoU ≥ 0.5，并且一对一匹配。每场景还记录预测数量、表面积分类正确率、椅子房间关系、家具判别和耗时。对照包含 25 个场景，每个含八个实例，非目标家具的预期输出为未知。第一个场景为官方输入。其余包含修改尺寸、位姿、窗宽、家具位置、打乱面序、改变原点、程序生成新椅型或干扰物，以及从零生成的两间矩形房间。对最后两间独立房间，门在另一侧，窗偏离后墙中心，房间尺寸及门角不同。所有方法使用同一组输入。

主要差异集中在家具。尺寸规则漏检两种椅高，误收三种非椅子。更强的支撑规则仍误收置物架，且在三个含单柱椅的场景漏检。这三个场景复用同一椅子生成方法。原始房间三者都判对八个实例。增加 AI 提升了本组变体的家具判别，代价是 CPU 推理较慢。测试设计和规则由同一项目作者制定，并非独立盲测；多个场景共享几何，不应从 200 个实例推断在新建筑上的准确率。

## 限制和复现材料

- 支持单层水平地板、近矩形围合和竖直墙体，Y 轴向上。倾斜地板、多房间相接、门紧靠墙角、严重破面或两张桌椅相互接触时，房间筛选、宿主配对及组合可能失败。glTF 房间整体偏航可变，任意翻滚不在本轮验证范围。
- 面片连通和相邻壳体分组支持对象拆分或合并后的匿名面流，无法保证恢复经布尔融合后已消失的内部界面。椅子部件是几何分区，尚无独立逐面部件标注验证。窗洞判断是有限采样，几何缺失、壁龛、遮挡和复杂窗格可能引入错误。
- 本次基准中的未知主要是明确的非目标家具。相同几何对应不同真实用途、同类实例拥挤、扫描噪声等情形尚未充分测试。
- 视频与查看器在本机 Edge 验证。重新录制需要 Pillow、Playwright、本机 Edge、ffmpeg 和中文字体，执行 python make_demo.py <官方ZIP>。核心识别不依赖浏览器、FFmpeg 或外部 AI 服务。

