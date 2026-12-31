# OCR Without Neural Nets

**797 行 Python 能挑战 Tesseract 吗？**

[在线体验](https://huggingface.co/spaces/Yesianrohn/ocr-without-neural-nets) · [35 项任务的比较](results/comparison.csv) · [English](README.md)

**2026 年 12 月 30 日** · [技术报告](https://arxiv.org/abs/2612.47867)已在 arXiv 发布。[Hugging Face Papers](https://huggingface.co/papers/2612.47867) · [BibTeX](#引用)

如果不用神经网络，OCR 能做到什么程度？我们用传统图像处理定位文字，用手工视觉特征和岭回归识别候选字形，再通过动态规划决定怎样切分和读取整行文字。

在 OpenOCRv2-Eval 的 35 项任务中，这套程序有 **16 项**得分高于 Tesseract。三个基准的综合分为 **20.63**，Tesseract 为 **23.50**。其中 ICDAR 2013 的得分为 33.07 对 11.90，英文整页识别为 37.04 对 65.88。

[![中英文混排示例及识别结果](docs/preview-zh.png)](https://huggingface.co/spaces/Yesianrohn/ocr-without-neural-nets)

[浏览器版本](https://huggingface.co/spaces/Yesianrohn/ocr-without-neural-nets/tree/main) 在 Web Worker 中使用 Pyodide 运行同一套 Python 源码。支持整图识别、文字检测和裁剪识别，可按相似度筛选结果并下载带框图片和 JSON 文件。图片在本机处理，无需上传。也可以使用下面的命令离线运行。

## 使用

进入 `ocr-without-neural-nets` 目录，运行以下命令。安装依赖后可先识别附带的中英文混排示例 demo.png。

```powershell
python -m pip install -r requirements.txt
python -X utf8 ocr.py demo.png --lang cn
python -X utf8 ocr.py page.jpg --lang en
python -X utf8 ocr.py word.png --lang en --line
```

```python
from ocr import OCR, read_image

engine = OCR()
for line in engine.read(read_image("demo.png"), language="cn"):
    print(line["box"], line["text"], line["similarity"])
```

`read_image` 按 EXIF 方向转正并读成二维 uint8 灰度图。`box` 是转正后图像中的半开区间 [x0, y0, x1, y1]。英文整图结果中 `words` 给出词框。汉字按行输出。`similarity` 用于比较候选，未经概率校准。`--line` 只用于已裁好的单词或单行。整图默认执行检测和识别，`--lang auto` 在汉字和拉丁字母之间尝试判断。已知语言时建议明确指定 `cn` 或 `en`。

## 实现

1. `detect.py` 用投影定位规则文档行。对于背景复杂的图片，提取局部亮暗对比，按连通域高度、间距与基线组行，抑制重叠框并按行排序。
2. `crop.py` 生成不同极性和阈值的候选前景，矫正倾斜。对横向投影重叠的字形，按连通域重新分离，或尝试剪切变换。
3. `glyph.py` 根据宽高比对单字做尺寸归一化，计算八方向梯度和前景密度。大字表用 8 × 8 的梯度网格和 12 × 12 的密度网格，共 656 维。小字表用 6 × 6 和 10 × 10，共 388 维。
4. `train.py` 只从字体渲染产生训练样本，加入缩放、倾斜、旋转、模糊和笔画粗细扰动。中英文共享正则化最小二乘求解器。大字表用线性岭回归选出 12 个候选，再按字形相似度和几何特征排序。小字表可以遍历全部模板，额外用径向基函数特征做岭回归。
5. `read.py` 在空白、笔画投影低谷等位置建立候选切分点，把可能的字符区间作为边。对边的视觉得分和切分代价求和，用动态规划确定整条路径。小字表利用词内字体和数字、大小写类别的一致性重排候选。没有专门针对某对易混字的转写替换表。
6. `ocr.py` 组合整图和裁剪图流程，处理方向、版面与坐标映射，在原始灰度图上复查较弱的候选。

核心包括空行、注释和命令行共 797 个物理行，其中训练文件以外的五个文件共 683 行。独立的 `benchmark.py` 另计 228 行，用于处理公开输入、问题、坐标及输出格式。运行时也会从 train.py 读取扩展字符集定义。

没有神经网络、外部词典、词频、语言模型或第三方 OCR 服务。系统依赖拟合的数值系数和字形模板。三份索引合计使用 269,624 个合成训练样本，其中 han 为 123,804，latin 为 68,640，extra 为 77,180。大字表含 6,763 个 GB2312 汉字以及字母、数字和标点。扩展表通过语言代码启用，覆盖俄语和部分带重音的拉丁文字。

## 使用范围

优先用于印刷体和接近水平方向的文字。复杂背景、手写、弯曲及密集粘连文字容易出错。英文单词边界由图像间距估计，编号中可能多出空格。汉字和数字混排时，汉字路径不恢复原始空白。例如合成图中的 `AB-13579` 可能读作 `AB-1 3579`，`北京 2026` 可能读作 `北京2026`。对空格和标点有严格要求时应复核结果。

## 完整评测

| 系统 | ICDAR Series Hmean | CC-OCR Micro F1 | OCRBench v2 Subset | 三项均分 |
| :--- | ---: | ---: | ---: | ---: |
| OCR Without Neural Nets | **18.00** | 20.36 | 23.53 | 20.63 |
| Tesseract | 12.68 | **24.67** | **33.15** | **23.50** |

使用 OpenOCRv2-Eval 公开评分程序和本地榜单快照。ICDAR Series 平均 5 个子集的 Hmean，CC-OCR 平均 23 个子集的 Micro F1，OCRBench v2 Subset 平均 2,000 道题的得分。综合分是三个主指标的算术平均，独立报告的 NSES 不参与综合分。Tesseract 数字来自同一评测榜单的已有记录。完整评测使用原生 Python 完成，浏览器版本验证了 6 张合成示例和英文裁剪图。

共 9,143 条输入、35 个任务。按公开输入的语言标识进行识别。日文使用汉字索引，缺少假名。阿拉伯文、韩文回退到拉丁字母和数字，不能视为完整支持这两种文字。多语种整页会尝试判断是否以汉字为主。800 张英文短文本裁剪图只做识别，200 道区域识别按题目坐标裁剪，其他任务由程序自行定位。定位和计数题按问题提取目标或计数。评测器如需分词及文本评分资源，可单独安装在评分环境，推理代码不会导入这些资源。

`results/comparison.csv` 给出主指标、NSES 和逐任务对比。Original 和 Classic v4 对应两个历史版本。`results/development.csv` 记录三次完整开发评测的结果。第一轮使用统一的 656 维特征。第二轮按字表大小调整网格，并加入字体一致性和粘连分离。第三轮改进了前景极性、字距估计及纹理过滤。`results/scores.json` 保留公开评测脚本对本项目给出的各项分数。`results/metadata.json` 记录训练规模、代码行数、环境及输入输出校验值。三项基准用于多轮开发比较，泛化表现还需独立数据验证。

## 复现评测

从 [OpenOCRv2-Eval](https://huggingface.co/datasets/Yesianrohn/OpenOCRv2-Eval) 准备公开数据和评分环境。以下命令假设 public-eval 和 ocr-without-neural-nets 两个目录同级。输出文件需使用新文件名。仅运行单图示例无需准备评测环境。

```powershell
python -X utf8 benchmark.py ../public-eval/benchmarks --workers 2 --smoke --output trial.jsonl
python -X utf8 benchmark.py ../public-eval/benchmarks --workers 4 --output predictions.jsonl
python -X utf8 ../public-eval/evaluation/evaluate.py --data-root ../public-eval/benchmarks --predictions predictions.jsonl --output scores.json
```

本次全量预测使用 Linux Python 3.12 和 36 个 CPU 工作进程。Windows Python 3.11 复核每个任务的首条输入和额外的 EXIF 旋转案例，共 36 条预测与全量结果一致。字形索引已经打包，测试集原图和字体文件不随包分发。每个运行进程限制一个 BLAS 线程，导入 ocr 模块也会将 OpenCV 线程数设为一。

## 可选的索引重建

在单独的副本里运行以下两步。第一步需要 Windows 字体目录，第二步需要足够内存以求解岭回归系数。两步均会写入同名文件。所用字体、字号和字符集定义在 train.py 中。字体缺失或版本不同会改变结果。

```powershell
python -X utf8 train.py render --fonts C:/Windows/Fonts
python -X utf8 train.py fit
```

## 致谢

本项目受到翁家翌的 [Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/) 启发。我们想把这个问题放到真实 OCR 场景里，在事先不知道文字数量、位置和内容时，检验传统视觉算法能够达到的效果。

## 引用

如果本项目对你的研究有帮助，欢迎引用我们的技术报告。

```bibtex
@misc{ye2026ocrneuralnets,
  title         = {{OCR Without Neural Nets}},
  author        = {Xingsong Ye and Yanglin Huang and Pinxuan Chen and
                   Yuanjie Chen and Zhixian Li and Jinzheng Li and
                   Zhiheng Li and Chenyu Mu and Linnan Zhao and
                   Haojie Zhang and Chenmin Yu and Weiyao Zhang and
                   Yunyan Xiao and Conghan Yue and Shijie Li},
  year          = {2026},
  eprint        = {2612.47867},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.47867}
}
```
