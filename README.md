# OCR Without Neural Nets

**Can 797 Lines of Python Challenge Tesseract?**

[Try it in your browser](https://huggingface.co/spaces/Yesianrohn/ocr-without-neural-nets) · [Results on all 35 tasks](results/comparison.csv) · [中文说明](README.zh-CN.md)

**December 30, 2026** · Our [technical report](https://arxiv.org/abs/2612.47867) is now on arXiv. [Hugging Face Papers](https://huggingface.co/papers/2612.47867) · [BibTeX](#citation)

How far can OCR go without neural networks? This project detects text, locates individual words or lines, and reads them using classical computer vision, handcrafted features, ridge regression and dynamic programming.

The classifier learns from **269,624 synthetic glyphs** rendered from fonts and augmented in code. Training and inference use no neural networks, gradient descent, dictionaries or language models. The fitted classifiers and glyph templates are included, so you can run the example offline.

[![Browser demo showing four lines of Chinese and English text, their bounding boxes and the recognized text](docs/preview.png)](https://huggingface.co/spaces/Yesianrohn/ocr-without-neural-nets)

## Quick start

```bash
git clone https://github.com/YesianRohn/ocr-without-neural-nets.git
cd ocr-without-neural-nets
python -m pip install -r requirements.txt
python -X utf8 ocr.py demo.png --lang cn
```

Use `--lang en` for English, `--lang cn` for Chinese or mixed Chinese and English, and `--line` for an already cropped word or line. The default `auto` setting estimates the script. You can also choose `fr`, `de`, `es`, `it`, `pt`, `vi` or `ru` to enable additional characters.

```python
from ocr import OCR, read_image

engine = OCR()
for line in engine.read(read_image("demo.png"), language="cn"):
    print(line["box"], line["text"])
```

```text
[23, 16, 313, 57]    通用文字识别实验
[23, 80, 311, 120]   北京上海广州深圳
[22, 144, 336, 185]  订单编号20261229
[25, 208, 246, 250]  中文OCR测试
```

Boxes use pixel coordinates `[left, top, right, bottom]` in the EXIF-corrected image. The right and bottom edges are exclusive. You can also pass a grayscale NumPy array with dtype `uint8`. The `similarity` field is an internal ranking score. It is not calibrated as a probability.

## How it works

1. **Find text.** [detect.py](detect.py) uses projection profiles for regular document rows and local contrast and connected components for scene text.
2. **Propose character boundaries.** [crop.py](crop.py) generates foreground masks and corrects skew. [read.py](read.py) considers gaps, weak stroke connections and alternative splits for touching characters.
3. **Describe glyphs.** [glyph.py](glyph.py) combines gradients in eight directions with foreground density. Chinese and Latin text share the same extractor. A finer grid preserves the details of complex glyphs.
4. **Score candidates.** [train.py](train.py) solves regularized least squares. For the large alphabet, a linear classifier selects 12 candidates for template matching. For smaller alphabets, the classifier also uses radial basis function features.
5. **Decode a path.** [read.py](read.py) treats each possible character span as an edge and uses dynamic programming to choose a sequence. [ocr.py](ocr.py) assembles the results and revisits uncertain regions in the grayscale image.

The **797 lines** cover these six Python files, including training, inference, the command line, comments and blank lines. The evaluation adapter, web interface, numerical indexes and dependencies are separate. The [Space source](https://huggingface.co/spaces/Yesianrohn/ocr-without-neural-nets/tree/main) runs the same six files in a Web Worker using Pyodide. Selected images stay on your device. The demo includes whole-image OCR, text detection and cropped recognition. Use the similarity slider to filter results and download the boxes and transcriptions as JSON.

## Results

On [OpenOCRv2-Eval](https://huggingface.co/datasets/Yesianrohn/OpenOCRv2-Eval), the native Python implementation scored higher than Tesseract on **16 of 35 tasks**. Tesseract led by **2.87 points overall**. The largest win came on ICDAR 2013, where the scores were 33.07 and 11.90. English page OCR favored Tesseract, with scores of 37.04 and 65.88 respectively.

| System | ICDAR Series Hmean | CC-OCR Micro F1 | OCRBench v2 Subset | Overall |
| :--- | ---: | ---: | ---: | ---: |
| OCR Without Neural Nets | **18.00** | 20.36 | 23.53 | 20.63 |
| Tesseract | 12.68 | **24.67** | **33.15** | **23.50** |

The 9,143 inputs span 5 ICDAR Series datasets, 23 CC-OCR subsets and 7 OCRBench v2 tasks. The overall score is the mean of the three benchmark scores. We used the public scorer and the existing Tesseract record from the [evaluation viewer](https://huggingface.co/spaces/Yesianrohn/OpenOCRv2-Eval-Viewer). We compared multiple versions on these benchmarks during development. The browser demo has been checked on examples. The table reports native Python results.

The system works best on clear horizontal print. Handwriting, curved text and complex backgrounds remain difficult. Spacing is estimated from the image. The large index includes 6,763 GB2312 Chinese characters. It lacks Japanese kana, Arabic script and Korean Hangul. All tasks are included in the reported scores, even when the alphabet is incomplete.

### Reproduce the evaluation

Prepare the public data and scoring dependencies as described in [OpenOCRv2-Eval](https://huggingface.co/datasets/Yesianrohn/OpenOCRv2-Eval). The commands below assume that `public-eval` is next to the cloned repository. Use new output names for each run.

```bash
python -X utf8 benchmark.py ../public-eval/benchmarks --workers 2 --smoke --output trial.jsonl
python -X utf8 benchmark.py ../public-eval/benchmarks --workers 4 --output predictions.jsonl
python -X utf8 ../public-eval/evaluation/evaluate.py --data-root ../public-eval/benchmarks --predictions predictions.jsonl --output scores.json
```

The adapter uses the public language hints. It runs recognition directly on 800 English crops and uses the region coordinates given in 200 questions. Other inputs go through detection and recognition. See the [raw scores](results/scores.json), [task comparison](results/comparison.csv), [development runs](results/development.csv) and [run metadata](results/metadata.json).

### Rebuild the indexes

The included indexes are ready for inference. To rebuild them, use a separate copy of this repository. The following commands overwrite the indexes. The fonts used for training are listed in [train.py](train.py) and are not bundled. Different font files can change the results.

```bash
python -X utf8 train.py render --fonts C:/Windows/Fonts
python -X utf8 train.py fit
```

## Acknowledgments

This experiment was inspired by Jiayi Weng's [Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/). We asked how far the same idea could go on images where the number, location and identity of the characters are all unknown.

## Citation

If you use this work in your research, please cite our technical report.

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
