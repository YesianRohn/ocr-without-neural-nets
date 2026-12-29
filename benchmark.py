"""Offline prediction adapter for public-eval/benchmarks. Does not read answers."""
import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"
import ast, argparse, json, math, re, unicodedata
from pathlib import Path
import numpy as np
from PIL import Image
from ocr import OCR, read_image

COORDINATES = re.compile(r"\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]")

GROUNDING = re.compile(r"^Where is the region of the text '(.*?)'\?", re.DOTALL)

CHARACTER = re.compile(r"How many times does the character '(.*?)' appear", re.DOTALL)

def question_crop(image, question):
    match = COORDINATES.search(question)
    if match is None:
        raise ValueError(f"Missing region coordinates in {question!r}")
    x1, y1, x2, y2 = map(int, match.groups())
    height, width = image.shape[:2]
    left, top = math.floor(x1 * width / 1000), math.floor(y1 * height / 1000)
    right, bottom = math.ceil(x2 * width / 1000), math.ceil(y2 * height / 1000)
    if not 0 <= left < right <= width or not 0 <= top < bottom <= height:
        raise ValueError(f"Invalid region {match.group()} for image {width}x{height}")
    return np.ascontiguousarray(image[top:bottom, left:right])

def normalized_box(box, width, height):
    x1, y1, x2, y2 = box
    box = [
        max(0, min(1000, round(1000 * value / size)))
        for value, size in zip((x1, y1, x2, y2), (width, height, width, height), strict=True)
    ]
    return box if box[0] < box[2] and box[1] < box[3] else None

def match_key(text):
    text = unicodedata.normalize("NFKC", text).casefold().strip()
    return "".join(char for char in text if char.isalnum()) or text

def format_prediction(task, question, lines, tokens, width, height):
    texts = [line["text"] for line in lines]
    if task in ("full-page OCR cn", "fine-grained text recognition en"):
        return "\n".join(texts)
    if task in ("text recognition en", "full-page OCR en"):
        return " ".join(texts)
    if task == "text spotting en":
        boxes = tokens if "word-level" in question else lines
        predictions = []
        for item in boxes:
            box = normalized_box(item["box"], width, height)
            if box is not None:
                predictions.append((*box, " ".join(item["text"].split())))
        return repr(predictions)
    if task == "text grounding en":
        target_match = GROUNDING.search(question)
        if target_match is None:
            raise ValueError(f"Missing target text in {question!r}")
        target = match_key(target_match.group(1))
        matches = [
            (item["confidence"], box)
            for item in lines + tokens
            if match_key(item["text"]) == target
            and (box := normalized_box(item["box"], width, height)) is not None
        ]
        return str(max(matches, key=lambda match: match[0])[1]) if matches else ""
    if task == "text counting en":
        text = " ".join(texts)
        char = CHARACTER.search(question)
        if char is not None:
            return str(text.casefold().count(char.group(1).casefold()))
        if question.startswith("How many words"):
            return str(sum(any(ch.isalnum() for ch in token) for token in text.split()))
    raise ValueError(f"Unhandled task or question: {task}, {question}")

WORD = re.compile(r"\S+")

def rect_from_quad(quad):
    left, top = quad.min(axis=0)
    right, bottom = quad.max(axis=0)
    return [math.floor(left), math.floor(top), math.ceil(right), math.ceil(bottom)]

def scalar_confidence(value):
    if value is None or not math.isfinite(value):
        return None
    return float(value)

def words_from_line(line, quad):
    import numpy as np

    text = line["text"]
    spans = list(WORD.finditer(text))
    if len(spans) <= 1:
        return [line] if spans else []

    tl, tr, br, bl = quad
    width = max(np.linalg.norm(tl - tr), np.linalg.norm(bl - br))
    height = max(np.linalg.norm(tl - bl), np.linalg.norm(tr - br))
    # The upstream cropper applies np.rot90 to upright narrow crops.
    if height >= width * 1.5:
        tl, tr, br, bl = tr, br, bl, tl

    words = []
    for span in spans:
        start, end = span.start() / len(text), span.end() / len(text)
        sub_quad = np.stack((
            tl + start * (tr - tl),
            tl + end * (tr - tl),
            bl + end * (br - bl),
            bl + start * (br - bl),
        ))
        words.append({
            "box": rect_from_quad(sub_quad),
            "quad": sub_quad.tolist(),
            "text": span.group(),
            "confidence": line["confidence"],
        })
    return words

def line_records(result, need_words):
    import numpy as np

    lines, words = [], []
    for region in result["regions"]:
        text = region["text"].strip()
        if not text:
            continue
        quad = np.asarray(region["quad"], dtype=np.float64)
        rec_confidence = scalar_confidence(region["rec_score"])
        line = {
            "box": rect_from_quad(quad),
            "quad": quad.tolist(),
            "text": text,
            "confidence": 0.0 if rec_confidence is None else rec_confidence,
            "det_score": scalar_confidence(region["det_score"]),
        }
        lines.append(line)
        if need_words:
            words.extend(words_from_line(line, quad))
    return lines, words

def key(x):return (x['benchmark_id'],str(x['sample_id']))

def infer(x,reader):
    b,s=key(x)
    t=x['subset']
    file=root/x['image_path']
    short=t=='crop_recognition_en'
    orient=1
    if b=='icdar_series':
        with Image.open(file) as im:
            orient=im.getexif().get(274,1)
            origw,origh=im.size
            assert orient in (1,8)
    gray=read_image(file)
    if t=='region_recognition_en':
        gray=question_crop(gray,x['question'])
    h,w=gray.shape
    result=reader.read(gray,one_line=short,language=x['language'])
    det=[]
    for line in result:
        x0,y0,x1,y1=line['box']
        assert 0<=x0<x1<=w and 0<=y0<y1<=h
        det.append(dict(quad=[[x0,y0],[x1,y0],[x1,y1],[x0,y1]],text=line['text'],rec_score=line['similarity'],det_score=None))
    need=t in ('icdar2013','icdar2015','hiertext','text_grounding_en') or (t=='text_spotting_en' and 'word-level' in x['question'])
    lines,words=line_records({'regions':det},need_words=need)
    if need and result and all(line.get('words') for line in result):
        words=[]
        for line in result:
            for word in line['words']:
                x0,y0,x1,y1=word['box']
                assert 0<=x0<x1<=w and 0<=y0<y1<=h
                words.append(dict(text=word['text'],confidence=word['similarity'],box=word['box'],
                                  quad=[[x0,y0],[x1,y0],[x1,y1],[x0,y1]]))
    pred=dict(benchmark_id=b,sample_id=s)
    if b=='ocrbench_v2':
        if short:assert len(lines)<=1
        d=format_prediction(tasks[t],x['question'],lines,words,w,h)
        if t in ('text_spotting_en','text_grounding_en'):
            d=ast.literal_eval(d) if d else []
        pred['prediction']=d
    else:
        pred['prediction']='\n'.join(line['text'] for line in lines)
        if b=='icdar_series':
            pred['regions']=[{'text':q['text'],'polygon':q['quad']} for q in (words if need else lines)]
            if orient==8:
                assert (h,w)==(origw,origh)
                for q in pred['regions']:
                    q['polygon']=[[origw-y,x_] for x_,y in q['polygon']]
    return dict(pred=pred,subset=t,shape=[h,w],orientation=orient,raw=result)


def init(directory):
    global reader,root,tasks
    root=Path(directory)
    reader=OCR()
    tasks={t["subset"]:t["type"] for t in json.loads((root/"OCRBench-v2/task_index.json").read_bytes())["tasks"]}

def predict(x):
    return infer(x,reader)["pred"]

if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path, help="Directory containing inputs.jsonl, E2EOCR, CC-OCR and OCRBench-v2")
    cli.add_argument("--output", type=Path, default=Path("predictions.jsonl"))
    cli.add_argument("--workers",type=int,default=1)
    cli.add_argument("--smoke",action="store_true",help="One input per subset plus the rotated sample")
    args=cli.parse_args()
    rows=[json.loads(line) for line in (args.root/"inputs.jsonl").read_bytes().splitlines()]
    if args.smoke:
        samples={}
        for x in rows:samples.setdefault(x["subset"],x)
        rows=list(samples.values())+[x for x in rows if key(x)==("icdar_series","166") and x not in samples.values()]
    import multiprocessing
    if args.workers>1:
        pool=multiprocessing.Pool(args.workers,initializer=init,initargs=(args.root,))
        result=pool.imap(predict,rows,chunksize=4)
    else:
        pool=None
        init(args.root,)
        result=map(predict,rows)
    with args.output.open("x",encoding="utf8") as file:
        for i,rec in enumerate(result,1):
            print(json.dumps(rec,ensure_ascii=False,allow_nan=False),file=file)
            if i%100==0 or i==len(rows):print(i,len(rows),flush=True)
    if pool:
        pool.close()
        pool.join()
