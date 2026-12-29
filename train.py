"""Generate font glyphs and solve regularized least squares. No labels from real images."""
import argparse
import os
import string
from pathlib import Path
import numpy as np
import cv2
from PIL import ImageFont

ROOT = Path(__file__).resolve().parent
ASCII = string.digits + string.ascii_uppercase + string.ascii_lowercase + ".,:/-+()$%&@#'!?"
HAN = ''.join(bytes([a, b]).decode('gb2312', 'ignore') for a in range(176, 248) for b in range(161, 255))
EAST = HAN + string.digits + string.ascii_letters + string.punctuation + "￥，。：；！？、（）《》□×·—“”‘’√"
LANGS = dict(ru="абвгдеёжзийклмнопрстуфхцчшщъыьэюя", de="äöüß", es="áéíóúüñ¿¡",
             fr="àâæçéèêëîïôœùûüÿ", it="àèéìíîòóùú", pt="áàâãçéêíóôõúü",
             vi="àáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ")
EXT = ''.join(LANGS.values())
EXT = ''.join(dict.fromkeys(c for c in EXT + EXT.upper() if not c.isascii()))
FACES = ("arial arialbd ariali arialbi arialn arialnb ariblk calibri calibrib times timesbd timesi timesbi "
         "verdana verdanab segoeui segoeuib tahoma tahomabd impact georgia georgiab cour courbd consola "
         "bahnschrift framd gothic gothicb trebuc trebucbd corbel comic candara pala bookos").split()
CJK = ['msyh.ttc', 'simsun.ttc', 'simkai.ttf', 'simhei.ttf', 'msyhbd.ttc']
SMALL = "arial arialbd times timesbd calibri segoeui tahoma courbd".split()
TASKS = {'han': (EAST, [(40, CJK), (22, CJK[:2]), (16, CJK[:2])]),
         'latin': (ASCII, [(34, FACES), (16, SMALL)]),
         'extra': (EXT, [(32, FACES[:4] + FACES[7:19] + ['courbd'])])}

def render(folder):
    for name, (alphabet, sources) in TASKS.items():
        blocks, dimensions = [], []
        for size, names in sources:
            for family in names:
                path = folder / (family if '.' in family else family + '.ttf')
                if not path.is_file():
                    continue
                font = ImageFont.truetype(str(path), size)
                ref = font.getbbox('H', anchor='ls')
                for char in alphabet:
                    glyph = font.getmask(char, mode='L')
                    w, h = glyph.size
                    blocks.append(bytes(glyph))
                    dimensions.append((w, h, size, font.getbbox(char, anchor='ls')[1], ref[1]))
        print(name, len(dimensions), flush=True)
        if not dimensions:
            raise RuntimeError("No matching fonts for " + name)
        np.savez_compressed(ROOT/(name+'.raw.npz'), data=np.frombuffer(b''.join(blocks), np.uint8),
                            sizes=np.array(dimensions), alphabet=alphabet)

def augment(img, rng):
    h, w = img.shape
    scale = np.clip(rng.uniform(10, 36)/h, .35, 2.0)
    w, h = max(2, round(w*scale*rng.uniform(.8,1.22))), max(3,round(h*scale))
    src = cv2.resize(img, (w,h), interpolation=cv2.INTER_AREA)
    src = np.pad(src, 6)
    m = cv2.getRotationMatrix2D((6+w/2, 6+h/2), rng.normal(0,3.6), 1.)
    m[0,1] += rng.uniform(-.14, .14)
    src = cv2.warpAffine(src, m, (w+12,h+12))
    src = cv2.GaussianBlur(src, (5,5), rng.uniform(.15,1.12))
    mask = (src > min(rng.uniform(56,175),.78*src.max())).astype('uint8')
    return cv2.dilate(mask, np.ones((2,2), 'uint8')) if rng.random()<.13 else mask

def fit():
    from glyph import feature, unit
    rng = np.random.default_rng(352)
    for name in TASKS:
        data = np.load(ROOT/(name+'.raw.npz'))
        alphabet = str(data['alphabet'])
        n = len(alphabet)
        base, geometry, extra = [], [], []
        pos, pixels = 0, data['data']
        for w,h,size,top,cap in data['sizes']:
            img = pixels[pos:pos+w*h].reshape(h,w)
            pos += w*h
            for j in range(2 if n>1000 else 20):
                m = augment(img,rng) if j else (img >= min(103,.7*img.max())).astype('uint8')
                x,y,a,b = cv2.boundingRect(m)
                if not b and not j:
                    raise ValueError(f"Empty glyph at index {len(base)} in {name}")
                desc = feature(m[y:y+b,x:x+a], n>1000) if b else base[-1]
                if j:
                    extra.append(desc)
                else:
                    base.append(desc)
                    geometry.append((a/size,b/size,(top+y+b)/size))
        bank = np.array(base,dtype='f').reshape(-1,n,len(base[0]))
        geo = np.median(np.array(geometry).reshape(-1,n,3),axis=0).astype('f')
        # Templates and augmentations are ordered by class, avoiding a dense one-hot matrix.
        votes = np.stack(extra).reshape(len(base),-1,len(base[0]))
        X = np.concatenate([bank.reshape(len(base),1,-1),votes],axis=1)
        X = X.reshape(-1,n,X.shape[1],X.shape[-1]).transpose(0,2,1,3).reshape(-1,X.shape[-1])
        def ridge(z):
            gram = z.T @ z
            gram.flat[::len(gram)+1] += 1.4
            rhs = z.reshape(-1,n,z.shape[1]).sum(0).T
            return np.linalg.solve(gram.astype('d'),rhs).astype('f')
        linear = ridge(X)
        packed = np.rint(255*bank/bank.max(-1,keepdims=True)).astype('uint8')
        kernel = np.empty(0)
        if n<=1000:
            basis = unit(packed.astype('f')).reshape(len(base),-1)
            kernel = ridge(np.exp(10*(X @ basis.T - 1)))
        np.savez(ROOT/(name+'.npz'), abc=alphabet, bank=packed, geometry=geo,
                 linear=linear.astype('e'), kernel=kernel, samples=len(X))
        print(name,X.shape,flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['render', 'fit'])
    parser.add_argument('--fonts', type=Path, default=Path(os.getenv('WINDIR', 'C:/Windows'))/'Fonts')
    args = parser.parse_args()
    if args.action == 'render':
        render(args.fonts)
    else:
        fit()
