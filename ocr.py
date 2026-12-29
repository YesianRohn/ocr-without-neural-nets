"""Offline CPU OCR. The same glyph scorer and path decoder handle all scripts."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name] = '1'
from functools import lru_cache
import cv2
import numpy as np
from PIL import Image, ImageOps
from detect import detect, split_words, _page
from crop import variants, unstick
from read import Bank, decode
from train import LANGS

def read_image(path):
    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert('L')).copy()

@lru_cache(maxsize=3)
def bank(name):
    return Bank(name)

def script(lang):
    if lang in ('zh','cn','ja'):
        return bank('han'),None
    if lang not in LANGS:
        return bank('latin'),None
    extra = bank('extra')
    ids = np.array([i for i,c in enumerate(extra.abc) if c.lower() in LANGS[lang]])
    return bank('latin'),(extra,ids,.026 if lang=='ru' else -.012)

def looks_han(lines):
    sample = sorted(lines,key=lambda v:v[2].size,reverse=True)[:3]
    texts = [decode(m[:,:8*len(m)],bank('han')) for _,_,m in sample]
    n = sum(len(s) for s,_ in texts)
    hits = sum(sum('\u4e00'<=c<='\u9fff' for c in s) for s,p in texts if p>.84)
    return hits >= max(3,.61*n)

def deskew(gray):
    """Estimate the angle of printed rows by maximizing projection energy."""
    h,w = gray.shape
    scale = min(1.,900/max(h,w))
    a = cv2.resize(gray,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    mask = cv2.adaptiveThreshold(a,1,cv2.ADAPTIVE_THRESH_MEAN_C,cv2.THRESH_BINARY_INV,21,14)
    y,x = np.nonzero(mask)
    if len(x)<500:
        return None
    stride = max(1,len(x)//40000)
    def energy(angle):
        rows = np.rint(y[::stride]-x[::stride]*np.tan(np.deg2rad(angle))).astype(int)
        sums = np.bincount(rows-rows.min())
        return int(sums@sums)
    best,angle = max((energy(k/2),k/2) for k in range(-12,13))
    if best <= 1.055*energy(0):
        return None
    angle = max((angle+i*.1 for i in range(-3,4)),key=energy)
    mat = cv2.getRotationMatrix2D((w/2,h/2),angle,1)
    img = cv2.warpAffine(gray,mat,(w,h),borderMode=cv2.BORDER_REPLICATE)
    return img,cv2.invertAffineTransform(mat)

def refine(patch,ink,model,first):
    """Retry a weak candidate by resampling the original image, not its binary mask."""
    text,p = first
    h,w = ink.shape
    if p >= (.966 if model[0].large else .84) or h<5 or w<h*.68 or w>h*130:
        return first
    a,b = cv2.mean(patch,ink)[0],cv2.mean(patch,1-ink)[0]
    if abs(a-b)<18:
        return first
    z = min(3.,max(1.,32/h))
    src = cv2.resize(patch if a<b else 255-patch,None,fx=z,fy=z,interpolation=cv2.INTER_CUBIC)
    src = cv2.addWeighted(src,1.58,cv2.GaussianBlur(src,(0,0),1.25),-.58,0)
    threshold,bits = cv2.threshold(src,0,1,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU)
    mask = cv2.resize(ink,src.shape[::-1],interpolation=cv2.INTER_NEAREST)
    mask = cv2.dilate(mask,np.ones((3,3),np.uint8))
    opts = [bits & mask]
    if p<.66 and not model[0].large:
        opts.append((src<=threshold-.11*abs(a-b)).astype('uint8') & mask)
    if p<.69 and not model[0].large and w<16*h:
        opts.extend(unstick(bits & mask))
    for m in opts:
        candidate,q = decode(m,*model)
        if q>p+(.003 if model[0].large else .035) and len(candidate)>=.68*len(text):
            text,p = candidate,q
    return text,p

def record(box,text,score,**fields):
    return dict(box=list(map(int,box)),text=text,similarity=round(float(score),5),**fields)

def crop(gray,lang):
    masks = list(variants(gray))
    if lang=='auto' and masks and looks_han([(0,0,masks[0])]):
        lang = 'cn'
    model,options = script(lang),[]
    for j,ink in enumerate(masks):
        x,y,w,h = cv2.boundingRect(ink)
        m = ink[y:y+h,x:x+w]
        spans = [(0,w)] if model[0].large else split_words(m,.285)
        tokens = [decode(m[:,l:r],*model) for l,r in spans]
        n = sum(len(t) for t,_ in tokens)
        if n:
            text = ' '.join(t for t,_ in tokens if t)
            score = sum(len(t)*s for t,s in tokens)/n
            merit = score-.15*sum(not c.isalnum() for c in text)/n-.12*max(0,w/(h*n)-1.05)
            options.append((merit-min(j,4)*.006,text,score))
            if j<2 and score<.9 and not model[0].large:
                masks.extend(unstick(m))
    if not options:
        return []
    _,text,p = max(options,key=lambda x:x[0])
    return [record([0,0,gray.shape[1],len(gray)],text,p)]

class OCR:
    def read(self,gray,one_line=False,language='auto'):
        h,w = gray.shape
        if min(h,w)<2 or np.ptp(gray)<10:
            return []
        if one_line:
            return crop(gray,language)
        han = language in ('zh','cn','ja')
        lines,page = detect(gray,han)
        if not lines:
            return crop(gray,language) if w>1.35*h and h<=195 else []
        if language in ('auto','mul') and (page or language=='auto'):
            han = looks_han(lines)
        model = script('cn' if han else language)
        inv = None
        if han and min(h,w)>100 and h*w<12500000:
            rotated = deskew(gray)
            src,back = rotated or (gray,None)
            proposed = _page(src) if rotated else []
            if not page and not proposed:
                k = max(15,min(71,round(max(w,h)/28))) | 1
                z = src if np.median(src)>100 else 255-src
                diff = cv2.subtract(cv2.blur(z,(k,k)),z)
                diff[diff<13] = 0
                proposed = _page(255-cv2.convertScaleAbs(diff,alpha=1.38))
            if proposed:
                gray,inv,lines,page = src,back,proposed,True
        def box(x,y,a,b):
            points = np.array([[x,y,1],[x+a,y,1],[x,y+b,1],[x+a,y+b,1]])
            xy = points@inv.T if inv is not None else points[:,:2]
            pad = np.array([.065,.06 if han else .11])*b
            return np.r_[np.maximum(0,np.round(xy.min(0)-pad)),np.minimum([w,h],np.round(xy.max(0)+pad))]
        out = []
        for x,y,ink in lines:
            H,W = ink.shape
            tokens = []
            for l,r in ([(0,W)] if han else split_words(ink)):
                m = ink[:,l:r]
                i,j,a,b = cv2.boundingRect(m)
                if a*b<5:
                    continue
                m = m[j:j+b,i:i+a]
                txt,s = refine(gray[y+j:y+j+b,x+l+i:x+l+i+a],m,model,decode(m,*model))
                if txt:
                    tokens.append(record(box(x+l+i,y+j,a,b),txt,s))
            n = sum(len(t['text']) for t in tokens)
            if not n:
                continue
            score = sum(len(t['text'])*t['similarity'] for t in tokens)/n
            text = ' '.join(t['text'] for t in tokens)
            cutoff = (.84 if n<3 else .81) if han else (.57 if n<3 else .36)
            if page or (score>=cutoff and any(c.isalnum() for c in text)):
                out.append(record(box(x,y,W,H),text,score,words=tokens))
        return out

if __name__ == '__main__':
    import argparse, json
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('image')
    cli.add_argument('--line',action='store_true')
    cli.add_argument('--lang',default='auto',choices=['en','cn','auto',*LANGS])
    args = cli.parse_args()
    print(json.dumps(OCR().read(read_image(args.image),args.line,args.lang),ensure_ascii=False,indent=2))
