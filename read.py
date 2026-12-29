"""Segment a line as a graph, score the edges, then find a maximum-score path."""
from pathlib import Path
import cv2
import numpy as np
from glyph import feature, unit
from detect import _runs

ROOT = Path(__file__).resolve().parent

def pieces(m, square):
    h, w = m.shape
    p = m.sum(0, dtype=np.int32)
    bridges = (m[:, :-1] & m[:, 1:]).sum(0)
    valley = bridges + .18 * (p[:-1] + p[1:])
    for a, b in _runs(p > 0):
        points = [a, b]
        if not square and b-a > .77*h and b-a >= 5:
            v = valley[a:b-1]
            good = (v <= (.23 if b-a < 1.02*h else .34)*h) & (v <= np.r_[1e6,v[:-1]]) & (v < np.r_[v[1:],1e6])
            for i in np.flatnonzero(good)[np.argsort(v[good])]:
                x = int(i)+a+1
                if min(abs(x-z) for z in points) >= max(2,round(.17*h)):
                    points.append(x)
        points.sort()
        for l,r in zip(points,points[1:]):
            count = max(2,round((r-l)/(h if square else .69*h))) if r-l>1.34*h and h>=5 else 1
            step = (r-l)/count
            left = l
            for k in range(1, count):
                mid = l+k*step
                xs = np.arange(max(l+1,int(mid-.29*step)), min(r,int(mid+.29*step)+1))
                cost = p[xs]+.35*abs(xs-mid) if square else valley[xs-1]
                cut = int(xs[np.argmin(cost)])
                yield left,cut
                left = cut
            yield left,r

def graph(m, square):
    parts = list(pieces(m, square))
    bridges = (m[:, :-1] & m[:, 1:]).sum(0)
    h = len(m)
    for i,(l,_) in enumerate(parts):
        gap = 0
        for j in range(i,min(i+6,len(parts))):
            r = parts[j][1]
            if j>i:
                gap = max(gap,parts[j][0]-parts[j-1][1])
                if r-l>1.44*h or gap>(.29*h if square else 0):
                    break
            x,y,w,v = cv2.boundingRect(m[:,l:r])
            penalty = .25*max(0,gap/h-.08)
            if not square and i and parts[i-1][1]==l:
                penalty += .023+.28*float(bridges[l-1])/h
            yield i,j+1,penalty,(w/h,v/h,(y+v)/h),feature(m[y:y+v,l+x:l+x+w], square)

class Bank:
    def __init__(self, name):
        with np.load(ROOT/(name+'.npz'),allow_pickle=False) as data:
            self.abc = str(data['abc'])
            self.geom = data['geometry']
            self.w = data['linear'].astype('f')
            self.kernel = data['kernel']
            self.bank = data['bank']
        self.large = len(self.abc)>1000
        if not self.large:
            self.basis = unit(self.bank.astype('f')).reshape(-1,len(self.w))
        self.types = np.array([1 if c.isdigit() else 2 if c.isupper() else 3 if c.isalpha()
                               else 0 for c in self.abc])

    def score(self, f, size):
        """Use the linear solution for shortlisting when the alphabet is large."""
        linear = f @ self.w
        if self.large:
            ids = np.argpartition(-linear,11,axis=1)[:,:12]
            sim = np.maximum.reduce([np.einsum('nd,nkd->nk', f, unit(b[ids].astype('f')))
                                     for b in self.bank])
            err = abs(size[:,None,:2] - self.geom[ids,:2]/.94)
            penalty = np.minimum(.1, .18*(np.maximum(0,err-.09)**1.45).sum(2))
            score = sim - penalty + .7*np.minimum(.04,np.take_along_axis(linear,ids,1))
            return ids, score, sim
        # Smaller banks can use all prototypes as an RBF basis.
        match = f @ self.basis.T
        sim = match.reshape(len(f),-1,len(self.abc)).max(1)
        kernel = np.exp(10*(match-1)) @ self.kernel
        bonus = .10*np.clip(kernel,-.1,.90) + .068*np.clip(linear,-.1,.6)
        score = sim + bonus - .77*bonus.max(1,keepdims=True) - .019
        w,h,b = size.T[:, :, None]
        gw,gh,gb = self.geom.T
        ratio = np.abs(np.log((w/h)/(gw/gh)))
        score -= np.minimum(.12,.068*np.maximum(0,ratio-.14))
        score -= .035*(self.types==0)
        score -= .15*np.maximum(0, gh/.73-h-.15) + .06*np.maximum(0,h-gh/.73-.19)
        score -= .10*np.maximum(0,abs(b-1-gb/.73)-.17)*np.where(gb>0,.38,1)
        return np.broadcast_to(np.arange(len(self.abc)),score.shape), score, score

def decode(m, bank, extra=None):
    """Joint segmentation and classification. No text substitutions after decoding."""
    x,y,w,h = cv2.boundingRect(m)
    if w*h<3 or w>h*(160 if bank.large else 40):
        return '',0.
    m = m[y:y+h,x:x+w]
    if h>80 and not bank.large:
        m = cv2.resize(m,(max(1,round(w*64/h)),64),interpolation=cv2.INTER_NEAREST)
    edges = list(graph(m,bank.large))
    if not edges:
        return '',0.
    loc = np.array([e[3] for e in edges],dtype='f')
    feats = np.stack([e[4] for e in edges])
    batches = [bank.score(feats[i:i+96],loc[i:i+96]) for i in range(0,len(edges),96)]
    ids, scores, quality = (np.concatenate(v) for v in zip(*batches))
    abc = bank.abc
    if extra is not None:
        ext,keep,offset = extra
        values = ext.score(feats,loc)[1][:,keep]+offset
        ids = np.hstack((ids,np.broadcast_to(len(abc)+keep,values.shape)))
        scores = quality = np.hstack((scores,values))
        abc += ext.abc
    n = edges[-1][1]
    dp = [-np.inf]*(n+1)
    prev = [None]*(n+1)
    dp[0] = 0.
    best = scores.max(1)
    for k,(i,j,cost,_,_) in enumerate(edges):
        v = dp[i]+float(best[k])-(1.007 if bank.large else .94)-cost
        if v>dp[j]:
            dp[j],prev[j] = v,k
    seq = []
    while n:
        seq.append(prev[n])
        n = edges[prev[n]][0]
    seq.reverse()
    s = scores[seq]
    if not bank.large and len(seq)>1:
        # Estimate a likely font for each position from the other glyphs.
        style = (feats[seq] @ bank.basis.T).reshape(len(seq),-1,len(bank.abc))
        fit = style.max(2)
        font = (fit.sum(0)-fit).argmax(1)
        s[:,:len(bank.abc)] += .30*(style[np.arange(len(seq)),font]-style.max(1))
        types = bank.types if extra is None else np.r_[bank.types,extra[0].types[extra[1]]]
        _,digits,upper,lower = np.bincount(types[s.argmax(1)],minlength=4)
        if digits and digits>=upper+lower:
            s += .082*(types==1)
        else:
            s -= .048*(digits<.28*len(seq))*(types==1)
            if upper and lower<=max(1,.5*upper):
                s += .055*(types==2)
            elif lower>upper:
                s[1:] += .045*(types==3)
        s -= .01*(types==0)
    choices = s.argmax(1)
    text = ''.join(abc[i] for i in ids[seq,choices])
    q = float(np.mean(quality[seq,choices]))
    if bank.large:
        return text,q
    noise = max(np.count_nonzero(m[1:]!=m[:-1])/m.shape[1], np.count_nonzero(m[:,1:]!=m[:,:-1])/(len(m)*len(seq)))
    return text,min(1.,max(0.,(q-.79-.016*max(0,noise-7.5))/.194))
