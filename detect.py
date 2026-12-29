"""Group connected strokes into tight horizontal lines, then split at word gaps."""
from math import log1p
import cv2
import numpy as np

def _runs(bits, gap=0):
    edges = np.flatnonzero(np.diff(np.r_[False, bits, False])).tolist()
    out = []
    for a, b in zip(edges[::2], edges[1::2]):
        if out and a - out[-1][1] <= gap:
            a = out.pop()[0]
        out.append((a, b))
    return out

def split_words(ink, minimum=.255):
    h = ink.shape[0]
    occupied = ink.any(0)
    spans = _runs(occupied)
    gaps = sorted(q[0] - p[1] for p, q in zip(spans, spans[1:]))
    base = np.percentile(gaps,30) if len(gaps)>=3 else .08*h
    spacing = max(2, minimum*h, min(.39*h, 1.7*base+.035*h))
    return _runs(occupied, spacing - 1e-6)

def _page(gray):
    """Trust projection only for regular rows accounting for most of the ink."""
    H, W = gray.shape
    if min(H, W) < 65:
        return []
    pix = gray[::max(1,H//300), ::max(1,W//300)]
    if np.mean((pix<40) | (pix>215)) < .44 and pix.std() > 55:
        return []
    source = 255-gray if np.median(pix) < 100 else gray
    mask = cv2.threshold(source, 0, 1, cv2.THRESH_OTSU | cv2.THRESH_BINARY_INV)[1]
    if not .002 < mask.mean() < .34:
        return []
    for shape in [(1,max(32,W//8)), (max(45,H//8),1)]:
        mask[cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones(shape, np.uint8)) != 0] = 0
    _, ids, stats, _ = cv2.connectedComponentsWithStats(mask)
    x, y, w, h, area = stats.T
    keep = (area>=2) & (h<.28*H) & (w<.55*W) & (area<.012*H*W)
    keep[0] = False
    if area[keep].sum() < .58*mask.sum():
        return []
    mask = keep.astype(np.uint8)[ids]
    rows = mask.sum(1) > max(1, round(.002*W))
    heights = [b-a for a,b in _runs(rows,1) if 6 <= b-a < min(180,.24*H)]
    if len(heights) < 3:
        return []
    size = np.median(heights)
    bands = _runs(rows, max(1, min(5, round(.115*size))))
    if sum(.60*size <= b-a <= 1.7*size for a,b in bands) < max(3, len(bands)*.5):
        return []
    out = []
    for top, bottom in bands:
        if not max(5,.37*size) <= bottom-top <= 2.35*size:
            continue
        y0 = max(0, top-1)
        band = mask[y0:bottom+1]
        for l, r in _runs(band.any(0), round(len(band)*1.4)):
            x,y,w,h = cv2.boundingRect(band[:,l:r])
            ink = band[y:y+h,l+x:l+x+w]
            if h >= 5 and w >= .52*h and .025 < ink.mean() < .74:
                out.append((l+x,y0+y,ink))
    if sum(i.sum() for _,_,i in out) < .71*mask.sum():
        return []
    return out if sum(i.shape[1]/len(i) for _,_,i in out) >= 18 else []

def _groups(mask, minimum):
    """Sweep left to right, linking components with similar heights and baselines."""
    stats = cv2.connectedComponentsWithStats(mask)[2][1:]
    x, y, w, h, area = stats.T
    good = (h>=minimum) & (w>=.062*h) & (w<=6*h) & (h<=max(90,.65*len(mask)))
    good &= (area>=np.maximum(6,w*h*.074)) & ((area<w*h*.90) | (w<h*.45))
    boxes = stats[good,:4]
    if len(boxes) > 12000:
        boxes = boxes[np.argpartition(-boxes[:,3],12000)[:12000]]
    groups, bins = [], {}
    for x,y,w,h in boxes[boxes[:,0].argsort()].tolist():
        cy = y + .5*h
        best, cost = None, 2.
        for i in range(int((cy-.58*h)//12), int((cy+.58*h)//12)+1):
            for g in bins.get(i,())[-8:]:
                l,t,r,b,mid,size,n = g
                m = max(h,size)
                if not .44*size <= h <= 2.05*size or abs(mid-cy) > .36*m:
                    continue
                if x-r > 1.32*m or max(y+h,b)-min(y,t) > 1.6*m:
                    continue
                d = (abs(mid-cy) + .20*max(x-r,0) + .15*abs(size-h))/m
                if d < cost:
                    best, cost = g,d
        if best is None:
            g = [x,y,x+w,y+h,cy,h,1]
            groups.append(g)
            bins.setdefault(int(cy//12),[]).append(g)
        else:
            l,t,r,b,mid,size,n = best
            best[:] = [l,min(t,y),max(r,x+w),max(b,y+h),.75*mid+.25*cy,max(.98*size,h),n+1]
    return [g for g in groups if g[2]-g[0] >= (.72 if g[-1]>1 else 1.5)*(g[3]-g[1])]

def _quality(gray, x, y, ink, bright):
    """Reject textured backgrounds and halos that look like inverted text."""
    h,w = ink.shape
    tile = gray[y:y+h,x:x+w]
    fg, fs = cv2.meanStdDev(tile, mask=ink)
    bg, bs = cv2.meanStdDev(tile, mask=1-ink)
    contrast = (fg[0,0]-bg[0,0]) * (1 if bright else -1)
    separation = contrast / (1+fs[0,0]+bs[0,0])
    pad = max(1,round(.2*h))
    margin = np.concatenate([gray[max(0,y-pad):y,x:x+w], gray[y+h:y+h+pad,x:x+w]])
    mid = (fg[0,0]+bg[0,0])*.5
    outside = np.mean(margin>mid if bright else margin<mid) if margin.size else 0.
    _,_,cw,ch,area = cv2.connectedComponentsWithStats(ink)[2][1:].T
    tall = (ch>=.5*h) & (cw<=1.6*h) & (area>.063*cw*ch)
    coverage, n = area[tall].sum()/area.sum(), tall.sum()
    strong = n>=max(3,.42*w/h) and coverage>=.41
    if contrast < 13 or separation < .81 or outside > (.49 if strong else .32):
        return 0.
    if separation < 1.4 and outside > (.29 if strong else .16):
        return 0.
    if n < 2 and (ink.mean()>.625 or separation<1.35 or (n==0 and w<1.55*h)):
        return 0.
    if n<3 and contrast<34 and separation<1.45:
        return 0.
    if n<2 and ((w<1.28*h and separation<1.8) or (n==0 and outside>.14 and separation<1.78)):
        return 0.
    return (.7+coverage+.2*log1p(n)) * (1-outside) * (.7+min(1.,separation/2.5))

def _extract(gray, mask, group, bright, scale, han):
    H,W = gray.shape
    l,t,r,b,_,_,count = group
    x,y,u,v = [round(k*scale) for k in (l,t,r,b)]
    u,v = min(u,W), min(v,H)
    h = v-y
    pad = max(2,round(.21*h))
    L,T = max(0,x-pad), max(0,y-pad)
    patch = gray[T:v+pad,L:u+pad]
    mode = cv2.THRESH_BINARY if bright else cv2.THRESH_BINARY_INV
    ink = cv2.threshold(patch,0,1,mode | cv2.THRESH_OTSU)[1]
    fraction = ink.mean()
    if not .026 < fraction < .55 or np.ptp(patch)<19 or (count<=2 and fraction<.062):
        return
    local = mask[t:b,l:r]
    if count>3 and not .10<=fraction<=.39 and .12<local.mean()<.48:
        ink = cv2.resize(local,(u-x,h),interpolation=cv2.INTER_NEAREST)
        L,T = x,y
    _,ids,stats,_ = cv2.connectedComponentsWithStats(ink)
    a,c,w,d,area = stats.T
    keep = (area>=max(2,.0016*h*h)) & (c+d>y-T-.025*h) & (c<v-T+.025*h)
    keep &= (a+w>x-L-.045*h) & (a<u-L+.045*h) & ~((w>6*h) & (d<.18*h))
    keep[0] = False
    ink = keep.astype(np.uint8)[ids]
    dx,dy,w,th = cv2.boundingRect(ink)
    if not .61*h <= th <= 1.52*h or w < .65*(u-x):
        return
    ink = ink[dy:dy+th,dx:dx+w]
    density = ink.mean()
    if not .065 < density < .77:
        return
    x,y = L+dx,T+dy
    quality = 1. if han else _quality(gray,x,y,ink,bright)
    if quality:
        score = quality*(1+log1p(count))*th**.45*(1-abs(.32-density))
        return score,x,y,ink

def detect(gray, han=False):
    """Return [(left, top, binary foreground), ...] in reading order and a page flag."""
    H,W = gray.shape
    if min(H,W) < 5 or np.ptp(gray) < 12:
        return [],False
    page = _page(gray)
    if page:
        return page,True
    scale = max(1., max(H,W)/2100.)
    found = []
    for step in ([1] if han or min(H,W)<51 else [1,2]):
        s = scale*step
        size = max(1,round(W/s)),max(1,round(H/s))
        img = cv2.resize(gray,size,interpolation=cv2.INTER_AREA)
        if not han and step==1:
            img = cv2.GaussianBlur(img,(3,3),.52)
        extent = int(min(55,max(13,max(size)/50))) | 1
        mean = cv2.blur(img,(extent,extent))
        span = cv2.morphologyEx(img,cv2.MORPH_GRADIENT,np.ones((9,9),np.uint8))
        threshold = cv2.convertScaleAbs(span,alpha=.14 if step==1 else .20,beta=8)
        for bright in (False,True):
            diff = cv2.subtract(img,mean) if bright else cv2.subtract(mean,img)
            mask = (diff>threshold).astype(np.uint8)
            groups = _groups(mask,max(5,min(9,round(max(size)/(245 if han else 330)))))
            groups.sort(key=lambda g:(g[3]-g[1])**.45*log1p(g[-1]),reverse=True)
            for g in groups[:250//step]:
                item = _extract(gray,mask,g,bright,s,han)
                if item:
                    found.append(item)
    lines = []
    for _,x,y,ink in sorted(found,key=lambda a:-a[0]):
        h,w = ink.shape
        for a,b,m in lines:
            dh = min(y+h,b+len(m)) - max(y,b)
            dw = min(x+w,a+m.shape[1]) - max(x,a)
            if dh>0 and dw>0 and dw*dh>.54*min(ink.size,m.size):
                break
        else:
            lines.append((x,y,ink))
        if len(lines)>=160:
            break
    lines.sort(key=lambda z:z[1]+.5*len(z[2]))
    i = 0
    for j,(x,y,m) in enumerate(lines):
        if j==0 or y+.5*len(m) - mid > .45*max(len(m),height):
            lines[i:j] = sorted(lines[i:j],key=lambda z:z[0])
            i,mid,height = j,y+.5*len(m),len(m)
    lines[i:] = sorted(lines[i:],key=lambda z:z[0])
    return lines,False
