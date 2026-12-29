"""Generate candidate ink masks for a single word or line."""
import cv2
import numpy as np

def _clean(mask):
    h, w = mask.shape
    if w > 1.5*h:
        rim = np.abs(np.arange(h) - (h-1)/2) > .32*h
        mask[rim & (mask.mean(1) > .81)] = 0
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    x, y, dx, dy, area = stats.T
    border = (y < 2) | (y + dy > h-2)
    side = (x < 2) | (x + dx > w-2)
    noise = (area < max(2, .001*h*h)) & (dy < .18*h)
    noise |= (border | side) & (dy < .18*h) & (area < .018*h*h)
    noise |= (dx > 4*dy) & (dx > .35*w) & ((y+dy < .2*h) | (y > .8*h))
    noise |= side & (dy >= .9*h) & (dx < min(.08*h, .06*w))
    noise[0] = True
    return (~noise)[labels].astype(np.uint8)

def _quality(mask):
    h, w = mask.shape
    d = max(1, h//12)
    edge = .36*(mask[:d].mean()+mask[-d:].mean()) + .14*(mask[:, :d].mean()+mask[:, -d:].mean())
    mid = mask[h//4:3*h//4].mean()
    return .25*mask.any(0).mean() + .23*mid - .75*edge - 1.2*abs(mask.mean()-.245)

def _straighten(mask):
    x, y, w, h = cv2.boundingRect(mask)
    if h < 8 or w < 1.3*h:
        return mask
    src = mask[y:y+h, x:x+w]
    ys, xs = np.nonzero(src)

    def score(deg):
        angle = np.deg2rad(deg)
        c, s = np.cos(angle), np.sin(angle)
        rows = np.rint(ys*c - xs*s).astype(int)
        cols = np.rint(ys*s + xs*c).astype(int)
        a = np.bincount(rows-rows.min())
        b = np.bincount(cols-cols.min())
        return a@a + (b@b)*w/h

    best, deg = max((score(i), i) for i in range(-20, 21, 2))
    if best < 1.04*score(0):
        return mask
    mat = cv2.getRotationMatrix2D((w/2, h/2), deg, 1.)
    W, H = np.ceil(np.abs(mat[:, :2]) @ [w, h]).astype(int)
    mat[:, 2] += [(W-w)/2, (H-h)/2]
    return cv2.warpAffine(src, mat, (int(W), int(H)), flags=cv2.INTER_NEAREST)

def variants(gray):
    """Return distinct uint8 foreground masks, beginning with global thresholding."""
    if gray is None or gray.ndim != 2 or min(gray.shape) < 2 or np.ptp(gray) < 5:
        return []
    h, w = gray.shape
    scale = min(160/h, 1600/w, max(1., min(4., 36/h)))
    size = max(2, round(w*scale)), max(2, round(h*scale))
    method = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
    img = cv2.GaussianBlur(cv2.resize(gray, size, interpolation=method), (3, 3), .58)
    t, dark = cv2.threshold(img, 0, 1, cv2.THRESH_OTSU | cv2.THRESH_BINARY_INV)
    light = int(_quality(1-dark) > _quality(dark))
    k = 2*max(3, round(.18*size[1])) + 1
    local = []
    for op in (cv2.MORPH_BLACKHAT, cv2.MORPH_TOPHAT):
        diff = cv2.morphologyEx(img, op, np.ones((k, k), np.uint8))
        _, bits = cv2.threshold(diff, 0, 1, cv2.THRESH_OTSU)
        local.append(_clean(bits))
    main = _clean(1-dark if light else dark)
    alt = local[max((0, 1), key=lambda i: _quality(local[i]) + .09*(i == light))]
    delta = .12*np.ptp(np.percentile(img, [4, 96]))
    narrow = _clean((img > t+delta if light else img <= t-delta).astype(np.uint8))
    results = []
    for m in (main, alt, _straighten(max(main, alt, key=_quality)), narrow, _clean(dark if light else 1-dark)):
        x,y,w,h = cv2.boundingRect(m)
        if h>=3 and .008 < m[y:y+h,x:x+w].mean() < .76:
            if not any(m.shape == p.shape and np.mean(m != p) < .001 for p in results):
                results.append(m)
    return results

def unstick(m):
    """Separate characters with overlapping horizontal projections or slanted strokes."""
    h,w = m.shape
    _, ids, stats, _ = cv2.connectedComponentsWithStats(m)
    x,y,a,b,v = stats.T
    c = x+.5*a
    idx = np.flatnonzero((b>.42*h) & (v>.016*h*h) & (np.arange(len(v))>0))
    if 2<=len(idx)<=32:
        idx = idx[c[idx].argsort()]
        gaps = x[idx[1:]]-(x+a)[idx[:-1]]
        if -.48*h<=gaps.min()<=0:
            labels = np.abs(c[:,None]-c[idx]).argmin(1)
            labels[0] = -1
            maps = labels[ids]
            out = []
            for j,d in enumerate(np.r_[gaps,1]):
                part = (maps==j).astype(np.uint8)
                l,_,u,_ = cv2.boundingRect(part)
                out.extend([part[:,l:l+u], np.zeros((h,max(1,d)),np.uint8)])
            yield np.hstack(out)
    y,x = np.nonzero(m)
    if len(x)<8 or w<h:
        return
    def energy(k):
        u = x+np.rint(y*k).astype(int)
        p = np.bincount(u-u.min())
        f = p[:-1]+p[1:]
        return f@f
    best,k = max((energy(i*.085),i*.085) for i in range(-4,6))
    if best>1.048*energy(0):
        matrix = np.float32([[1,k,max(0,-k*h)],[0,1,0]])
        yield cv2.warpAffine(m,matrix,(w+int(abs(k)*h+1),h))
