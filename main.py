import json, math, os

def med(a):
    s = sorted(a); n = len(s)
    return s[n//2] if n % 2 else 0.5*(s[n//2-1]+s[n//2])

def qtl(a, p):
    s = sorted(a); n = len(s)
    if n == 1: return s[0]
    i = p*(n-1); lo = int(i); hi = min(lo+1, n-1)
    return s[lo] + (s[hi]-s[lo])*(i-lo)

def wmed(y, w):
    pairs = sorted(zip(y, w)); tot = sum(w); acc = 0.0
    for v, wt in pairs:
        acc += wt
        if acc >= 0.5*tot: return v
    return pairs[-1][0]

def hub(r, c=0.35):
    a = abs(r)
    return r*r if a <= c else 2*c*a - c*c

def sse_const(y, w, lev):
    return sum(wt*hub(v-lev) for v, wt in zip(y, w))

def classify(t, v):
    n = len(t)
    x = [math.log(max(z, 1e-12)) for z in v]
    # --- active mask: split off a low floor cluster at a wide log gap ---
    order = sorted(range(n), key=lambda i: x[i])
    sx = [x[i] for i in order]
    cut = None; best_gap = 1.2
    for k in range(n-1):
        if k+1 >= 2 and n-k-1 >= 3 and sx[k+1]-sx[k] > best_gap:
            best_gap = sx[k+1]-sx[k]; cut = k
    act = [True]*n
    if cut is not None:
        thr = 0.5*(sx[cut]+sx[cut+1])
        low_t = [t[i] for i in range(n) if x[i] <= thr]
        high_t = [t[i] for i in range(n) if x[i] > thr]
        prefix = low_t and high_t and max(low_t) < min(high_t)
        low_span = (max(low_t)-min(low_t)) if low_t else 0.0
        med_ratio = math.exp(med([x[i] for i in range(n) if x[i] > thr])-med([x[i] for i in range(n) if x[i] <= thr]))
        if not (prefix and len(low_t) >= 15 and low_span >= 14 and med_ratio < 10):
            act = [x[i] > thr for i in range(n)]
    at = [t[i] for i in range(n) if act[i]]
    if len(at) < 15 or (at and at[-1]-at[0] < 14):
        return "insufficient_data", None
    # --- recurring operating levels: shift low mode up to high mode if interleaved ---
    ai0 = [i for i in range(n) if act[i]]
    if len(ai0) >= 20:
        srt = sorted(x[i] for i in ai0); m = len(srt)
        bg2 = 0.35; cut2 = None
        for k in range(m-1):
            if k+1 >= 0.15*m and m-k-1 >= 0.15*m and srt[k+1]-srt[k] > bg2:
                bg2 = srt[k+1]-srt[k]; cut2 = k
        if cut2 is not None:
            thr2 = 0.5*(srt[cut2]+srt[cut2+1])
            lo_i = [i for i in ai0 if x[i] <= thr2]; hi_i = [i for i in ai0 if x[i] > thr2]
            tmid = 0.5*(t[ai0[0]]+t[ai0[-1]])
            inter = (any(t[i] < tmid for i in lo_i) and any(t[i] >= tmid for i in lo_i)
                     and any(t[i] < tmid for i in hi_i) and any(t[i] >= tmid for i in hi_i))
            trans = sum(1 for a_, b_ in zip(ai0, ai0[1:]) if (x[a_] <= thr2) != (x[b_] <= thr2))
            if inter and trans >= 6:
                shift = med([x[i] for i in hi_i])-med([x[i] for i in lo_i])
                x = [x[i]+shift if (act[i] and x[i] <= thr2) else x[i] for i in range(n)]
    # --- glitch mask on active points (isolated, neighbours agree) ---
    ai = [i for i in range(n) if act[i]]
    gl = set()
    for pos, i in enumerate(ai):
        if pos == 0 or pos == len(ai)-1: continue
        p, q = ai[pos-1], ai[pos+1]
        if t[i]-t[p] <= 14 and t[q]-t[i] <= 14:
            if abs(x[i]-x[p]) > 0.9 and abs(x[i]-x[q]) > 0.9 and abs(x[p]-x[q]) < 0.35:
                gl.add(i)
    pt = [t[i] for i in ai if i not in gl]
    px = [x[i] for i in ai if i not in gl]
    if len(pt) < 8:
        return "insufficient_data", None
    # --- time bins, upper-quantile level (tracks high operating level) ---
    span = pt[-1]-pt[0]
    width = max(1.5, span/40.0)
    bins = {}
    for tt, xx in zip(pt, px):
        bins.setdefault(int((tt-pt[0])/width), []).append((tt, xx))
    bx, by, bw = [], [], []
    for b in sorted(bins):
        pts = bins[b]
        bx.append(med([p[0] for p in pts]))
        by.append(qtl([p[1] for p in pts], 0.7) if len(pts) >= 3 else med([p[1] for p in pts]))
        bw.append(min(len(pts), 4))
    B = len(bx)
    if B < 6:
        return "no_change", None
    diffs = [by[i+1]-by[i] for i in range(B-1)]
    sigma = 1.4826*med([abs(d-med(diffs)) for d in diffs])/math.sqrt(2) if diffs else 0.05
    sigma = min(max(sigma, 0.015), 0.5)
    thr_eff = max(0.14, min(3.5*sigma, 0.42))
    base_all = wmed(by, bw)
    s0 = sse_const(by, bw, base_all)
    # --- step / rise / spike model search on bins ---
    best_step = None
    for s in range(2, B-1):
        pre = wmed(by[:s], bw[:s]); post = wmed(by[s:], bw[s:])
        if post <= pre: continue
        sc = sse_const(by[:s], bw[:s], pre) + sse_const(by[s:], bw[s:], post)
        if best_step is None or sc < best_step[0]: best_step = (sc, s, pre, post)
    best_rise = None
    for s in range(2, B-1):
        pre = wmed(by[:s], bw[:s]); x0 = bx[s]
        num = sum(bw[i]*(bx[i]-x0)*(by[i]-pre) for i in range(s, B))
        den = sum(bw[i]*(bx[i]-x0)**2 for i in range(s, B))
        if den <= 0: continue
        slope = num/den
        if slope <= 0: continue
        sc = sse_const(by[:s], bw[:s], pre) + sum(bw[i]*hub(by[i]-pre-slope*(bx[i]-x0)) for i in range(s, B))
        if best_rise is None or sc < best_rise[0]: best_rise = (sc, s, pre, slope)
    best_spike = None
    for s in range(2, B-2):
        pre = wmed(by[:s], bw[:s])
        for e in range(s+1, B-1):
            mid = wmed(by[s:e], bw[s:e]); post = wmed(by[e:], bw[e:])
            if mid <= pre + thr_eff or post >= mid - 0.4*thr_eff: continue
            sc = (sse_const(by[:s], bw[:s], pre) + sse_const(by[s:e], bw[s:e], mid)
                  + sse_const(by[e:], bw[e:], post))
            if best_spike is None or sc < best_spike[0]: best_spike = (sc, s, e, pre, mid, post)
    label = None; onset_bin = None; rec_bin = None
    step_eff = (best_step[3]-best_step[2]) if best_step else 0.0
    if best_spike is not None:
        sc, s, e, pre, mid, post = best_spike
        pre_loc = wmed(by[max(0, s-6):s], bw[max(0, s-6):s])
        eff = mid-pre_loc; rec = (mid-post)/eff if eff > 0 else 0.0
        step_sc = best_step[0] if best_step else s0
        if eff >= thr_eff and rec >= 0.55 and post-pre_loc <= 0.45*eff and sc < step_sc:
            label = "spike_recovery"; onset_bin = s; rec_bin = e
    if label is None and best_step is not None and step_eff >= thr_eff and best_step[0] < 0.92*s0:
        sc, s, pre, post = best_step
        label = "step_stable"; onset_bin = s
        # rise vs step: rise-model segment thirds keep climbing (ramp-step flattens late)
        if best_rise is not None:
            rsc, rs, rpre, rslope = best_rise
            rpost = list(range(rs, B))
            if len(rpost) >= 6 and rslope*(bx[-1]-bx[rs]) >= thr_eff and rsc < 0.75*sc:
                t1 = rs + len(rpost)//3; t2 = rs + 2*len(rpost)//3
                e1 = wmed(by[rs:t1], bw[rs:t1]); e2 = wmed(by[t1:t2], bw[t1:t2]); e3 = wmed(by[t2:], bw[t2:])
                reff = e3-rpre
                if (e2-e1 >= max(0.06, 0.12*reff) and e3-e2 >= max(0.06, 0.12*reff)
                        and e3-e1 >= max(thr_eff, 0.4*reff)):
                    label = "sustained_rise"; onset_bin = rs
    onset = None
    if label is not None:
        x0 = bx[onset_bin]
        lo_t, hi_t = (x0-8, x0+25) if label == "sustained_rise" else (x0-12, x0+12)
        cand = [i for i in range(3, len(pt)-2) if lo_t <= pt[i] <= hi_t]
        if not cand:
            cand = list(range(3, len(pt)-2))
        best_i = None; best_sc = None
        rec_t = bx[rec_bin] if (label == "spike_recovery" and rec_bin is not None) else None
        for i in cand:
            pre_lev = med(px[:i])
            if label == "spike_recovery":
                seg = [px[j] for j in range(i, len(pt)) if rec_t is None or pt[j] < rec_t+width]
                if len(seg) < 2: continue
                post_lev = med(seg)
                sc = sum(hub(z-pre_lev) for z in px[:i]) + sum(hub(z-post_lev) for z in seg)
            elif label == "sustained_rise":
                pre_lev = med(px[max(0, i-15):i])
                us = [pt[j]-pt[i] for j in range(i, len(pt))]
                s2 = sum(u*u for u in us); s3 = sum(u**3 for u in us); s4 = sum(u**4 for u in us)
                y1 = sum(u*(px[i+k]-pre_lev) for k, u in enumerate(us))
                y2 = sum(u*u*(px[i+k]-pre_lev) for k, u in enumerate(us))
                det = s2*s4-s3*s3
                if det == 0: continue
                a_ = (y1*s4-y2*s3)/det; b_ = (s2*y2-s3*y1)/det
                if pre_lev+a_*us[-1]+b_*us[-1]**2 <= pre_lev+thr_eff: continue
                sc = (sum(hub(z-pre_lev) for z in px[max(0, i-15):i])
                      + sum(hub(px[i+k]-pre_lev-a_*u-b_*u*u) for k, u in enumerate(us)))
            else:
                post_lev = med(px[i:])
                sc = sum(hub(z-pre_lev) for z in px[:i]) + sum(hub(z-post_lev) for z in px[i:])
            if best_sc is None or sc < best_sc: best_sc = sc; best_i = i
        if best_i is not None:
            onset = 0.5*(pt[best_i-1]+pt[best_i])
        else:
            onset = x0
        onset = min(max(onset, t[0]), t[-1])
        if label == "spike_recovery":
            pre_lev = med([px[j] for j in range(len(pt)) if pt[j] < onset])
            elev = [(pt[j], px[j]) for j in range(len(pt)) if pt[j] >= onset and px[j] > pre_lev+thr_eff]
            if len(elev) < 3 or (elev and elev[-1][0]-elev[0][0] < 2.5):
                label = None; onset = None
            else:
                prev_t = max([pt[j] for j in range(len(pt)) if pt[j] < elev[0][0]], default=None)
                seg = [z for z in elev if z[0] <= elev[0][0]+10]
                if (prev_t is not None and elev[0][0]-prev_t >= 4 and seg[-1][0]-seg[0][0] < 7
                        and seg[0][1] >= max(z[1] for z in seg)-0.05 and seg[-1][1] < seg[0][1]-0.15):
                    label = None; onset = None
    # --- confirmation + Rule C ---
    def confirmed(on):
        pre_c = sum(1 for z in at if z < on); post_c = sum(1 for z in at if z >= on)
        pre_s = (max([z for z in at if z < on])-min([z for z in at if z < on])) if pre_c >= 2 else 0.0
        post_s = (max([z for z in at if z >= on])-min([z for z in at if z >= on])) if post_c >= 2 else 0.0
        return pre_c >= 6 and pre_s >= 9 and post_c >= 7 and post_s >= 13, post_c, post_s
    if label is not None and onset is not None:
        ok, post_c, post_s = confirmed(onset)
        if ok:
            return label, onset
    # Rule C: clear departure only at the very end, 2-5 elevated readings
    for k in range(2, 6):
        if len(pt) <= k+5: break
        tail_x = px[-k:]; tail_t = pt[-k:]; pre_x = px[:-k]; pre_t = pt[:-k]
        if len(pre_x) < 6 or pre_t[-1]-pre_t[0] < 10: continue
        base = qtl(pre_x[-40:], 0.7)
        if min(tail_x) <= base+thr_eff: continue
        if med(pre_x[-5:]) > base+0.7*thr_eff: continue
        pre_full = [z for z in at if z < tail_t[0]]
        if not pre_full: continue
        if at[-1] - 0.5*(pre_full[-1]+tail_t[0]) >= 7: continue
        early = px[:max(6, int(0.6*len(px)))]
        if max(early) >= min(tail_x)-0.05 and qtl(early, 0.7) >= base+0.7*thr_eff: continue
        if tail_t[0]-pre_full[-1] >= 5 and tail_x[-1] < tail_x[0]-0.1: continue
        return "insufficient_data", None
    if label is not None and onset is not None:
        ok, post_c, post_s = confirmed(onset)
        if post_s >= 10 and post_c >= 6:
            return label, onset
        return "no_change", None
    return "no_change", None

def main():
    ind = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outd = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(outd, exist_ok=True)
    for name in sorted(os.listdir(ind)):
        if not name.endswith(".in"): continue
        with open(os.path.join(ind, name), encoding="utf-8") as f:
            d = json.loads(f.read().strip().splitlines()[0])
        label, onset = classify(d["timestamps"], d["values"])
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(outd, name[:-3]+".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps(out)+"\n")

if __name__ == "__main__":
    main()
