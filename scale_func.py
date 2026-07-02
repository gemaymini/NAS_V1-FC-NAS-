import numpy as np
import copy

def myScaler(S_D,S_W,matrix,rates,channels):
    assert(S_D >=0 and S_W>=1)
    m = copy.deepcopy(matrix).tolist()
    r = copy.deepcopy(rates).tolist()
    c = copy.deepcopy(channels).tolist()
    # deep scale
    for s in range(S_D):
        m.append(m[-1])
        r.append(r[-1])
        c.append(c[-1]) 
    m,r,c = np.asarray(m),np.asarray(r),np.asarray(c)

    # width scale
    w = np.linspace(1,S_W,len(c))
    ret = []
    for w_,a in zip(w,c):
        a = int(a*w_)
        ret.append(a)
    c = ret

    return m,r,c