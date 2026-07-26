import numpy as np

# data generate process
def DGP(pp, TT, DGPpara):
    KK = DGPpara['KK']
    sig_UU = DGPpara['sig_UU']
    
    FF = np.zeros((TT, KK))
    FF_tr = np.zeros(KK)

    for tr in range(50):
        FF_tr = 0.3 * FF_tr + np.random.normal(0, 1, KK)
    FF[0, :] = FF_tr
    
    for iT in range(1, TT):
        FF[iT, :] = 0.3 * FF[iT-1, :] + 0.95 * np.random.normal(0, 1, KK)
    
    BB = np.zeros((pp, KK))
    for iK in range(KK):
        BB[:, iK] = np.random.uniform(-1, 2, pp)
    
    UU = np.zeros((pp, TT))
    UU_tr = np.zeros(pp)
    
    for tr in range(50):
        UU_tr = 0.5 * UU_tr + sig_UU * np.random.normal(0, 1, pp)
    UU[:, 0] = UU_tr
    
    for iT in range(1, TT):
        UU[:, iT] = 0.5 * UU[:, iT-1] + sig_UU * np.random.normal(0, 1, pp)
    
    XX = np.zeros((pp, TT))
    for iT in range(TT):
        XX[:, iT] = BB @ FF[iT, :] + UU[:, iT]
    
    res = {}
    res['FF'] = FF
    res['BB'] = BB
    res['XX'] = XX
    res['UU'] = UU
    
    return res

def slav(x, y, yunit):
    # Slice Average 
    n = x.shape[0]
    p = x.shape[1]
    nslice = len(yunit)
    xgy = np.zeros((nslice, p))
    
    for i in range(nslice):
        mask = (y == yunit[i])
        if np.sum(mask) > 0:
            xgy[i, :] = np.mean(x[mask, :], axis=0)
    
    return xgy

def slprob(y, yunit):
    #Slice Proportions 
    n = len(y)
    nslice = len(yunit)
    out = np.zeros(nslice)
    
    for i in range(nslice):
        out[i] = np.sum(y == yunit[i]) / n
    
    return out

def discretize(y, yunit):
    #Discretize 
    n = len(y)
    nsli = len(yunit)
    
    y = np.asarray(y).flatten()

    # Add small noise to avoid ties
    y_scale = np.std(y)
    y_scale = y_scale if y_scale > 0 else 1.0
    y_noisy = y + 1e-8 * y_scale * np.random.normal(0, 1, n)
    
    # Sort the noisy values and determine slice boundaries
    yord = np.sort(y_noisy)
    nwith = n // nsli  # Number of observations per slice
    
    divpt = np.zeros(nsli - 1)
    for i in range(nsli - 1):
        divpt[i] = yord[(i + 1) * nwith]
    
    # Assign slice labels based on the boundaries
    y1 = np.zeros(n, dtype=int)
    
    # First slice
    y1[y_noisy < divpt[0]] = 1
    
    # Middle slices
    for i in range(1, nsli - 1):
        mask = (y_noisy >= divpt[i-1]) & (y_noisy < divpt[i])
        y1[mask] = i + 1
    
    # Last slice
    y1[y_noisy >= divpt[nsli-2]] = nsli
    
    return y1

def sir_cov(x, y, discretization=True, nslices=10):
    # sliced inverse regression
    if discretization:
        yunit = np.arange(1, nslices + 1)
        ydis = discretize(y, yunit)
    else:
        yunit = np.unique(y)
        ydis = y
    
    # xgy: nslice * p, slice average of x
    xgy = slav(x, ydis, yunit)
    prob = slprob(ydis, yunit)
    
    # x：T*p, time period * number of variables 
    # out: p*p, covariance matrix of E(x|y)
    p = x.shape[1]
    out = np.zeros((p, p))
    nslice = len(yunit)
    
    for i in range(nslice):
        out += prob[i] * np.outer(xgy[i, :], xgy[i, :])
    
    return out