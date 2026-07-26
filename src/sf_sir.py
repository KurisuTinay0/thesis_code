import numpy as np
from scipy.linalg import eigh
from get_k import get_k
from sir_cov import sir_cov

#Python implementation of SF.SIR function (aligned with R source)
def sf_sir(y, X, K, L, newX=None, type="LM", discretization=True, nslices=10):
    # Default K
    if K == "default":
        K = get_k(y, X, 12)
    
    p = X.shape[0]  # P predictors
    T = X.shape[1]  # T time periods
    
    # Error checking
    if not isinstance(X, np.ndarray) or not isinstance(y, np.ndarray):
        raise ValueError("X and y must be numpy arrays")
    if y.shape[0] != X.shape[1]:
        raise ValueError("X must be a P by T matrix and y must be a T by 1 matrix")
    if newX is not None:
        if not isinstance(newX, np.ndarray) or newX.shape[0] != p:
            raise ValueError("new predictors must be a vector containing p entries")
    if L > K or L < 1 or not float(L).is_integer():
        raise ValueError("invalid L: L must be an integer and must be not smaller than 1 and not greater than K")
    if not isinstance(K, (int, np.integer)):
        raise ValueError("invalid K: try K = 'default'")
    if K < 1 or not float(K).is_integer():
        raise ValueError("invalid K: K must be an integer and not smaller than 1")
    maxi = max(L, 2)
    if nslices < maxi or not float(nslices).is_integer():
        raise ValueError("invalid nslices: nslices must be an integer and >= max{L,2} is required")
    if type not in ["LM", "LLM"]:
        raise ValueError("type must be one of 'LM' and 'LLM'")
    
    # in sample prediction
    if newX is None:
        # get eigen values and eigen vectors
        cov_matrix = X.T @ X
        eig_vals, eig_vecs = eigh(cov_matrix)
        
        idx = np.argsort(eig_vals)[::-1]
        eig_vals = eig_vals[idx]
        eig_vecs = eig_vecs[:, idx]
        
        # get the first K eigen vectors
        hFF = eig_vecs[:, :K] * np.sqrt(T)
        hFF_cov = sir_cov(hFF[:-1, :], y[:-1], discretization, nslices)
        eig_vals_phi, eig_vecs_phi = eigh(hFF_cov)
        
        idx_phi = np.argsort(eig_vals_phi)[::-1]
        Phi_h = eig_vecs_phi[:, idx_phi[:L]]
        
        Predictor = hFF @ Phi_h

        # linear model
        if type == "LM":
            def SF_lm_forecasting_is(yy, Pred):
                T0 = len(yy)
                xtemp = Pred[:(T0-1), :]
                ytemp = yy[:(T0-1)]
                # linear regression to get beta
                beta = np.linalg.lstsq(xtemp, ytemp, rcond=None)[0]
                hy = Pred[T0-1, :] @ beta
                return hy
            
            return round(float(SF_lm_forecasting_is(y, Predictor)), 4)
            
    # out of sample prediction
    else:
        #cX: shape (TT+1, P)，data matrix 
        #cov_matrix: shape (P, P)，covariance matrix of cX
        #PCA
        cX = np.column_stack([X, newX])
        cov_matrix = cX.T @ cX
        eig_vals, eig_vecs = eigh(cov_matrix)
        idx = np.argsort(eig_vals)[::-1]
        eig_vals = eig_vals[idx]
        eig_vecs = eig_vecs[:, idx]
        hFF = eig_vecs[:, :K] * np.sqrt(T + 1)   # shape (T + 1, K)

        # SIR and PCA
        hFF_cov = sir_cov(hFF[:-1, :], y, discretization, nslices)
        eig_vals_phi, eig_vecs_phi = eigh(hFF_cov)
        idx_phi = np.argsort(eig_vals_phi)[::-1]
        Phi_h = eig_vecs_phi[:, idx_phi[:L]]

        # generate predictor for linear model
        Predictor = hFF @ Phi_h   # shape (T + 1, L)

        # linear model
        if type == "LM":
            def SF_lm_forecasting_os(yy, Pred):
                T0 = len(yy)
                beta = np.linalg.lstsq(Pred[:T0, :], yy[:T0], rcond=None)[0]
                return Pred[T0, :] @ beta
            return round(float(SF_lm_forecasting_os(y, Predictor)), 4)