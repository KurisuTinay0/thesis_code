import numpy as np
from numpy.linalg import eigh

def get_k(y,X,Kmax = 12):
    # Error checking
    if Kmax < 2 or not float(Kmax).is_integer():
        raise ValueError("invalid Kmax: Kmax must be an integer and not smaller than 2")
    
    # P predictors
    p = X.shape[0]
    # T time periods
    T = X.shape[1]

    #PCA decomposition
    cov_matrix = X.T @ X
    eig_vals, eig_vecs = eigh(cov_matrix)  # eigenvalues and eigen

    #sort by eigenvalues in descending order
    idx = np.argsort(eig_vals)[::-1]
    eig_vals = eig_vals[idx]
    eig_vecs = eig_vecs[:, idx]

    def loss_function(k):
        # loss function
        hFF = eig_vecs[:, :k] * np.sqrt(T)
        hBB = X @ hFF / T

        # Calculate loss
        X_recon = hBB @ hFF.T
        loss = np.linalg.norm(X - X_recon, 'fro')**2 / (p * T)

        # Calculate penalty term
        temp = (p + T) / (p * T)
        penn = k * temp * np.log(1 / temp)

        return np.log(loss) + penn

    # Evaluate loss for k from 2 to Kmax
    Klist = list(range(2, Kmax + 1))
    loss = [loss_function(k) for k in Klist]
    Kop = Klist[np.argmin(loss)]

    return Kop