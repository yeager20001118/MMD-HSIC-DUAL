import numpy as np
import torch
from .utils_MMD_DUAL import *

def train_MMD_DUAL(X_train, Y_train, rs, N_epoch=1000, batch_size=100, learning_rate=0.0005, n_bandwidth=[10,10], reg=1e-8, way=['Agg', 'Fuse'], is_cov=True):
    device = check_device()
    np.random.seed(rs)
    torch.manual_seed(rs)

    X_train, Y_train = X_train.to(device, dtype=torch.float32), Y_train.to(device, dtype=torch.float32)

    with torch.no_grad():
        k_b_pair = generate_kernel_bandwidth(
            n_bandwidth, X_train, Y_train, way)
    
    model_DUAL = DUAL(X_train, Y_train, n_bandwidth, k_b_pair, reg, is_cov).to(device, dtype=torch.float32)
    if is_cov:
        model_DUAL.train_kernel(N_epoch, batch_size, learning_rate)
    with torch.no_grad():
        model_DUAL.U_tr = model_DUAL.compute_U_stats()
        model_DUAL.L_tr = torch.inverse(sqrtm(model_DUAL.compute_Sigma()))
        model_DUAL.F_tr = torch.sign(model_DUAL.L_tr @ model_DUAL.U_tr)
        model_DUAL.X = None
        model_DUAL.Y = None

    return model_DUAL

def TST_MMD_DUAL(X_test, Y_test, rs, n_per=100, alpha=0.05, is_wild=True, model_DUAL=None):
    device = check_device()
    np.random.seed(rs+10086)
    torch.manual_seed(rs+10086)

    X_test, Y_test = X_test.to(device, dtype=torch.float32), Y_test.to(device, dtype=torch.float32)

    model_DUAL.eval()
    with torch.no_grad():
        if is_wild:
            p_value, _, _ = model_DUAL.test_bootstrap(X_test, Y_test, n_te=min(len(X_test), len(Y_test)), n_per=n_per)
        else:
            p_value, _, _ = model_DUAL.test_permutation(X_test, Y_test, n_te=min(len(X_test), len(Y_test)), n_per=n_per)
        return p_value < alpha