import torch
from torch.autograd import Function
import numpy as np
import torch.nn as nn
import scipy

def check_device():
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    return device

class MatrixSquareRoot(Function):
    """Square root of a positive definite matrix.
    NOTE: matrix square root is not differentiable for matrices with
          zero eigenvalues.
    """
    @staticmethod
    def forward(ctx, input):
        m = input.detach().cpu().numpy().astype(np.float_)
        sqrtm = torch.from_numpy(scipy.linalg.sqrtm(m).real).to(input)
        ctx.save_for_backward(sqrtm)
        return sqrtm
    @staticmethod
    def backward(ctx, grad_output):
        grad_input = None
        if ctx.needs_input_grad[0]:
            sqrtm, = ctx.saved_tensors
            sqrtm = sqrtm.data.cpu().numpy().astype(np.float_)
            gm = grad_output.data.cpu().numpy().astype(np.float_)
            grad_sqrtm = scipy.linalg.solve_sylvester(sqrtm, sqrtm, gm)
            grad_input = torch.from_numpy(grad_sqrtm).to(grad_output)
        return grad_input
sqrtm = MatrixSquareRoot.apply

class DUAL(nn.Module):
    def __init__(self, X, Y, n_bandwidth, k_b_pair, reg=1e-5, is_cov=True):
        super(DUAL, self).__init__()
        self.X = X
        self.Y = Y
        self.k_b_pair = k_b_pair
        self.kernels = [pair[0] for pair in k_b_pair]
        self.bandwidths = nn.ParameterList()
        self.n_bandwidth = n_bandwidth
        self.is_cov = is_cov
        self.device = X.device
        self.reg = reg
        self.U_tr = None
        self.L_tr = None
        self.F_tr = None
        
        for _, bandwidth in k_b_pair:
            self.bandwidths.append(nn.Parameter(bandwidth.clone()))

    def forward():
        pass

    def compute_U_stats(self, X_test=None, Y_test=None, n_per=None, is_wild=False):
        device = self.device

        if X_test is not None and Y_test is not None:
            Z = torch.cat([X_test, Y_test], dim=0).to(device)
            n, m = len(X_test), len(Y_test)
        else:
            Z = torch.cat([self.X, self.Y], dim=0).to(device)
            n, m = len(self.X), len(self.Y)

        dist = torch.cdist(Z, Z, p=2)
        n_b = len(self.bandwidths)
        
        U = []  # U.size() = (c, 1) column vector
        U_b = []  # U_b.size() = (c, n_per)

        if is_wild and n_per is not None:
            B = torch.randint(0, 2, (n_per, n), dtype=torch.float).to(
                device) * 2.0 - 1.0
            B = torch.einsum('bi,bj->bij', B, B)
            
        for i in range(n_b):
            K = kernel_matrix(self.kernels[i], self.bandwidths[i], dist=dist)
            mmd = mmd_u(K, n, m=m)
            if is_wild:
                mmd, h_matrix = mmd_u(K, n, m, need_h=True)
            U.append(mmd)
            if n_per is not None:
                if is_wild:
                    mmd_b = torch.sum(B*h_matrix, dim=(1, 2)) / (n * (n - 1))
                    U_b.append(mmd_b)
                else:
                    mmd_per = fast_perm(K, n, m, n_per, device)
                    U_b.append(mmd_per)

        U = torch.stack(U)
        if n_per is not None:
            U_b = torch.stack(U_b)  # U_b.size() = (c, n_per) matrix
            return U.unsqueeze(1), U_b

        return U.unsqueeze(1)

    def compute_Sigma(self, X_test=None, Y_test=None):
        device = self.device
        n_b = len(self.bandwidths)    
        if not self.is_cov:
            return torch.eye(n_b).to(device, torch.float32)
        
        if X_test is not None and Y_test is not None:
            n = min(len(X_test), len(Y_test))
            m = len(Y_test)
            Z = torch.cat([X_test[:n], Y_test[:n]], dim=0)
        else:
            n = min(len(self.X), len(self.Y))
            m = len(self.Y)
            Z = torch.cat([self.X[:n], self.Y[:n]], dim=0)
        
        indices = torch.randperm(Z.size(0), device=Z.device)
        Z_null = Z[indices]
        
        dist = torch.cdist(Z_null, Z_null, p=2)
        Sigma = torch.zeros(n_b, n_b).to(device, torch.float32)
        C = self.get_C(2, Z_null.size(0))
        for i in range(n_b):
            for j in range(i, n_b):
                K1 = kernel_matrix(self.kernels[i], self.bandwidths[i], dist=dist)
                _, h_matrix1 = mmd_u(K1, n, m, need_h=True)
                K2 = kernel_matrix(self.kernels[j], self.bandwidths[j], dist=dist)
                _, h_matrix2 = mmd_u(K2, n, m, need_h=True)

                mask = torch.triu(torch.ones(n, n), diagonal=1).to(device)

                Sigma[i, j] = C * (h_matrix1 * h_matrix2 * mask).sum()
                Sigma[j, i] = Sigma[i, j]
                
        return Sigma + self.reg * torch.eye(n_b).to(device, torch.float32)
        
    def get_C(self, m, n):
        import math
        return (
            (n**2)
            / (math.comb(n, m))
            * math.comb(m, 2)
            * math.comb(n - m, m - 2)
            / (math.comb(n - 2, m - 2) ** 2)
            / math.comb(n, 2)
        )

    def get_kernel_bandwidth_pairs(self):
        k_b_pair = [(kernel, bandwidth)
                    for kernel, bandwidth in zip(self.kernels, self.bandwidths)]
        print(k_b_pair)
        return k_b_pair

    def check_requires_grad(self):
        # print("Method 1: Check each parameter's requires_grad attribute")
        for name, param in self.named_parameters():
            print(f"{name}: requires_grad={param.requires_grad}, shape={param.shape}")

    def train_kernel(self, N_epoch, batch_size, learning_rate):
        print(self.parameters)
        optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate)
        n = self.X.size(0)
        batch_size = min(n, batch_size)
        batches=n//batch_size
        with torch.no_grad():
            U = self.compute_U_stats()
            Sigma = self.compute_Sigma()
            T = n**2 * U.T @ torch.inverse(Sigma) @ U
            print(f"Epoch 0: T = {T.item()}")
            
        for epoch in range(N_epoch):
            indices = torch.randperm(n)
            X = self.X[indices]
            indices = torch.randperm(n)
            Y = self.Y[indices]
            for idx in range(batches):
                if n - idx*batch_size < batch_size:
                    break
                optimizer.zero_grad()
                U = self.compute_U_stats(X_test=X[idx*batch_size:idx*batch_size+batch_size], Y_test=Y[idx*batch_size:idx*batch_size+batch_size])
                Sigma = self.compute_Sigma(X_test=X[idx*batch_size:idx*batch_size+batch_size], Y_test=Y[idx*batch_size:idx*batch_size+batch_size])
                T = batch_size**2 * U.T @ torch.inverse(Sigma) @ U
                loss = - T
                loss.backward(retain_graph=True)
                optimizer.step()
            if (epoch+1) % 100 == 0:
                with torch.no_grad():
                    U = self.compute_U_stats()
                    Sigma = self.compute_Sigma()
                    T = n**2 * U.T @ torch.inverse(Sigma) @ U
                    print(f"Epoch {epoch+1}: T = {T.item()}")
            # uncomment this when using mahalanobis kernel
            # if (epoch + 1) % 100 == 0:
            #     with torch.no_grad():
            #         for i in range(len(self.M_matrix)):
            #             eigvalues, eigvectors = torch.linalg.eig(self.M_matrix[i])
            #             eigvalues = torch.max(eigvalues.real, torch.tensor(1e-5).to(check_device(), torch.float))
            #             eigvectors = eigvectors.real
            #             eigvectors = eigvectors.t().reshape(eigvectors.shape[0], -1, eigvectors.shape[1])
            #             self.M_matrix[i] = eigvalues[0] * eigvectors[0].t() * eigvectors[0]
            #             for j in range(1, len(eigvalues)):
            #                 self.M_matrix[i] += eigvalues[j] * eigvectors[j] * eigvectors[j].t()
            #         for i in range(len(self.M_matrix_rep)):
            #             eigvalues, eigvectors = torch.linalg.eig(self.M_matrix_rep[i])
            #             eigvalues = torch.max(eigvalues.real, torch.tensor(1e-5).to(check_device(), torch.float))
            #             eigvectors = eigvectors.real
            #             eigvectors = eigvectors.t().reshape(eigvectors.shape[0], -1, eigvectors.shape[1])
            #             self.M_matrix_rep[i] = eigvalues[0] * eigvectors[0].t() * eigvectors[0]
            #             for j in range(1, len(eigvalues)):
            #                 self.M_matrix_rep[i] += eigvalues[j] * eigvectors[j] * eigvectors[j].t()

    def test_bootstrap(self, X_test, Y_test, n_te, n_per):
        U_te, U_b = self.compute_U_stats(X_test=X_test, Y_test=Y_test, n_per=n_per, is_wild=True)
        L_te = self.L_tr

        half_te = L_te @ U_te
        half_te_b = L_te @ U_b

        F_te = torch.sign(half_te)
        F_te_b = torch.sign(half_te_b)

        F = F_te == self.F_tr
        F_b = F_te_b == self.F_tr

        T_obs = n_te**2 * torch.norm(F * half_te, p=2)**2
        T_b = n_te**2 * torch.norm(F_b * half_te_b, p=2, dim=0)**2
        p_value = torch.sum(T_b > T_obs) / n_per
        th = torch.sort(T_b)[0][int(n_per * 0.95)]

        return p_value, th, T_obs/(n_te**2*len(self.bandwidths))
    
    def test_permutation(self, X_test, Y_test, n_te, n_per):
        U_te, U_b = self.compute_U_stats(X_test=X_test, Y_test=Y_test, n_per=n_per, is_wild=False)
        # Sigma = self.compute_Sigma(X_test=X_test, Y_test=Y_test)
        # T_te = n_te**2 * U_te.T @ torch.inverse(Sigma) @ U_te
        # M = U_b.T @ torch.inverse(Sigma) @ U_b 
        # T_b = n_te**2 * torch.diag(M) 

        # p_value = torch.sum(T_b > T_te) / n_per
        # th = torch.sort(T_b)[0][int(n_per * 0.95)]

        # return p_value, th, T_te/(n_te**2*len(self.bandwidths))

        L_te = self.L_tr

        half_te = L_te @ U_te
        half_te_b = L_te @ U_b

        F_te = torch.sign(half_te)
        F_te_b = torch.sign(half_te_b)

        F = F_te == self.F_tr
        F_b = F_te_b == self.F_tr

        T_obs = n_te**2 * torch.norm(F * half_te, p=2)**2
        T_b = n_te**2 * torch.norm(F_b * half_te_b, p=2, dim=0)**2
        p_value = torch.sum(T_b > T_obs) / n_per
        th = torch.sort(T_b)[0][int(n_per * 0.95)]

        return p_value, th, T_obs/(n_te**2*len(self.bandwidths))

def kernel_matrix(kernel, bandwidth, dist=None):
    # Compute kernel matrix based on the specified kernel
    if "gaussian" in kernel.lower():
        # K_GAUSS(x,y) = exp(-||x-y||²/σ²)
        K = torch.exp(-torch.pow(dist, 2) / torch.pow(bandwidth, 2))
    elif "laplacian" in kernel.lower():
        # K_LAP(x,y) = exp(-||x-y||/σ)
        K = torch.exp(-dist / bandwidth)
    else:
        raise ValueError(
            f"Unknown kernel: {kernel}. Use 'gaussian' or 'laplacian' by default. \n Other kernels can be implemented by yourself in kernel_matrix function.")
    return K

def mmd_u(K, n, m, need_h=False):
    """
    Compute the unbiased MMD^2 statistic given the kernel matrix K, if m = n.
    """
    # Extract submatrices for XX, YY, and XY
    K_XX = K[:n, :n]
    K_YY = K[n:, n:]
    K_XY = K[:n, n:]
    # Ensure diagonal elements are zero for XX, YY
    K_XX = K_XX - torch.diag(torch.diag(K_XX))
    K_YY = K_YY - torch.diag(torch.diag(K_YY))
    # Remove diagonal from K_XY (where i=j)
    # K_XY[torch.arange(min(n, m)), torch.arange(min(n, m))] = 0
    mask = torch.ones_like(K_XY)                                                                                                            
    mask[torch.arange(min(n, m)), torch.arange(min(n, m))] = 0                                                                              
    K_XY = K_XY * mask 

    if need_h:
        h_matrix = K_XX + K_YY - K_XY - K_XY.t()
        # Calculate each term of the MMD_u^2
        mmd_u_squared = h_matrix.sum() / (n * (n - 1))
        return mmd_u_squared, h_matrix
    else:
        mmd_u_squared = (K_XX.sum() / (n * (n - 1))) + \
        (K_YY.sum() / (m * (m - 1))) - (2 * K_XY.sum() / (n * m))
        return mmd_u_squared
        

KERNEL_SET = ['gaussian', 'laplacian']
def generate_kernel_bandwidth(n_bandwidth, X, Y, way):
    assert set(way) <= {'Agg', 'Fuse'}
    k_b_pair = []
    Z = torch.cat([X, Y], dim=0)
    dist = torch.cdist(Z, Z, p=2)
    for i in range(len(n_bandwidth)):
        kernel = KERNEL_SET[i]
        if way[i] == 'Agg':
            bandwidths = get_bandwidth_agg(dist, n_bandwidth[i])
        elif way[i] == 'Fuse':
            bandwidths = get_bandwidth_fuse(dist, n_bandwidth[i])

        for b in bandwidths:
            k_b_pair.append((kernel, b))

    return k_b_pair

def get_bandwidth_agg(dist, n_bandwidth):
    device = dist.device
    median = torch.median(dist).to(device)
    # Compute power sequence
    bandwidths = [2 ** i * median for i in get_power_range(n_bandwidth)]
    return bandwidths

def get_power_range(n):
    if n % 2 == 0:
        # For even n, generate n numbers with 0.5 offset
        start = -(n-1)/2
        return [start + i for i in range(n)]
    else: 
        # For odd n, generate n numbers centered at 0
        start = -(n//2)
        return [start + i for i in range(n)]

def get_bandwidth_fuse(dist, n_bandwidth):
    median = torch.median(dist)
    dist = dist + (dist == 0) * median
    dd = torch.sort(dist)[0].view(-1)
    n = len(dd)
    idx_5 = int(torch.floor(torch.tensor(n * 0.05)).item())
    idx_95 = int(torch.floor(torch.tensor(n * 0.95)).item())
    lambda_min = dd[idx_5] / 2
    lambda_max = dd[idx_95] * 2
    bandwidths = torch.linspace(
        lambda_min, lambda_max, n_bandwidth).to(dist.device)
    return bandwidths

def fast_perm(K, n, m, n_per, device):
    perms = torch.stack([torch.randperm(n+m, device=device) for _ in range(n_per)])
                
    perm_X = perms[:, :n]  # Shape: (n_per, n)
    perm_Y = perms[:, n:]  # Shape: (n_per, m)
    
    # Vectorized submatrix extraction using advanced indexing
    # K_XX_perm: (n_per, n, n)
    K_XX_perm = K[perm_X.unsqueeze(-1), perm_X.unsqueeze(-2)]
    # K_YY_perm: (n_per, m, m) 
    K_YY_perm = K[perm_Y.unsqueeze(-1), perm_Y.unsqueeze(-2)]
    # K_XY_perm: (n_per, n, m)
    K_XY_perm = K[perm_X.unsqueeze(-1), perm_Y.unsqueeze(-2)]
    
    # Remove diagonal elements efficiently
    diag_mask_XX = torch.eye(n, device=device, dtype=torch.bool)
    diag_mask_YY = torch.eye(m, device=device, dtype=torch.bool)
    K_XX_perm[:, diag_mask_XX] = 0
    K_YY_perm[:, diag_mask_YY] = 0
    
    min_nm = min(n, m)
    if min_nm > 0:
        diag_indices = torch.arange(min_nm, device=device)
        K_XY_perm[:, diag_indices, diag_indices] = 0
    
    mmd_per = (K_XX_perm.sum(dim=(1,2)) / (n * (n - 1))) + \
                (K_YY_perm.sum(dim=(1,2)) / (m * (m - 1))) - \
                (2 * K_XY_perm.sum(dim=(1,2)) / (n * m))

    return mmd_per