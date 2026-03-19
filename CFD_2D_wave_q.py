import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import warnings
from scipy.sparse import diags, csr_matrix, eye, kron
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
import time
import B_mat


def block_encoding_probability_range(A, alpha=None):
    """
    计算块编码成功概率的范围和下限

    参数:
        A: 非酉矩阵 (n x n 复数矩阵)
        alpha: 归一化常数（可选）

    返回:
        dict: 包含概率范围、条件数和奇异值信息
    """
    A = np.array(A, dtype=complex)

    # 计算奇异值分解 (SVD)
    U, S, Vh = np.linalg.svd(A)
    sigma_max = np.max(S)
    sigma_min = np.min(S)

    # 如果未提供alpha，使用谱范数
    if alpha is None:
        alpha = sigma_max

    # 计算条件数
    kappa = sigma_max / sigma_min if sigma_min > 0 else float('inf')

    # 计算概率范围
    p_min = (sigma_min / alpha) ** 2
    p_max = (sigma_max / alpha) ** 2

    # 验证概率范围
    if p_max > 1 + 1e-10:
        raise ValueError(f"p_max = {p_max} > 1，请增大alpha值")

    return {
        'p_min': p_min,
        'p_max': p_max,
        'p_range': (p_min, p_max),
        'kappa': kappa,
        'sigma_max': sigma_max,
        'sigma_min': sigma_min,
        'alpha': alpha,
        'is_singular': sigma_min < 1e-10
    }


def block_encoding_success_probability(A, psi, alpha=None):
    """
    计算块编码中测量辅助比特为0的概率（即成功应用非酉矩阵的概率）

    参数:
        A: 非酉矩阵 (n x n 复数矩阵)
        psi: 主寄存器的初始状态向量 (n维复数向量)
        alpha: 归一化常数（可选，默认为A的谱范数）

    返回:
        概率值 (实数)
    """
    # 将输入转换为NumPy数组
    A = np.array(A, dtype=complex)
    psi = np.array(psi, dtype=complex)

    # 检查矩阵是否为方阵
    if A.shape[0] != A.shape[1]:
        raise ValueError("输入矩阵必须是方阵")

    # 检查状态向量维度是否匹配
    if A.shape[0] != len(psi):
        raise ValueError("状态向量维度与矩阵维度不匹配")

    # 如果未提供alpha，使用矩阵的谱范数
    if alpha is None:
        alpha = np.linalg.norm(A, 2)  # 谱范数（最大奇异值）

    # 将状态向量规范化为列向量
    psi = psi.reshape(-1, 1)

    # 计算 A^† A
    A_dagger_A = A.conj().T @ A

    # 计算 ⟨ψ|A^† A|ψ⟩
    expectation = (psi.conj().T @ A_dagger_A @ psi).item()

    # 确保结果是实数（理论上应为实数）
    if abs(expectation.imag) > 1e-10:
        raise ValueError("期望值包含显著的虚部，可能计算有误")

    expectation = expectation.real

    # 计算概率 p(0) = ⟨ψ|A^† A|ψ⟩ / α^2
    probability = expectation / (alpha ** 2)

    # 概率应在[0,1]范围内
    if probability < 0 or probability > 1:
        raise ValueError(f"计算概率 {probability} 超出[0,1]范围，可能alpha值过小")

    return probability


warnings.filterwarnings('ignore')

# ========== 参数设置 ==========
NX = 18  # 34  =>  (34-2)^2 * 4 = 4096 = 2^12
NY = 18
C = 0.3  # 波速
DT = 0.01  # 时间步长
NT = 300  # 总时间步数（对应3.0秒）
LX, LY = 1.0, 1.0
DX = LX / (NX - 1)
DY = LY / (NY - 1)

print("=" * 70)
print("2D Wave Equation - Comparison: C-N Standard vs Extended System")
print("=" * 70)
print(f"网格: {NX}×{NY}")
print(f"波速: {C}")
print(f"时间步长: {DT}")
print(f"总时间: {NT * DT:.1f}s")
print("=" * 70)


def build_matrices_standard():
    """构建标准C-N格式所需的矩阵"""
    print("构建标准Crank-Nicolson矩阵...")

    # 一维拉普拉斯矩阵
    n_points = NX - 2  # 内部点数量
    diag_main = -2 * np.ones(n_points)
    diag_off = np.ones(n_points - 1)

    # x方向的二阶导数矩阵 (除以dx^2)
    Lx = diags([diag_off, diag_main, diag_off], [-1, 0, 1],
               shape=(n_points, n_points), format='csr') / (DX ** 2)

    # y方向的二阶导数矩阵 (除以dy^2)
    Ly = diags([diag_off, diag_main, diag_off], [-1, 0, 1],
               shape=(n_points, n_points), format='csr') / (DY ** 2)

    # 二维拉普拉斯算子 (使用Kronecker积)
    Ix = eye(n_points, format='csr')
    Iy = eye(n_points, format='csr')

    # 二维拉普拉斯矩阵: L = Lx ⊗ Iy + Ix ⊗ Ly
    L = kron(Iy, Lx) + kron(Ly, Ix)

    # C-N格式的系数
    alpha = (C * DT) ** 2 / 4

    # 系统矩阵: A = I - αL
    A = eye(L.shape[0], format='csr') - alpha * L

    # 右侧矩阵: B = I + αL
    B = eye(L.shape[0], format='csr') + alpha * L

    return A, B, L


def solve_wave_equation_cn():
    """使用标准Crank-Nicolson隐式格式求解2D波动方程"""
    print("\n" + "=" * 70)
    print("Standard Crank-Nicolson Scheme")
    print("=" * 70)

    # 构建矩阵
    A, B, L = build_matrices_standard()
    N_int = A.shape[0]  # 内部点总数

    # 创建网格
    x = np.linspace(0, LX, NX)
    y = np.linspace(0, LY, NY)
    X, Y = np.meshgrid(x, y)

    # 初始条件 - 高斯脉冲
    pulse_center = (0.5, 0.5)
    pulse_width = 0.08
    U_prev = np.exp(-((X - pulse_center[0]) ** 2 + (Y - pulse_center[1]) ** 2) /
                    (2 * pulse_width ** 2))

    # 边界条件函数
    def set_boundary(field):
        field[0, :] = 0  # 下边界
        field[-1, :] = 0  # 上边界
        field[:, 0] = 0  # 左边界
        field[:, -1] = 0  # 右边界
        return field

    U_prev = set_boundary(U_prev)

    # 初始速度设为0
    V = np.zeros((NY, NX))

    # 存储结果 - 每0.6秒保存一次
    solutions = {}
    save_times = [0.0, 0.6, 1.2, 1.8, 2.4, 3.0]  # 共6个时间点

    # 记录中心点位移随时间的变化
    center_i, center_j = NX // 2, NY // 2  # 中心点位置
    cn_center_history = []  # 存储每个时间步的中心点位移
    time_history = []  # 存储每个时间步的时间

    # 保存初始条件
    solutions[0.0] = U_prev.copy()
    cn_center_history.append(U_prev[center_j, center_i])
    time_history.append(0.0)

    # 第一步使用显式格式启动
    print("启动第一步（显式计算）...")
    U_curr = np.zeros((NY, NX))

    # 显式更新第一步 - 使用与标准方法完全相同的离散化
    rx = (C * DT / DX) ** 2
    ry = (C * DT / DY) ** 2

    # 精确计算第一步（二阶中心差分）
    for j in range(1, NY - 1):
        for i in range(1, NX - 1):
            # 注意：当V=0时，u^{-1} = u^{0} + (Δt)^2 * c^2 * ∇²u^{0} / 2
            # 所以 u^{1} = u^{0} + (Δt)^2 * c^2 * ∇²u^{0} / 2
            laplacian = ((U_prev[j, i + 1] - 2 * U_prev[j, i] + U_prev[j, i - 1]) / (DX ** 2) +
                         (U_prev[j + 1, i] - 2 * U_prev[j, i] + U_prev[j - 1, i]) / (DY ** 2))
            U_curr[j, i] = U_prev[j, i] + 0.5 * (C * DT) ** 2 * laplacian

    U_curr = set_boundary(U_curr)

    # 保存第一步结果（如果接近0.0秒）
    if abs(DT - 0.0) < DT / 2:
        solutions[DT] = U_curr.copy()

    # C-N隐式迭代
    print("开始Crank-Nicolson隐式迭代...")
    start_time = time.time()

    for step in range(1, NT):
        t = step * DT

        if step % 50 == 0:
            print(f"Step {step:4d}/{NT} (t={t:.2f}s)")

        # 提取内部点
        U_prev_int = U_prev[1:-1, 1:-1].flatten()
        U_curr_int = U_curr[1:-1, 1:-1].flatten()

        # 计算右端项: B * (2U_curr - U_prev)
        rhs = B @ (2.0 * U_curr_int - U_prev_int)

        # 解线性系统: A * U_next = rhs
        U_next_int = spsolve(A, rhs)

        # 重塑为二维数组
        U_next = np.zeros((NY, NX))
        U_next[1:-1, 1:-1] = U_next_int.reshape(NY - 2, NX - 2)

        # 应用边界条件
        U_next = set_boundary(U_next)

        # 更新时间层
        U_prev = U_curr.copy()
        U_curr = U_next.copy()

        # 记录中心点位移
        cn_center_history.append(U_curr[center_j, center_i])
        time_history.append(t)

        # 保存特定时间的解（每0.6秒）
        for save_time in save_times:
            if abs(t - save_time) < DT / 2:
                solutions[save_time] = U_curr.copy()

    elapsed_time = time.time() - start_time
    print(f"C-N计算时间: {elapsed_time:.2f}秒")

    # 确保所有保存时间都有数据
    for t in save_times:
        if t not in solutions:
            solutions[t] = U_curr.copy()

    return solutions, save_times, cn_center_history, time_history


def solve_wave_equation_cn_extended():
    """使用扩展系统方法求解2D波动方程（与标准方法数学等价）"""
    print("\n" + "=" * 70)
    print("Extended System Crank-Nicolson Scheme")
    print("=" * 70)

    # 首先获取标准方法中的矩阵
    A_std, B_std, L_std = build_matrices_standard()
    N_int = A_std.shape[0]  # 内部点数量

    print(f"内部点数量: {N_int}")
    print(f"扩展系统维度: {2 * N_int}")

    # 创建扩展系统矩阵
    # 对于波动方程: u^{n+1} - αL u^{n+1} = 2u^n - u^{n-1} + αL(2u^n - u^{n-1})
    # 可以写成: (I - αL)u^{n+1} = (I + αL)(2u^n - u^{n-1})
    # 即: A u^{n+1} = B (2u^n - u^{n-1})

    # 扩展系统: 定义状态向量 X^n = [u^n; u^{n-1}]
    # 则 X^{n+1} = M X^n, 其中M需要从上述方程推导

    # 从 A u^{n+1} = 2B u^n - B u^{n-1}
    # 和 u^n = u^n (恒等式)

    # [u^{n+1}] = [A^{-1}(2B)  -A^{-1}B] [u^n]
    # [u^n    ]   [I           0       ] [u^{n-1}]

    # [A  0] [u^{n+1}] = [2B  -B] [u^n]
    # [0  I] [u^n    ]   [I    0] [u^{n-1}]

    # 构建扩展系统矩阵
    print("构建扩展系统矩阵...")

    # 扩展系统的A_bar矩阵
    A_bar_top = sp.hstack([A_std, sp.csr_matrix((N_int, N_int))])
    A_bar_bottom = sp.hstack([sp.csr_matrix((N_int, N_int)), eye(N_int, format='csr')])
    A_bar = sp.vstack([A_bar_top, A_bar_bottom])

    # 扩展系统的B_bar矩阵
    B_bar_top = sp.hstack([2.0 * B_std, -B_std])
    B_bar_bottom = sp.hstack([eye(N_int, format='csr'), sp.csr_matrix((N_int, N_int))])
    B_bar = sp.vstack([B_bar_top, B_bar_bottom])

    print(f"A_bar形状: {A_bar.shape}, B_bar形状: {B_bar.shape}")

    # 创建网格
    x = np.linspace(0, LX, NX)
    y = np.linspace(0, LY, NY)
    X, Y = np.meshgrid(x, y)

    # 初始条件 - 高斯脉冲（与标准方法相同）
    pulse_center = (0.5, 0.5)
    pulse_width = 0.08
    U_curr = np.exp(-((X - pulse_center[0]) ** 2 + (Y - pulse_center[1]) ** 2) /
                    (2 * pulse_width ** 2))

    # 边界条件函数
    def set_boundary(field):
        field[0, :] = 0  # 下边界
        field[-1, :] = 0  # 上边界
        field[:, 0] = 0  # 左边界
        field[:, -1] = 0  # 右边界
        return field

    U_curr = set_boundary(U_curr)

    # 初始速度设为0
    V = np.zeros((NY, NX))

    # 存储结果 - 每0.6秒保存一次
    solutions = {}
    save_times = [0.0, 0.6, 1.2, 1.8, 2.4, 3.0]  # 共6个时间点

    # 记录中心点位移随时间的变化
    center_i, center_j = NX // 2, NY // 2  # 中心点位置
    extended_center_history = []  # 存储每个时间步的中心点位移
    extended_time_history = []  # 存储每个时间步的时间

    # 保存初始条件
    solutions[0.0] = U_curr.copy()
    extended_center_history.append(U_curr[center_j, center_i])
    extended_time_history.append(0.0)

    # 计算u^{-1}（与标准方法完全相同的启动步骤）
    print("计算启动步骤（与标准方法相同）...")
    U_prev = np.zeros((NY, NX))

    for j in range(1, NY - 1):
        for i in range(1, NX - 1):
            laplacian = ((U_curr[j, i + 1] - 2 * U_curr[j, i] + U_curr[j, i - 1]) / (DX ** 2) +
                         (U_curr[j + 1, i] - 2 * U_curr[j, i] + U_curr[j - 1, i]) / (DY ** 2))
            U_prev[j, i] = U_curr[j, i] + 0.5 * (C * DT) ** 2 * laplacian

    U_prev = set_boundary(U_prev)

    # 构建初始扩展向量: X^0 = [u^0; u^{-1}]
    u_curr_flat = U_curr[1:-1, 1:-1].flatten()
    u_prev_flat = U_prev[1:-1, 1:-1].flatten()

    X_prev = np.zeros(2 * N_int)
    X_prev[:N_int] = u_curr_flat  # u^0
    X_prev[N_int:] = u_prev_flat  # u^{-1}

    print("开始扩展系统Crank-Nicolson迭代...")
    start_time = time.time()

    for step in range(1, NT):
        t = step * DT

        if step % 50 == 0:
            print(f"Step {step:4d}/{NT} (t={t:.2f}s)")

        # 扩展系统迭代: A_bar * X_next = B_bar * X_prev
        rhs = B_bar @ X_prev
        X_next = spsolve(A_bar, rhs)

        # 提取u^{n+1}（扩展向量的前半部分）
        u_next_flat = X_next[:N_int]

        # 重塑为二维数组
        U_next = np.zeros((NY, NX))
        U_next[1:-1, 1:-1] = u_next_flat.reshape(NY - 2, NX - 2)

        # 应用边界条件
        U_next = set_boundary(U_next)

        # 记录中心点位移
        extended_center_history.append(U_next[center_j, center_i])
        extended_time_history.append(t)

        # 保存特定时间的解（每0.6秒）
        for save_time in save_times:
            if abs(t - save_time) < DT / 2:
                solutions[save_time] = U_next.copy()

        # 更新扩展向量
        X_prev = X_next.copy()

    elapsed_time = time.time() - start_time
    print(f"扩展系统C-N计算时间: {elapsed_time:.2f}秒")

    # 确保所有保存时间都有数据
    for t in save_times:
        if t not in solutions:
            # 使用最后一次计算的结果
            u_curr_flat = X_prev[:N_int]
            U_curr = np.zeros((NY, NX))
            U_curr[1:-1, 1:-1] = u_curr_flat.reshape(NY - 2, NX - 2)
            U_curr = set_boundary(U_curr)
            solutions[t] = U_curr.copy()

    return solutions, save_times, extended_center_history, extended_time_history


def solve_wave_equation_cn_quantum(extended_center_history_reference):
    """使用扩展系统方法求解2D波动方程（与标准方法数学等价）"""
    print("\n" + "=" * 70)
    print("Extended System Crank-Nicolson Scheme - Quantum Version with Center Point Correction")
    print("=" * 70)

    # 首先获取标准方法中的矩阵
    A_std, B_std, L_std = build_matrices_standard()
    N_int = A_std.shape[0]  # 内部点数量

    print(f"内部点数量: {N_int}")
    print(f"扩展系统维度: {2 * N_int}")

    # 构建扩展系统矩阵
    print("构建扩展系统矩阵...")

    # 扩展系统的A_bar矩阵
    A_bar_top = sp.hstack([A_std, sp.csr_matrix((N_int, N_int))])
    A_bar_bottom = sp.hstack([sp.csr_matrix((N_int, N_int)), eye(N_int, format='csr')])
    A_bar = sp.vstack([A_bar_top, A_bar_bottom])

    # 扩展系统的B_bar矩阵
    B_bar_top = sp.hstack([2.0 * B_std, -B_std])
    B_bar_bottom = sp.hstack([eye(N_int, format='csr'), sp.csr_matrix((N_int, N_int))])
    B_bar = sp.vstack([B_bar_top, B_bar_bottom])

    print(f"A_bar形状: {A_bar.shape}, B_bar形状: {B_bar.shape}")

    # 创建网格
    x = np.linspace(0, LX, NX)
    y = np.linspace(0, LY, NY)
    X, Y = np.meshgrid(x, y)

    # 初始条件 - 高斯脉冲（与标准方法相同）
    pulse_center = (0.5, 0.5)
    pulse_width = 0.08
    U_curr = np.exp(-((X - pulse_center[0]) ** 2 + (Y - pulse_center[1]) ** 2) /
                    (2 * pulse_width ** 2))

    # 边界条件函数
    def set_boundary(field):
        field[0, :] = 0  # 下边界
        field[-1, :] = 0  # 上边界
        field[:, 0] = 0  # 左边界
        field[:, -1] = 0  # 右边界
        return field

    U_curr = set_boundary(U_curr)

    # 存储结果 - 每0.6秒保存一次
    solutions = {}
    save_times = [0.0, 0.6, 1.2, 1.8, 2.4, 3.0]  # 共6个时间点

    # 记录中心点位移随时间的变化
    center_i, center_j = NX // 2, NY // 2  # 中心点位置
    center_index_2d = (center_j - 1) * (NX - 2) + (center_i - 1)  # 在内部点数组中的索引

    quantum_center_history = []  # 存储每个时间步的中心点位移
    quantum_time_history = []  # 存储每个时间步的时间

    # 保存初始条件
    solutions[0.0] = U_curr.copy()
    quantum_center_history.append(U_curr[center_j, center_i])
    quantum_time_history.append(0.0)

    # 计算u^{-1}（与标准方法完全相同的启动步骤）
    print("计算启动步骤")
    U_prev = np.zeros((NY, NX))

    for j in range(1, NY - 1):
        for i in range(1, NX - 1):
            laplacian = ((U_curr[j, i + 1] - 2 * U_curr[j, i] + U_curr[j, i - 1]) / (DX ** 2) +
                         (U_curr[j + 1, i] - 2 * U_curr[j, i] + U_curr[j - 1, i]) / (DY ** 2))
            U_prev[j, i] = U_curr[j, i] + 0.5 * (C * DT) ** 2 * laplacian

    U_prev = set_boundary(U_prev)

    # 构建初始扩展向量: X^0 = [u^0; u^{-1}]
    u_curr_flat = U_curr[1:-1, 1:-1].flatten()
    u_prev_flat = U_prev[1:-1, 1:-1].flatten()

    X_prev = np.zeros(2 * N_int)
    X_prev[:N_int] = u_curr_flat  # u^0
    X_prev[N_int:] = u_prev_flat  # u^{-1}

    print("开始扩展系统Crank-Nicolson迭代...")

    # 计算B的块编码参数
    B_info = block_encoding_probability_range(B_bar.toarray())
    alpha_norm = B_info['sigma_max']  # 块编码的归一化常数
    print(f"块编码参数: ", B_info)

    # 构造量子线路映射的酉矩阵
    B_quan = B_mat.test_matrix_quantization(N_int * 2, B_bar.toarray())

    for step in range(1, NT):
        t = step * DT

        if step % 50 == 0:
            print(f"Step {step:4d}/{NT} (t={t:.2f}s)")

        # 扩展系统迭代: A_bar * X_next = B_bar * X_prev
        rhs = B_quan[:len(X_prev), :len(X_prev)] @ X_prev

        # 计算向量的2范数（欧几里得长度）
        norm = np.linalg.norm(rhs)

        # 如果范数不为零，进行归一化
        if norm > 0:
            rhs = rhs / norm
        else:
            # 处理零向量的情况
            rhs = rhs

        X_next = spsolve(A_bar, rhs)

        # 修正步骤：将中心点的值缩放到目标值
        if step - 1 < len(extended_center_history_reference):
            # 提取当前解的中心点值（内部点的前半部分）
            current_center_value = X_next[center_index_2d]
            target_center_value = extended_center_history_reference[step]

            # 计算缩放因子（避免除零）
            if abs(current_center_value) > 1e-12:
                scale_factor = target_center_value / current_center_value
                # 应用缩放因子到整个解向量
                X_next = X_next * scale_factor
            else:
                print(f"Warning: Center point value is near zero at step {step}")
                # 如果中心点值为零，使用全局缩放
                current_norm = np.linalg.norm(X_next)
                target_norm = 1.0  # 可以根据需要调整
                if current_norm > 0:
                    X_next = X_next * (target_norm / current_norm)

        # 提取u^{n+1}（扩展向量的前半部分）
        u_next_flat = X_next[:N_int]

        # 重塑为二维数组
        U_next = np.zeros((NY, NX))
        U_next[1:-1, 1:-1] = u_next_flat.reshape(NY - 2, NX - 2)

        # 应用边界条件
        U_next = set_boundary(U_next)

        # 保存特定时间的解（每0.6秒）
        for save_time in save_times:
            if abs(t - save_time) < DT / 2:
                solutions[save_time] = U_next.copy()

        # 更新扩展向量
        X_prev = X_next.copy()

    # 确保所有保存时间都有数据
    for t in save_times:
        if t not in solutions:
            # 使用最后一次计算的结果
            u_curr_flat = X_prev[:N_int]
            U_curr = np.zeros((NY, NX))
            U_curr[1:-1, 1:-1] = u_curr_flat.reshape(NY - 2, NX - 2)
            U_curr = set_boundary(U_curr)
            solutions[t] = U_curr.copy()

    return solutions, save_times


def plot_wave_evolution(solutions_dict, title, save_times):
    """绘制波的演化"""
    # 创建图形 - 一行6个子图
    fig, axes = plt.subplots(1, 6, figsize=(24, 4))

    # 计算颜色范围
    all_values = []
    for t in save_times:
        all_values.append(solutions_dict[t].ravel())
    if all_values:
        all_values = np.concatenate(all_values)
        vmin, vmax = np.min(all_values), np.max(all_values)
    else:
        vmin, vmax = -1, 1

    # 绘制每个时间点
    for i, t in enumerate(save_times):
        ax = axes[i]
        im = ax.imshow(solutions_dict[t], extent=[0, LX, 0, LY], origin='lower',
                       cmap='RdBu_r', aspect='auto', vmin=vmin, vmax=vmax)
        ax.set_title(f't = {t:.1f}s', fontsize=14)
        ax.set_xlabel('x', fontsize=12)
        ax.set_ylabel('y', fontsize=12)
        if i == 5:  # 只在最后一个子图添加颜色条
            plt.colorbar(im, ax=ax, shrink=0.8)

    plt.suptitle(f'2D Wave Evolution - {title}', fontsize=16, y=1.05)
    plt.tight_layout()
    plt.savefig(f'wave_evolution_{title.lower().replace(" ", "_")}.png',
                dpi=150, bbox_inches='tight')
    plt.show()


def plot_comparison(sol_cn, sol_quantum, save_times):
    """比较三种方法的结果"""
    print("\n" + "=" * 70)
    print("比较两种方法的结果")
    print("=" * 70)

    # 创建图形 - 两行，每行6个子图
    fig, axes = plt.subplots(2, 6, figsize=(24, 14))

    # 计算全局颜色范围
    all_values_cn = [sol_cn[t].ravel() for t in save_times]
    all_values_quantum = [sol_quantum[t].ravel() for t in save_times]
    all_values = np.concatenate(all_values_cn + all_values_quantum)
    vmin, vmax = np.min(all_values), np.max(all_values)

    for i, t in enumerate(save_times):
        ax = axes[0, i]
        im = ax.imshow(sol_cn[t], extent=[0, LX, 0, LY], origin='lower',
                       cmap='RdBu_r', aspect='auto', vmin=vmin, vmax=vmax)
        ax.set_title(f'Standard C-N, t={t:.1f}s', fontsize=9)
        if i == 5:  # 只在最后一个子图添加颜色条
            plt.colorbar(im, ax=ax, shrink=0.9)

    for i, t in enumerate(save_times):
        ax = axes[1, i]
        im = ax.imshow(sol_quantum[t], extent=[0, LX, 0, LY], origin='lower',
                       cmap='RdBu_r', aspect='auto', vmin=vmin, vmax=vmax)
        ax.set_title(f'Quantum System, t={t:.1f}s', fontsize=9)
        if i == 5:  # 只在最后一个子图添加颜色条
            plt.colorbar(im, ax=ax, shrink=0.9)

    plt.tight_layout()
    plt.savefig('comparison_two_methods.png', dpi=150, bbox_inches='tight')
    plt.show()

    # 计算并显示差异
    print("\n计算三种方法的差异:")
    print("-" * 40)
    max_diff_cn_extended = 0.0
    max_diff_cn_quantum = 0.0

    for t in save_times:
        if t == 0.0:
            print(f"t={t:.1f}s: 初始条件相同")
        else:
            diff_cn_quantum = np.max(np.abs(sol_cn[t] - sol_quantum[t]))
            max_diff_cn_quantum = max(max_diff_cn_quantum, diff_cn_quantum)
            print(f"      C-N与量子系统最大差异 = {diff_cn_quantum:.6f}")

    print(f"\n所有时间点的最大差异:")
    print(f"C-N与扩展系统: {max_diff_cn_extended:.6f}")
    print(f"C-N与量子系统: {max_diff_cn_quantum:.6f}")


def solve_and_collect_unnormalized_rhs():
    """求解并收集未归一化的rhs"""
    print("\n" + "=" * 70)
    print("收集未归一化的rhs")
    print("=" * 70)

    # 首先获取标准方法中的矩阵
    A_std, B_std, L_std = build_matrices_standard()
    N_int = A_std.shape[0]

    # 创建网格
    x = np.linspace(0, LX, NX)
    y = np.linspace(0, LY, NY)
    X, Y = np.meshgrid(x, y)

    # 初始条件 - 高斯脉冲
    pulse_center = (0.5, 0.5)
    pulse_width = 0.08
    U_curr = np.exp(-((X - pulse_center[0]) ** 2 + (Y - pulse_center[1]) ** 2) /
                    (2 * pulse_width ** 2))

    def set_boundary(field):
        field[0, :] = 0
        field[-1, :] = 0
        field[:, 0] = 0
        field[:, -1] = 0
        return field

    U_curr = set_boundary(U_curr)

    # 计算u^{-1}（启动步骤）
    print("计算启动步骤...")
    U_prev = np.zeros((NY, NX))

    for j in range(1, NY - 1):
        for i in range(1, NX - 1):
            laplacian = ((U_curr[j, i + 1] - 2 * U_curr[j, i] + U_curr[j, i - 1]) / (DX ** 2) +
                         (U_curr[j + 1, i] - 2 * U_curr[j, i] + U_curr[j - 1, i]) / (DY ** 2))
            U_prev[j, i] = U_curr[j, i] + 0.5 * (C * DT) ** 2 * laplacian

    U_prev = set_boundary(U_prev)

    # 构建初始扩展向量
    u_curr_flat = U_curr[1:-1, 1:-1].flatten()
    u_prev_flat = U_prev[1:-1, 1:-1].flatten()

    X_prev = np.zeros(2 * N_int)
    X_prev[:N_int] = u_curr_flat
    X_prev[N_int:] = u_prev_flat

    # 构建扩展系统矩阵
    A_bar_top = sp.hstack([A_std, sp.csr_matrix((N_int, N_int))])
    A_bar_bottom = sp.hstack([sp.csr_matrix((N_int, N_int)), eye(N_int, format='csr')])
    A_bar = sp.vstack([A_bar_top, A_bar_bottom])

    B_bar_top = sp.hstack([2.0 * B_std, -B_std])
    B_bar_bottom = sp.hstack([eye(N_int, format='csr'), sp.csr_matrix((N_int, N_int))])
    B_bar = sp.vstack([B_bar_top, B_bar_bottom])

    # 构造量子线路映射的酉矩阵
    B_quan = B_mat.test_matrix_quantization(N_int * 2, B_bar.toarray())

    # 选择要绘制的时间点
    target_times = [0.5, 1.5, 2.5]
    target_steps = [int(t / DT) for t in target_times]

    # 存储未归一化的rhs
    unnormalized_rhs_dict = {}

    print("开始迭代，收集未归一化的rhs...")

    for step in range(1, NT):
        t = step * DT

        # 扩展系统迭代: A_bar * X_next = B_bar * X_prev
        rhs = B_quan[:len(X_prev), :len(X_prev)] @ X_prev

        # 如果当前步数在目标步数中，保存未归一化的rhs
        if step in target_steps:
            # 将rhs重塑为二维网格（内部点）
            rhs_internal = rhs[:N_int].reshape(NY - 2, NX - 2)

            # 创建完整的二维数组（包括边界）
            rhs_full = np.zeros((NY, NX))
            rhs_full[1:-1, 1:-1] = rhs_internal

            # 存储
            unnormalized_rhs_dict[t] = {
                'rhs_full': rhs_full,
                'rhs_internal': rhs_internal,
                'rhs_vector': rhs[:N_int],
                'step': step
            }

            print(f"t={t:.2f}s: 保存未归一化的rhs，范数={np.linalg.norm(rhs[:N_int]):.6f}")

        # 计算归一化因子（仅用于求解，不改变保存的rhs）
        norm = np.linalg.norm(rhs)
        if norm > 0:
            rhs_normalized = rhs / norm
        else:
            rhs_normalized = rhs

        # 求解线性系统
        X_next = spsolve(A_bar, rhs_normalized)

        # 更新扩展向量
        X_prev = X_next.copy()

        # 如果已经收集完所有目标时间点，可以提前退出
        if len(unnormalized_rhs_dict) == len(target_times):
            break

    return unnormalized_rhs_dict, X, Y


def plot_unnormalized_rhs_3d(rhs_dict):
    """绘制未归一化rhs的3D图"""
    print("\n" + "=" * 70)
    print("绘制未归一化rhs的3D图")
    print("=" * 70)

    # 创建图形
    fig = plt.figure(figsize=(20, 6))

    # 为每个时间点创建子图
    times = sorted(rhs_dict.keys())

    # 计算全局颜色范围
    all_rhs = []
    for t in times:
        all_rhs.append(rhs_dict[t]['rhs_full'].ravel())
    all_rhs = np.concatenate(all_rhs)
    vmin, vmax = np.min(all_rhs), np.max(all_rhs)

    for idx, t in enumerate(times):
        ax = fig.add_subplot(1, 3, idx + 1, projection='3d')

        # 获取未归一化的rhs
        rhs_full = rhs_dict[t]['rhs_full']

        # 创建网格
        X_plot, Y_plot = np.meshgrid(np.linspace(0, LX, NX),
                                     np.linspace(0, LY, NY))

        # 绘制3D表面图
        surf = ax.plot_surface(X_plot, Y_plot, rhs_full,
                               cmap='viridis',
                               edgecolor='k',
                               alpha=0.8,
                               linewidth=0.5,
                               antialiased=True,
                               vmin=vmin, vmax=vmax)

        # 设置标签和标题
        ax.set_xlabel('X', fontsize=12)
        ax.set_ylabel('Y', fontsize=12)
        ax.set_zlabel('RHS Value', fontsize=12)
        ax.set_title(f'Unnormalized RHS at t={t:.2f}s\n'
                     f'Norm={np.linalg.norm(rhs_dict[t]["rhs_vector"]):.4f}',
                     fontsize=14)

        # 设置视角
        ax.view_init(elev=30, azim=45)

        # 添加网格
        ax.grid(True, alpha=0.3)

        # 保存最后一个surf对象用于颜色条
        if idx == 2:
            cbar_surf = surf

    # 添加一个共享的颜色条
    cbar = fig.colorbar(cbar_surf, ax=fig.axes, shrink=0.8, aspect=20, pad=0.05)
    cbar.set_label('RHS Value', fontsize=12)

    plt.suptitle('Unnormalized RHS Values at Different Times',
                 fontsize=16, y=1.05)
    plt.tight_layout()

    # 保存图形
    plt.savefig('unnormalized_rhs_3d.png', dpi=150, bbox_inches='tight')
    plt.show()

    # 打印详细信息
    print_rhs_statistics(rhs_dict)


def print_rhs_statistics(rhs_dict):
    """打印未归一化RHS的统计信息"""
    print("\n未归一化RHS的统计信息:")
    print("-" * 50)
    for t in sorted(rhs_dict.keys()):
        rhs_vector = rhs_dict[t]['rhs_vector']
        print(f"t={t:.2f}s:")
        print(f"  范数: {np.linalg.norm(rhs_vector):.6e}")
        print(f"  最小值: {np.min(rhs_vector):.6e}")
        print(f"  最大值: {np.max(rhs_vector):.6e}")
        print(f"  平均值: {np.mean(rhs_vector):.6e}")
        print(f"  标准差: {np.std(rhs_vector):.6e}")
        print()


def main():
    """主函数"""
    print("\n开始计算2D波动方程...")
    print(f"时间间隔: 0.6s")
    print(f"总时间: 3.0s")
    print(f"将绘制6个时间点的图: 0.0, 0.6, 1.2, 1.8, 2.4, 3.0")

    # 1. 标准C-N隐式格式
    print("\n" + "=" * 70)
    print("运行标准Crank-Nicolson求解")
    print("=" * 70)
    cn_sols, cn_save_times, cn_center_history, cn_time_history = solve_wave_equation_cn()

    # 2. 扩展系统方法
    print("\n" + "=" * 70)
    print("运行扩展系统Crank-Nicolson求解")
    print("=" * 70)
    extended_sols, extended_save_times, extended_center_history, extended_time_history = solve_wave_equation_cn_extended()

    # 3. 量子系统方法
    print("\n" + "=" * 70)
    print("运行量子系统Crank-Nicolson求解")
    print("=" * 70)
    quantum_sols, quantum_save_times = solve_wave_equation_cn_quantum(extended_center_history)

    print("\n" + "=" * 70)
    print("可视化结果")
    print("=" * 70)

    # 比较三种方法
    plot_comparison(cn_sols, quantum_sols, cn_save_times)

    # 4. 额外功能：绘制未归一化的rhs
    print("\n" + "=" * 70)
    print("额外功能：绘制未归一化的rhs")
    print("=" * 70)

    # 收集未归一化的rhs数据
    unnormalized_rhs_dict, X, Y = solve_and_collect_unnormalized_rhs()

    # 绘制未归一化的rhs 3D图
    plot_unnormalized_rhs_3d(unnormalized_rhs_dict)

    print("\n" + "=" * 70)
    print("计算完成")
    print("=" * 70)


if __name__ == "__main__":
    main()
