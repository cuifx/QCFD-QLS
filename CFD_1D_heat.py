import numpy as np
import matplotlib.pyplot as plt
import B_mat
from matplotlib import cm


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


# 参数设置
L = 1.0  # 空间长度
T_total = 5  # 总时间
alpha_diff = 0.01  # 热扩散系数（重命名以避免与块编码的alpha混淆）
nx = 64  # 空间网格数
nt = 250  # 时间步数
dx = L / (nx - 1)  # 空间步长
dt = T_total / nt  # 时间步长

# 初始化温度场
T = np.zeros(nx)
T[:] = 0.0  # 初始温度
T[0] = 100.0  # 左边界温度
T[-1] = 50.0  # 右边界温度

# Crank-Nicolson方法的系数
r = alpha_diff * dt / (2 * dx ** 2)
A = np.zeros((nx, nx))
B = np.zeros((nx, nx))

# 构建矩阵A和B
for i in range(1, nx - 1):
    A[i, i - 1] = -r
    A[i, i] = 1 + 2 * r
    A[i, i + 1] = -r

    B[i, i - 1] = r
    B[i, i] = 1 - 2 * r
    B[i, i + 1] = r

# 边界条件
A[0, 0] = 1
A[-1, -1] = 1
B[0, 0] = 1
B[-1, -1] = 1

# 计算B的块编码参数
B_info = block_encoding_probability_range(B)
alpha_norm = B_info['sigma_max']  # 块编码的归一化常数
print(f"块编码参数: p_min={B_info['p_min']:.6f}, p_max={B_info['p_max']:.6f}, alpha={alpha_norm:.6f}")

# 构造量子线路映射的酉矩阵
B_quan = B_mat.test_matrix_quantization(nx, B)

# 存储不同时刻的温度（经典方法和量子方法）
times = [1, 3, 5]
solutions_classic = {t: None for t in times}  # 经典方法结果
solutions_quantum = {t: None for t in times}  # 量子方法结果

# 初始化存储归一化温度向量的字典（缩放前）
normalized_quantum_solutions = {t: None for t in times}

# 初始化温度向量（量子方法使用相同的初始条件）
T_classic = T.copy()
T_quantum = T.copy()

# 时间迭代
for step in range(nt):
    current_time = step * dt

    # 检查是否需要保存当前时刻的温度场
    for t in times:
        if solutions_classic[t] is None and current_time >= t:
            solutions_classic[t] = T_classic.copy()
            solutions_quantum[t] = T_quantum.copy()

    # ===== 经典方法的计算 =====
    b_classic = np.dot(B, T_classic)
    T_classic = np.linalg.solve(A, b_classic)

    # ===== 量子方法的计算 =====
    # 0. 在计算前确保应用了边界条件（上一步的结果应该有正确的边界）
    T_quantum[0] = 100.0  # 左边界
    T_quantum[-1] = 50.0  # 右边界

    # 1. 对温度向量进行零填充并归一化
    norm_T = np.linalg.norm(T_quantum)
    if norm_T < 1e-10:
        T_normalized = np.zeros(nx)
    else:
        T_normalized = T_quantum / norm_T

    # 保存归一化温度（缩放前）
    for t in times:
        if normalized_quantum_solutions[t] is None and current_time >= t:
            normalized_quantum_solutions[t] = T_normalized.copy()

    # 创建扩展的量子态：|0> ⊗ |T_normalized>
    psi_in = np.zeros(2 * nx, dtype=complex)
    psi_in[:nx] = T_normalized

    # 2. 应用量子线路 (B_quan)
    psi_out = B_quan @ psi_in

    # 3. 提取主寄存器状态 (前nx个分量)
    v = psi_out[:nx]

    # 4. 计算测量成功概率 p0 = ||v||^2
    p0 = np.sum(np.abs(v) ** 2)

    # 5. 计算B作用于原向量的结果
    if p0 > 1e-10:  # 避免除以零
        # 归一化状态向量
        v_normalized = v / np.sqrt(p0)
        # 恢复物理量纲和幅度
        b_quantum = norm_T * alpha_norm * v_normalized
    else:
        # 如果概率为零，回退到经典方法
        b_quantum = np.dot(B, T_quantum)

    # 6. 求解线性系统
    T_quantum = np.linalg.solve(A, b_quantum)

    # 7. 确保满足边界条件并保持比例关系
    # 计算当前边界值
    current_left = T_quantum[0]
    current_right = T_quantum[-1]

    # 计算比例因子
    if current_left != 0 and current_right != 0:
        # 左边界缩放因子
        left_scaling = 100.0 / current_left

        # 右边界缩放因子
        right_scaling = 50.0 / current_right

        # 计算整体缩放因子（取平均值）
        overall_scaling = (left_scaling + right_scaling) / 2.0

        # 应用缩放因子到整个温度场
        T_quantum *= overall_scaling
    else:
        # 如果边界值接近0，回退到经典边界值
        T_quantum[0] = 100.0
        T_quantum[-1] = 50.0

    # 可选：比较两种方法的结果差异
    if step % 50 == 0:
        diff = np.linalg.norm(T_classic - T_quantum)
        print(f"Step {step}: 经典与量子解差异范数 = {diff:.6e}")

# 确保捕捉最终时刻
for t in times:
    if solutions_classic[t] is None:
        solutions_classic[t] = T_classic.copy()
        solutions_quantum[t] = T_quantum.copy()
    if normalized_quantum_solutions[t] is None:
        norm_T = np.linalg.norm(solutions_quantum[t])
        if norm_T < 1e-10:
            normalized_quantum_solutions[t] = np.zeros(nx)
        else:
            normalized_quantum_solutions[t] = solutions_quantum[t] / norm_T

# 绘制所有时刻的温度分布
x = np.linspace(0, L, nx)

# 第一张图：经典与量子方法对比
plt.figure(figsize=(12, 8))
line_styles = ['-', '--', '-.']
colors_classic = ['blue', 'blue', 'blue']
colors_quantum = ['red', 'red', 'red']

for i, t in enumerate(times):
    # 经典方法
    plt.plot(x, solutions_classic[t],
             label=f'Classical t={t}',
             linestyle=line_styles[i],
             color=colors_classic[i],
             linewidth=2)

    # 量子方法
    plt.plot(x, solutions_quantum[t],
             label=f'Quantum t={t}',
             linestyle=line_styles[i],
             color=colors_quantum[i],
             linewidth=2,
             alpha=0.7)

plt.xlabel('Position (x)')
plt.ylabel('Temperature (T)')
plt.title('1D Heat Conduction: Classical vs Quantum Block Encoding Method')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('classical_vs_quantum.png')  # 保存图像
plt.show()

# 第二张图：归一化量子温度分布（缩放前）
plt.figure(figsize=(12, 8))
colors = ['blue', 'green', 'red']
markers = ['o', 's', '^']

for i, t in enumerate(times):
    plt.plot(x, normalized_quantum_solutions[t],
             label=f'Normalized Quantum State at t={t}',
             linestyle='-',
             color=colors[i],
             marker=markers[i],
             markersize=5,
             linewidth=2,
             alpha=0.8)

plt.xlabel('Position (x)')
plt.ylabel('Normalized Temperature')
plt.title('Quantum States Before Scaling')
plt.legend()
plt.grid(True, alpha=0.3)
plt.ylim(0, 0.45)  # 设置y轴范围以更好地显示小值
plt.tight_layout()
plt.savefig('normalized_quantum_states.png')  # 保存图像
plt.show()

# 打印B矩阵的信息
print("r =", r)
print("B矩阵条件数 kappa =", np.linalg.cond(B))
print("B矩阵奇异值范围: min=", np.min(np.linalg.svd(B)[1]), "max=", np.max(np.linalg.svd(B)[1]))
