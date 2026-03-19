import numpy as np
from scipy.linalg import eigh, svd
from pyqpanda import *
import matplotlib.pyplot as plt
np.set_printoptions(threshold=np.inf)


def matrix_complex_diff(matrix1, matrix2):
    """返回多种差异度量"""
    A = np.array(matrix1, dtype=complex)
    B = np.array(matrix2, dtype=complex)

    # 绝对差
    abs_diff = np.abs(A - B)
    abs_sum = np.sum(abs_diff)
    # 相对差
    with np.errstate(divide='ignore', invalid='ignore'):
        rel_diff = np.divide(abs_diff, np.abs(A))
        rel_diff[np.isnan(rel_diff)] = 0  # 处理除零情况
        rel_sum = np.sum(rel_diff)

    # 最大差异
    max_diff = np.max(abs_diff)

    return {
        "abs_sum": abs_sum,
        "rel_sum": rel_sum,
        "max_abs_diff": max_diff
    }


def restore_unitary_matrix(vector, qubits=None):
    """
    将量子线路输出的一维酉矩阵向量恢复为二维矩阵

    参数:
        vector (list): 一维复数向量，表示量子线路的酉矩阵
        qubits (int, optional): 量子比特数量，自动推断如果为None

    返回:
        np.ndarray: 二维酉矩阵 (N x N)
    """
    # 计算矩阵维度
    n = len(vector)
    dim = int(np.sqrt(n))

    # 验证是否为方阵
    if dim * dim != n:
        raise ValueError(f"向量长度 {n} 不是完全平方数，无法形成方阵")

    # 如果指定量子比特数，验证一致性
    if qubits is not None:
        expected_dim = 2 ** qubits
        if dim != expected_dim:
            raise ValueError(f"指定量子比特数 {qubits} 对应的维度 {expected_dim} "
                             f"与向量长度推断的维度 {dim} 不一致")

    # 重塑为二维矩阵 (注意量子计算通常使用小端序)
    matrix = np.array(vector).reshape((dim, dim))

    # 检查是否为酉矩阵 (可选)
    identity = matrix @ matrix.conj().T
    if not np.allclose(identity, np.eye(dim), atol=1e-6):
        print("警告: 恢复的矩阵不是酉矩阵 (可能超出误差范围)")

    return matrix


def sparse_to_orthogonal(A):
    """
    将任意方阵A（对称或非对称）转换为包含缩放A的正交矩阵
    返回的Q满足：Q^T Q = I 且左上角块是缩放后的A
    """
    n = A.shape[0]
    if not A.shape == (n, n):
        raise ValueError("输入矩阵必须是方阵")

    # 对称矩阵：使用特征分解（保持原方法）
    if np.allclose(A, A.T):
        λ, U = eigh(A)  # 特征分解
        max_abs_λ = np.max(np.abs(λ))
        α = 1 / max_abs_λ if max_abs_λ != 0 else 1.0
        a_scaled = α * λ
        a_sqrt = np.sqrt(1 - a_scaled ** 2)

        upper_left = U @ np.diag(a_scaled) @ U.T
        off_diag = U @ np.diag(a_sqrt) @ U.T
        lower_right = -upper_left
        Q = np.block([[upper_left, off_diag], [off_diag, lower_right]])

    # 非对称矩阵：使用SVD
    else:
        U, s, Vt = svd(A)  # 奇异值分解
        max_s = np.max(s)
        α = 1 / max_s if max_s != 0 else 1.0
        s_scaled = α * s
        s_sqrt = np.sqrt(1 - s_scaled ** 2)

        # 构造核心矩阵块
        B = U @ np.diag(s_scaled) @ Vt
        D = U @ np.diag(s_sqrt) @ Vt
        Q = np.block([[B, D], [D, -B]])

    return Q


def test_matrix_quantization(dim, A):
    """测试单个矩阵维度的量子门统计"""
    print(f"\n{'=' * 50}")
    print(f"测试矩阵维度: {dim}")
    print(f"{'=' * 50}")

    # 生成正交矩阵
    Q = sparse_to_orthogonal(A)

    # 验证正交性
    I_target = np.eye(2 * dim)
    I_actual = Q.T @ Q
    ortho_error = np.linalg.norm(I_actual - I_target)

    print(f"构造矩阵的正交性误差: {ortho_error:.5e}")

    # 准备量子机器
    machine = CPUQVM()
    machine.init_qvm()

    # 计算所需量子比特数
    n_q = int(np.ceil(np.log2(2 * dim)))
    q = machine.qAlloc_many(n_q)

    # 构建量子程序
    prog = QProg()

    # prog << matrix_decompose(q, Q, mode=DecompositionMode.QSDecomposition)
    prog << QOracle(q, Q)
    uni_mat = get_unitary(prog)
    uni_mat = restore_unitary_matrix(uni_mat)
    # print(Q)
    # print(uni_mat)
    # print(matrix_complex_diff(Q, uni_mat))
    # prog << measure_all(q, c)
    finalize()

    return uni_mat


# 主程序
if __name__ == "__main__":
    print("hellow world!")
