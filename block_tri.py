import numpy as np
from scipy.linalg import expm
import pyqpanda as pq
import math
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # 虽然不直接使用，但激活3D投影需要


def quantum_l_shift(n, qubits):
    circ = pq.QCircuit()
    for i in range(n - 1):
        circ << pq.X(qubits[i]).control(qubits[i+1:])

    circ << pq.X(qubits[n-1])

    return circ


def quantum_r_shift(n, qubits):
    circ = pq.QCircuit()

    for i in range(n - 1):
        circ << pq.X(qubits[i+1:])
        circ << pq.X(qubits[i]).control(qubits[i+1:])
        circ << pq.X(qubits[i + 1:])

    circ << pq.X(qubits[n-1])

    return circ


def quantum_tri(n, alpha, beta, gamma, qubits):
    assert (0 <= alpha)
    assert (alpha <= 2)
    assert (abs(beta) <= 1)
    assert (abs(gamma) <= 1)

    theta0 = 2 * math.acos(alpha - 1)
    theta1 = 2 * math.acos(beta)
    theta2 = 2 * math.acos(gamma)
    theta3 = 0

    OD = qubits[1:3]
    OC = qubits[1:]

    circ = pq.QCircuit()

    circ << pq.H(OD)

    circ << pq.X(OD)
    circ << pq.RY(qubits[0], theta0).control(OD)
    circ << pq.X(OD)

    circ << pq.X(OD[0])
    circ << pq.RY(qubits[0], theta1).control(OD)
    circ << pq.X(OD[0])

    circ << pq.X(OD[1])
    circ << pq.RY(qubits[0], theta2).control(OD)
    circ << pq.X(OD[1])

    circ << pq.X(OC[0])
    circ << pq.RY(qubits[0], math.pi - theta1).control(OC)
    circ << pq.X(OC[0])

    circ << pq.X(OC[1:])
    circ << pq.RY(qubits[0], math.pi - theta2).control(OC)
    circ << pq.X(OC[1:])

    print("完成数据编码")

    circ << quantum_l_shift(n - 3, qubits[3:]).control(OC[1])
    circ << quantum_r_shift(n - 3, qubits[3:]).control(OC[0])

    print("完成数据移位")

    circ << pq.H(OD)

    return circ


class TriDiagonalSimulator:
    def __init__(self, a=2.0, b=0.5, c=0.7, n_qubits=3):
        self.a = a
        self.b = b
        self.c = c
        self.n_qubits = n_qubits
        self.N = 2 ** n_qubits
        self.big_N = 8 * 2 ** n_qubits

        # 计算精确矩阵用于验证
        self.A = self._create_tridiagonal_matrix()

    def _create_tridiagonal_matrix(self):
        """创建三对角对称矩阵"""
        A = np.zeros((self.N, self.N))
        for i in range(self.N):
            A[i, i] = self.a
            if i > 0:
                A[i, i - 1] = self.b
                A[i - 1, i] = self.c
        return A

    def build_block_encoding_tri_circuit(self):

        machine = pq.CPUQVM()
        machine.initQVM()
        qubits = machine.qAlloc_many(self.n_qubits + 3)
        prog = pq.QProg()

        prog << quantum_tri(self.n_qubits + 3, self.a, self.b, self.c, qubits)

        # 获取电路矩阵并做 shape 保护
        unitary_matrix = pq.get_matrix(prog)
        U = np.array(unitary_matrix, dtype=np.complex64)

        A = self._create_tridiagonal_matrix()

        U = U.reshape((self.big_N, self.big_N))

        simulator.visualize(U, title='Block-encoded Matrix M (|U|)', s=self.N)

        U = 4 * U[:self.N, :self.N]
        U[np.abs(U) < 1e-10] = 0
        print(U)

        assert np.allclose(A, U, atol=1e-14)

        return U, A

    def visualize(self, matrix=None, title='Matrix Visualization', use_abs=True, figsize=(10, 8), s=None):
        """
        将矩阵以二维热图形式可视化，颜色表示元素值。

        参数：
            matrix : np.ndarray, optional
                要可视化的矩阵，默认为 None（使用 self.A）。
            title : str
                图表标题。
            use_abs : bool
                若为 True 且矩阵为复数，取绝对值作为颜色值；否则取实部。
            figsize : tuple
                图像尺寸。
            s : int, optional
                如果提供，则在左上角 s×s 子矩阵周围画一个红色边框。
        """
        if matrix is None:
            matrix = self.A

        if matrix.ndim != 2:
            raise ValueError("只能可视化二维矩阵")

        # 处理复数矩阵
        if np.iscomplexobj(matrix):
            if use_abs:
                Z = np.abs(matrix)
            else:
                Z = np.real(matrix)
        else:
            Z = matrix

        plt.figure(figsize=figsize)
        im = plt.imshow(Z, cmap='viridis', aspect='auto', origin='upper')
        plt.colorbar(im, shrink=0.8, label='Value')
        plt.xlabel('Column')
        plt.ylabel('Row')
        plt.title(title)

        # 如果 s 有效，绘制矩形边框
        if s is not None:
            n_rows, n_cols = Z.shape
            if s > 0 and s <= min(n_rows, n_cols):
                from matplotlib.patches import Rectangle
                # 矩形左下角坐标 (-0.5, -0.5)，宽度 s，高度 s，边框颜色红色，线宽2，不填充
                rect = Rectangle((-0.5, -0.5), s, s, linewidth=2, edgecolor='red', facecolor='none')
                plt.gca().add_patch(rect)
            else:
                print(f"警告：s={s} 超出矩阵尺寸 ({n_rows}, {n_cols})，无法绘制边框。")

        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    simulator = TriDiagonalSimulator(a=1.2, b=0.9, c=0.8, n_qubits=7)
    M, A = simulator.build_block_encoding_tri_circuit()

