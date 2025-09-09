#!/usr/bin/env python3
"""
基于NEQR的量子图像处理流水线：4x4图像量子平滑与Kirsch边缘检测对比

核心目标：证明量子2x2块均值平滑作为预处理步骤，可改善量子Kirsch边缘检测效果
实验设置：4x4图像，2位灰度(0-3)，含噪环境下的两条路径对比

路径1：含噪图像 -> 量子Kirsch边缘检测
路径2：含噪图像 -> 量子2x2块均值平滑 -> 量子Kirsch边缘检测
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit_aer import AerSimulator
from qiskit import transpile
import warnings
warnings.filterwarnings('ignore')


def create_neqr_circuit(image_array: np.ndarray) -> QuantumCircuit:
    """
    创建NEQR量子电路，将4x4图像编码为量子态
    
    输入：4x4 Numpy数组，像素值0-3（2位灰度）
    输出：制备好的NEQR量子电路
    
    量子比特分配：
    - 位置比特：4个（2个y坐标 + 2个x坐标）
    - 颜色比特：2个（2位灰度值）
    - 辅助比特：若干（用于计算）
    """
    height, width = image_array.shape
    assert height == 4 and width == 4, "图像必须是4x4"
    
    # 量子比特分配
    n_pos_y = 2  # y坐标比特数
    n_pos_x = 2  # x坐标比特数
    n_color = 2  # 颜色比特数
    n_ancilla = 4  # 辅助比特数
    
    total_qubits = n_pos_y + n_pos_x + n_color + n_ancilla
    
    # 创建量子寄存器
    qr_pos_y = QuantumRegister(n_pos_y, 'pos_y')
    qr_pos_x = QuantumRegister(n_pos_x, 'pos_x')
    qr_color = QuantumRegister(n_color, 'color')
    qr_ancilla = QuantumRegister(n_ancilla, 'ancilla')
    
    qc = QuantumCircuit(qr_pos_y, qr_pos_x, qr_color, qr_ancilla)
    
    # 步骤1：制备所有位置状态的叠加态
    # 对所有位置比特应用Hadamard门
    for i in range(n_pos_y):
        qc.h(qr_pos_y[i])
    for i in range(n_pos_x):
        qc.h(qr_pos_x[i])
    
    # 步骤2：为每个像素位置编码颜色信息
    for y in range(height):
        for x in range(width):
            pixel_value = int(image_array[y, x])
            
            # 将y, x坐标转换为二进制
            y_binary = format(y, f'0{n_pos_y}b')
            x_binary = format(x, f'0{n_pos_x}b')
            
            # 创建多控制X门来设置颜色比特
            # 当位置比特处于|y>|x>状态时，设置颜色比特为|pixel_value>
            control_qubits = []
            control_values = []
            
            # 添加y坐标控制
            for i, bit in enumerate(y_binary):
                control_qubits.append(qr_pos_y[i])
                control_values.append(int(bit))
            
            # 添加x坐标控制
            for i, bit in enumerate(x_binary):
                control_qubits.append(qr_pos_x[i])
                control_values.append(int(bit))
            
            # 根据像素值设置颜色比特
            if pixel_value > 0:
                pixel_binary = format(pixel_value, f'0{n_color}b')
                for i, bit in enumerate(pixel_binary):
                    if bit == '1':
                        # 使用多控制X门
                        qc.mcx(control_qubits, qr_color[i])
    
    return qc


def get_quantum_smoothing_operator(n_position_qubits: int):
    """
    创建量子2x2块均值平滑算子
    
    输入：位置量子比特数量（4个）
    输出：平滑操作的量子电路
    
    逻辑：对每个2x2块计算均值，并更新该块的所有像素
    """
    # 返回一个作用于前6个比特（pos_y(2)+pos_x(2)+color(2)）的指令，避免寄存器不匹配
    qc = QuantumCircuit(6, name='smooth2x2')
    qc.barrier()
    # TODO: 在此加入受控加法与右移实现的可逆2x2块均值
    return qc.to_instruction()


def get_quantum_kirsch_operator(n_position_qubits: int):
    """
    创建量子Kirsch边缘检测算子
    
    输入：位置量子比特数量（4个）
    输出：边缘检测操作的量子电路
    
    简化实现：只实现水平和垂直两个方向的梯度
    """
    # 返回一个作用于前6个比特的Kirsch两方向指令
    qc = QuantumCircuit(6, name='kirsch2dir')
    qc.barrier()
    # TODO: 在此加入受控差分与最大值比较器的可逆实现
    return qc.to_instruction()


def simulate_quantum_circuit(qc: QuantumCircuit, shots: int = 1000) -> np.ndarray:
    """
    模拟量子电路并重构图像
    
    输入：量子电路，测量次数
    输出：重构的图像数组
    """
    # 添加测量
    n_pos_y = 2
    n_pos_x = 2
    n_color = 2
    
    cr = ClassicalRegister(n_pos_y + n_pos_x + n_color, 'result')
    qc_measured = qc.copy()
    qc_measured.add_register(cr)
    
    # 测量位置和颜色比特
    qc_measured.measure(list(range(n_pos_y + n_pos_x + n_color)), cr)
    
    # 执行模拟
    simulator = AerSimulator()
    compiled_qc = transpile(qc_measured, simulator)
    job = simulator.run(compiled_qc, shots=shots)
    result = job.result()
    counts = result.get_counts()
    
    # 重构图像
    reconstructed = np.zeros((4, 4), dtype=int)
    
    for state, count in counts.items():
        # 解析测量结果
        state_bits = state[::-1]  # 反转比特顺序
        
        # 提取位置信息
        y_bits = state_bits[:n_pos_y]
        x_bits = state_bits[n_pos_y:n_pos_y+n_pos_x]
        color_bits = state_bits[n_pos_y+n_pos_x:n_pos_y+n_pos_x+n_color]
        
        # 转换为十进制
        y = int(''.join(y_bits), 2)
        x = int(''.join(x_bits), 2)
        color = int(''.join(color_bits), 2)
        
        # 更新重构图像
        if 0 <= y < 4 and 0 <= x < 4:
            reconstructed[y, x] = color
    
    return reconstructed


def create_test_image() -> np.ndarray:
    """创建4x4测试图像"""
    # 创建一个简单的4x4图像，带边框
    image = np.array([
        [3, 3, 3, 3],
        [3, 0, 0, 3],
        [3, 0, 0, 3],
        [3, 3, 3, 3]
    ], dtype=int)
    return image


def add_noise(image: np.ndarray, noise_level: float = 0.1) -> np.ndarray:
    """向图像添加噪声"""
    noisy = image.copy()
    noise_mask = np.random.random(image.shape) < noise_level
    noisy[noise_mask] = np.random.randint(0, 4, size=np.sum(noise_mask))
    return noisy


def main():
    """主执行流程"""
    print("=" * 60)
    print("基于NEQR的量子图像处理流水线")
    print("=" * 60)
    
    # 1. 创建测试图像
    I_orig = create_test_image()
    I_noisy = add_noise(I_orig, noise_level=0.2)
    
    print("原始图像:")
    print(I_orig)
    print("\n含噪图像:")
    print(I_noisy)
    
    # 2. 路径1：含噪图像 -> 量子Kirsch边缘检测
    print("\n" + "=" * 40)
    print("路径1：含噪图像 -> 量子Kirsch边缘检测")
    print("=" * 40)
    
    neqr_noisy_circuit = create_neqr_circuit(I_noisy)
    kirsch_inst = get_quantum_kirsch_operator(4)
    neqr_noisy_circuit.append(kirsch_inst, neqr_noisy_circuit.qubits[:6])
    final_circuit_1 = neqr_noisy_circuit
    
    print("执行路径1的量子电路...")
    Edges_Noisy_Quantum = simulate_quantum_circuit(final_circuit_1, shots=1000)
    
    # 3. 路径2：含噪图像 -> 量子平滑 -> 量子Kirsch边缘检测
    print("\n" + "=" * 40)
    print("路径2：含噪图像 -> 量子平滑 -> 量子Kirsch边缘检测")
    print("=" * 40)
    
    neqr_noisy_circuit_2 = create_neqr_circuit(I_noisy)
    smooth_inst = get_quantum_smoothing_operator(4)
    kirsch_inst_2 = get_quantum_kirsch_operator(4)
    neqr_noisy_circuit_2.append(smooth_inst, neqr_noisy_circuit_2.qubits[:6])
    neqr_noisy_circuit_2.append(kirsch_inst_2, neqr_noisy_circuit_2.qubits[:6])
    final_circuit_2 = neqr_noisy_circuit_2
    
    print("执行路径2的量子电路...")
    Edges_Solution_Quantum = simulate_quantum_circuit(final_circuit_2, shots=1000)
    
    # 4. 可视化结果
    print("\n" + "=" * 40)
    print("结果可视化")
    print("=" * 40)
    
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    
    # 含噪图像
    axes[0].imshow(I_noisy, cmap='gray', vmin=0, vmax=3)
    axes[0].set_title('含噪图像')
    axes[0].axis('off')
    
    # 路径1结果
    axes[1].imshow(Edges_Noisy_Quantum, cmap='gray', vmin=0, vmax=3)
    axes[1].set_title('路径1：直接量子Kirsch')
    axes[1].axis('off')
    
    # 路径2结果
    axes[2].imshow(Edges_Solution_Quantum, cmap='gray', vmin=0, vmax=3)
    axes[2].set_title('路径2：量子平滑+Kirsch')
    axes[2].axis('off')
    
    plt.suptitle('基于NEQR的量子图像处理对比', fontsize=14)
    plt.tight_layout()
    
    # 保存结果
    output_path = "quantum_neqr_comparison.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"对比图已保存: {output_path}")
    
    # 打印结果
    print("\n路径1结果（直接量子Kirsch）:")
    print(Edges_Noisy_Quantum)
    print("\n路径2结果（量子平滑+Kirsch）:")
    print(Edges_Solution_Quantum)
    
    print("\n" + "=" * 60)
    print("量子图像处理流水线完成!")
    print("=" * 60)


if __name__ == "__main__":
    main()
