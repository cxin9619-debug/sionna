import tensorflow as tf
import numpy as np
import sionna.phy.mapping
import math

def generate_fgi_ofdm_signal(
    M_DB: int = 32,      # 数据块数量
    L: int = 32,         # L 点 DFT/IDFT 大小
    N: int = 64,         # N 点 IDFT/IFFT 大小 (补零后)
    M_RB: int = 8,       # 参考块数量
    Sr: int = 5,         # 导频插入间隔
    K: int = 28,         # 新的数据符号数量 (K < L)
    num_bits_per_symbol: int = 2, # 调制阶数 (QPSK)
    zc_root_index: int = 25 # Zadoff-Chu 序列根索引
) -> tf.Tensor:
    """
    生成一个 FGI DFT-s-OFDM 帧的最终串行时域发射信号。

    该过程包含：数据/导频块生成、FGI 前缀添加、DFT、帧构建、子载波映射和 IDFT。
    注意：此方案不包含传统的循环前缀 (CP)，而是使用 FGI。

    Args:
        M_DB (int): 数据块数量 (默认 32)。
        L (int): L 点 DFT/IDFT 大小 (默认 32)。
        N (int): N 点 IDFT/IFFT 大小 (默认 64)。
        M_RB (int): 参考块数量 (默认 8)。
        Sr (int): 导频块插入间隔 (默认 5)。
        K (int): 新的数据符号数量 (默认 28)。
        num_bits_per_symbol (int): 每个符号的比特数 (默认 2, 即 QPSK)。
        zc_root_index (int): 用于生成 Zadoff-Chu 导频序列的根索引 (默认 25)。

    Returns:
        tf.Tensor: 形状为 [-1] 的一维复数张量，表示最终串行发射信号 tx_signal_serial。
    """
    
    # --- 0. 参数计算 ---
    Kp = L - K           # 固定的参考符号数量 (FGI 长度)
    M = M_DB + M_RB
    
    # --- 1. 数据符号生成 ---
    batch_size = M_DB * K
    binary_source = sionna.phy.mapping.BinarySource()
    b = binary_source([batch_size, num_bits_per_symbol])
    
    constellation = sionna.phy.mapping.Constellation("qam", num_bits_per_symbol, dtype=tf.complex64)
    mapper = sionna.phy.mapping.Mapper(constellation=constellation)
    x = mapper(b)
    # x_Dm: [M_DB, K] 时域数据符号
    x_Dm = tf.reshape(x, [M_DB, K])

    # --- 2. 参考块(导频)生成与 FGI 提取 ---
    def generate_zadoff_chu(length, root_index):
        """生成 Zadoff-Chu 序列"""
        n = np.arange(length)
        phase = -1j * np.pi * root_index * n * (n + 1) / (length - 1)
        zc_sequence_np = np.exp(phase)
    # 返回前转换为 tf.complex64，确保类型纯净
        return tf.constant(zc_sequence_np, dtype=tf.complex64)

    # 完整 ZC 序列 p_R: [L]
    p_R = generate_zadoff_chu(L, root_index=zc_root_index)
    p_R = tf.cast(p_R, tf.complex64)

    # 提取 FGI 固定前缀部分 p_R_fixed: [Kp]
    p_R_fixed_part = p_R[-Kp:]
    
    # 扩展到 M_RB 个完整的参考块 p_Rm: [M_RB, L] (用于导频块)
    p_Rm = tf.tile(tf.expand_dims(p_R, 0), [M_RB, 1])
    # 扩展 FGI 固定前缀 p_R_fixed: [M_DB, Kp] (用于数据块)
    p_R_fixed = tf.tile(tf.expand_dims(p_R_fixed_part, 0), [M_DB, 1])

    # --- 3. 数据块 FGI 前缀添加与 L 点 DFT ---
    # 拼接 FGI 前缀：[M_DB, K] -> [M_DB, K + Kp] = [M_DB, L]
    x_Dm_FGI = tf.concat([x_Dm, p_R_fixed], axis=1) 

    # L 点 DFT 得到频域数据块 X_Dm: [M_DB, L]
    X_Dm = tf.signal.fft(x_Dm_FGI) 

    # --- 4. 参考块 L 点 DFT ---
    # P_Rm: [M_RB, L] (导频块的频域形式)
    P_Rm = tf.signal.fft(p_Rm)

    # --- 5. 帧构建 (数据块和导频块复用) ---
    X_m_list = []
    data_idx = 0
    pilot_idx = 0

    for m in range(M):
        if m % Sr == 0 and pilot_idx < M_RB:
            # 插入导频块 P_Rm
            X_m_list.append(P_Rm[pilot_idx])
            pilot_idx += 1
        elif data_idx < M_DB:
            # 插入数据块 X_Dm
            X_m_list.append(X_Dm[data_idx])
            data_idx += 1
        else:
            X_m_list.append(tf.zeros([L], dtype=tf.complex64))

    # 堆叠成张量 X_m (频域帧) - Shape: [M, L]
    X_m = tf.stack(X_m_list)

    # --- 6. 子载波映射 & N 点 IDFT ---
    # 补零 (Zero Padding) 将 [M, L] 映射到 [M, N]
    pad_left = (N - L) // 2
    pad_right = N - L - pad_left

    paddings = [[0, 0], [pad_left, pad_right]]  
    X_mapped = tf.pad(X_m, paddings, "CONSTANT") # Shape: [M, N]

    # 执行 N 点 IDFT 生成时域块 x_m
    # x_m: [M, N]
    x_m = tf.signal.ifft(X_mapped)  

    return x_m