import tensorflow as tf
import numpy as np
import sionna.phy.mapping


def generate_DFT_s_OFDM_CP_blocks(
    M_DB: int = 32,      # 数据块数量
    L: int = 32,         # 活跃子载波数 (块长度)
    N: int = 64,         # FFT/IDFT 大小
    M_RB: int = 8,       # 参考块数量
    Sr: int = 5,         # 导频插入间隔
    num_bits_per_symbol: int = 2, # 调制阶数 (QPSK)
    zc_root_index: int = 25, # Zadoff-Chu 序列根索引
    Tcp: float = 0.032,  # 循环前缀时间长度
    T: float = 0.13,      # 块时间长度 (这里用于计算 Ncp)
    flag: bool = True
) -> tf.Tensor:
    """
    生成一个 SI-DFT-sOFDM 帧的最终时域发射块序列 (包含 CP)。

    该过程包含数据块和导频块生成、帧构建、子载波映射、IDFT 变换和添加循环前缀 (CP)。

    Args:
        M_DB (int): 数据块数量 (默认 32)。
        L (int): 活跃子载波数/块长度 (默认 32)。
        N (int): FFT/IDFT 大小 (默认 64)。
        Ncp_int (int): 循环前缀长度 (整数形式) (默认 8)。
        M_RB (int): 参考块数量 (默认 8)。
        Sr (int): 导频块插入间隔 (默认 5)。
        num_bits_per_symbol (int): 每个符号的比特数 (默认 2, 即 QPSK)。
        zc_root_index (int): 用于生成 Zadoff-Chu 导频序列的根索引 (默认 25)。
        flag: True DFT-s  False 普通OFDM

    Returns:
        tf.Tensor: 形状为 [M_DB + M_RB, N + Ncp_int] 的张量，表示包含 CP 的最终发射块序列 x_hat_m。
    """
    Ncp_float = Tcp * N / T
    Ncp_int = int(Ncp_float)
    M = M_DB + M_RB

    # --- 1. 数据块生成 ---
    batch_size = M_DB * L
    binary_source = sionna.phy.mapping.BinarySource()
    b = binary_source([batch_size, num_bits_per_symbol])
    
    constellation = sionna.phy.mapping.Constellation("qam", num_bits_per_symbol, dtype=tf.complex64)
    mapper = sionna.phy.mapping.Mapper(constellation=constellation)
    x = mapper(b)
    # X_Dm: [M_DB, L] 时域数据块 (符号到时域块)
    x_Dm = tf.reshape(x, [M_DB, L])
    if flag:
        X_Dm = tf.signal.fft(x_Dm)
    else:
        X_Dm=x_Dm 

    # --- 2. 参考块(导频)生成 ---
    def generate_zadoff_chu(length, root_index):
        """生成 Zadoff-Chu 序列"""
        n = np.arange(length)
        phase = -1j * np.pi * root_index * n * (n + 1) / (length - 1)
        zc_sequence_np = np.exp(phase)
    # 返回前转换为 tf.complex64，确保类型纯净
        return tf.constant(zc_sequence_np, dtype=tf.complex64)

    p_R = generate_zadoff_chu(L, root_index=zc_root_index)
    p_R = tf.cast(p_R, tf.complex64)

    # 扩展到 M_RB 个参考块 P_Rm: [M_RB, L]
    p_Rm = tf.tile(tf.expand_dims(p_R, 0), [M_RB, 1])
    if flag:
        P_Rm = tf.signal.fft(p_Rm)
    else:
        P_Rm = p_Rm

    # --- 3. 帧构建 (数据块和导频块复用) ---
    X_m_list = []
    data_idx = 0
    pilot_idx = 0

    for m in range(M):
        if m % Sr == 0 and pilot_idx < M_RB:
            X_m_list.append(P_Rm[pilot_idx])
            pilot_idx += 1
        elif data_idx < M_DB:
            X_m_list.append(X_Dm[data_idx])
            data_idx += 1
        else:
            X_m_list.append(tf.zeros([L], dtype=tf.complex64))

    # X_m: [M, L]
    X_m = tf.stack(X_m_list)

    # --- 4. 子载波映射 & IDFT ---
    # 补零 (Zero Padding) 将 [M, L] 映射到 [M, N]
    pad_left = (N - L) // 2
    pad_right = N - L - pad_left

    paddings = [[0, 0], [pad_left, pad_right]]  
    X_mapped = tf.pad(X_m, paddings, "CONSTANT") # Shape: [M, N]

    # 执行 N 点 IDFT 生成时域块 x_m
    # x_m: [M, N]
    x_m = tf.signal.ifft(X_mapped)  
    
    # --- 5. 插入循环前缀 (CP) ---
    # 获取每个块的最后 Ncp_int 个样本
    cp_part = x_m[:, -Ncp_int:]

    # 拼接到头部，形成最终的发射块 x_hat_m
    # x_hat_m: [M, N + Ncp_int]
    x_hat_m = tf.concat([cp_part, x_m], axis=1)

    tx_signal_serial = tf.reshape(x_hat_m, [-1])
    (f"最终串行发射信号长度: {tx_signal_serial.shape}") 

    return X_mapped
