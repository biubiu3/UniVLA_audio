#!/usr/bin/env python3
"""
A script to analyze an HDF5 robot episode, calculate the end-effector's 6D pose for each frame,
and trim the initial static portion of the episode into a new HDF5 file.
Now supports multi-camera data and audio segmentation.
"""

import h5py
import numpy as np
import pybullet as p
import pybullet_data
import os
import shutil
import argparse
import sys
from typing import List, Tuple
import concurrent.futures
import librosa  # 修改：使用librosa替代soundfile
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from scipy import signal  # 新增：用于音频降噪

SAMPLE_RATE = 16000  # 目标采样率，与参考代码一致

# 新增：全局缓存填充音频数据
_PADDING_AUDIO_CACHE = None
_PADDING_AUDIO_PATH = "wav_padding.wav"

# 新增：全局缓存底噪数据
_NOISE_PROFILE_CACHE = None

def _load_noise_profile(noise_file_path: str) -> Tuple[np.ndarray, int]:
    """
    加载底噪样本文件并计算噪声频谱特征
    
    Args:
        noise_file_path: 底噪样本文件路径
    
    Returns:
        Tuple[np.ndarray, int]: (噪声功率谱密度, 采样率)
    """
    global _NOISE_PROFILE_CACHE
    
    if _NOISE_PROFILE_CACHE is not None:
        return _NOISE_PROFILE_CACHE
    
    try:
        if not os.path.exists(noise_file_path):
            print(f"警告: 底噪样本文件不存在: {noise_file_path}")
            return None, None
        
        # 使用librosa加载底噪音频
        noise_data, sr = librosa.load(noise_file_path, sr=None, mono=True)
        
        # 如果是多声道，转为单声道
        if noise_data.ndim > 1:
            noise_data = np.mean(noise_data, axis=1) if noise_data.shape[1] < noise_data.shape[0] else np.mean(noise_data, axis=0)
        
        # 使用 Welch 方法估计噪声功率谱密度
        freqs, noise_psd = signal.welch(noise_data, sr, nperseg=1024)
        
        print(f"已加载底噪样本: {noise_file_path}")
        print(f"底噪时长: {len(noise_data)/sr:.2f}秒, 采样率: {sr}Hz")
        
        _NOISE_PROFILE_CACHE = (noise_psd, sr)
        return noise_psd, sr
        
    except Exception as e:
        print(f"加载底噪样本失败: {e}")
        return None, None

def _reduce_noise_spectral_subtraction(audio_data: np.ndarray, noise_psd: np.ndarray, 
                                     samplerate: int, alpha: float = 2.0, beta: float = 0.1,
                                     frame_len: int = 1024, hop_len: int = 512) -> np.ndarray:
    """
    使用谱减法消除音频中的底噪
    
    Args:
        audio_data: 输入音频数据
        noise_psd: 噪声功率谱密度
        samplerate: 采样率
        alpha: 过减因子，控制降噪强度 (推荐 1.5-3.0)
        beta: 谱下限因子，防止过度抑制 (推荐 0.0-0.2)
        frame_len: STFT 帧长
        hop_len: STFT 跳跃长度
    
    Returns:
        denoised_audio: 降噪后的音频数据
    """
    try:
        # 确保输入为1D单声道
        if audio_data.ndim > 1:
            audio_data = np.mean(audio_data, axis=1)
        
        # 短时傅里叶变换 (STFT)
        f, t, Zxx = signal.stft(audio_data, samplerate, nperseg=frame_len, noverlap=frame_len-hop_len)
        
        # 计算幅度谱和相位
        magnitude = np.abs(Zxx)
        phase = np.angle(Zxx)
        
        # 将噪声 PSD 插值到 STFT 频率分辨率
        noise_psd_interp = np.interp(f, np.linspace(0, samplerate/2, len(noise_psd)), noise_psd)
        noise_magnitude = np.sqrt(noise_psd_interp)
        
        # 谱减法: 减去噪声幅度的 alpha 倍
        denoised_magnitude = magnitude - alpha * noise_magnitude[:, np.newaxis]
        
        # 应用谱下限，防止负值
        spectral_floor = beta * magnitude
        denoised_magnitude = np.maximum(denoised_magnitude, spectral_floor)
        
        # 重构复数谱
        denoised_Zxx = denoised_magnitude * np.exp(1j * phase)
        
        # 逆 STFT
        _, denoised_audio = signal.istft(denoised_Zxx, samplerate, nperseg=frame_len, noverlap=frame_len-hop_len)
        
        # 确保输出长度与输入一致
        if len(denoised_audio) > len(audio_data):
            denoised_audio = denoised_audio[:len(audio_data)]
        elif len(denoised_audio) < len(audio_data):
            denoised_audio = np.pad(denoised_audio, (0, len(audio_data) - len(denoised_audio)))
        
        return denoised_audio.astype(np.float32)
        
    except Exception as e:
        print(f"谱减法降噪失败: {e}")
        return audio_data.astype(np.float32)

def _load_padding_audio(padding_audio_path: str = None) -> np.ndarray:
    """
    加载填充音频文件并缓存
    
    Args:
        padding_audio_path: 填充音频文件路径，默认为 wav_padding.wav
    
    Returns:
        np.ndarray: 填充音频数据（已降采样到SAMPLE_RATE）
    """
    global _PADDING_AUDIO_CACHE
    
    if _PADDING_AUDIO_CACHE is not None:
        return _PADDING_AUDIO_CACHE
    
    if padding_audio_path is None:
        padding_audio_path = _PADDING_AUDIO_PATH
    
    try:
        if not os.path.exists(padding_audio_path):
            print(f"警告: 填充音频文件不存在: {padding_audio_path}，将使用静音填充")
            return None
        
        # 使用librosa加载音频
        audio_data, sr = librosa.load(padding_audio_path, sr=None, mono=True)
        
        # 降采样到目标采样率
        if sr != SAMPLE_RATE:
            print(f"填充音频降采样: {sr}Hz -> {SAMPLE_RATE}Hz")
            audio_data = librosa.resample(audio_data, orig_sr=sr, target_sr=SAMPLE_RATE)
        
        audio_data = audio_data.astype(np.float32)
        _PADDING_AUDIO_CACHE = audio_data
        
        print(f"已加载填充音频: {padding_audio_path}, 时长={len(audio_data)/SAMPLE_RATE:.2f}秒, 样本数={len(audio_data)}")
        return audio_data
        
    except Exception as e:
        print(f"加载填充音频失败: {e}，将使用静音填充")
        return None


def _get_random_padding_audio(required_samples: int, padding_audio: np.ndarray = None) -> np.ndarray:
    """
    从填充音频中随机裁剪指定长度的片段
    
    Args:
        required_samples: 需要的样本数
        padding_audio: 填充音频数据，如果为None则使用静音
    
    Returns:
        np.ndarray: 裁剪后的音频片段
    """
    if padding_audio is None or len(padding_audio) == 0:
        # 如果没有填充音频，返回静音
        return np.zeros(required_samples, dtype=np.float32)
    
    if len(padding_audio) < required_samples:
        # 如果填充音频长度不足，循环重复直到满足长度
        repeat_times = (required_samples // len(padding_audio)) + 1
        padding_audio = np.tile(padding_audio, repeat_times)
    
    # 随机选择起始位置
    max_start = len(padding_audio) - required_samples
    if max_start > 0:
        start_idx = np.random.randint(0, max_start + 1)
    else:
        start_idx = 0
    
    return padding_audio[start_idx:start_idx + required_samples].astype(np.float32)

def find_first_movement_frame(
    proprio_data: np.ndarray,
    urdf_path: str,
    pos_threshold: float = 0.001,
    rot_threshold_deg: float = 0.5  # 保留参数但不再使用
) -> int:
    """
    Calculates the 6D pose of the end-effector for each frame and finds the first frame
    where movement exceeds the given position threshold (rotation ignored).

    Args:
        proprio_data (np.ndarray): The proprioception data array of shape (num_frames, state_dim).
        urdf_path (str): Path to the robot's URDF file.
        pos_threshold (float): Position change threshold (in meters) to detect movement.
        rot_threshold_deg (float): (Ignored) Rotation change threshold (in degrees).

    Returns:
        int: The index of the first frame where significant movement is detected.
             Returns 0 if no movement is detected or the episode is too short.
    """
    print("Initializing PyBullet for forward kinematics...")
    client = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    
    try:
        robot_id = p.loadURDF(urdf_path, useFixedBase=True)
    except p.error as e:
        print(f"Error loading URDF: {e}")
        p.disconnect()
        return 0

    num_joints = p.getNumJoints(robot_id)
    name_to_index = {p.getJointInfo(robot_id, i)[1].decode('utf-8'): i for i in range(num_joints)}

    # Assuming the same joint names as the reference script
    joint_names = [f'left_arm_joint{i}' for i in range(1, 8)]
    end_effector_link_name = 'left_arm_joint7'

    if end_effector_link_name not in name_to_index:
        print(f"Error: End effector link '{end_effector_link_name}' not found in URDF.")
        p.disconnect()
        return 0

    joint_indices = [name_to_index[name] for name in joint_names]
    end_effector_link_index = name_to_index[end_effector_link_name]

    print(f"Calculating end-effector poses for {len(proprio_data)} frames...")
    poses = []
    for i in range(len(proprio_data)):
        # Assumes the first 7 values of proprio are the arm joint positions
        qpos = proprio_data[i, :7]
        for joint_idx, joint_val in zip(joint_indices, qpos):
            p.resetJointState(robot_id, joint_idx, joint_val)
        link_state = p.getLinkState(robot_id, end_effector_link_index, computeForwardKinematics=1)
        pos = link_state[0]
        # 只保存位置
        poses.append(pos)

    p.disconnect()
    print("Kinematics calculation complete.")

    if len(poses) < 2:
        print("Episode is too short to detect movement.")
        return 0

    print(f"Searching for first movement with threshold: Pos > {pos_threshold}m (rotation ignored)")
    for i in range(1, len(poses)):
        pos_prev = np.array(poses[i-1])
        pos_curr = np.array(poses[i])
        pos_diff = np.linalg.norm(pos_curr - pos_prev)
        if pos_diff > pos_threshold:
            print(f"Movement detected at frame {i}. Position change: {pos_diff:.5f}m.")
            return i

    print("No significant movement detected throughout the episode.")
    return 0

# 新增：计算四元数之间的角度差（度）
def _quaternion_angle_diff(q1: np.ndarray, q2: np.ndarray) -> float:
    """
    计算两个四元数之间的角度差（度）
    Args:
        q1, q2: 四元数 [x, y, z, w]
    Returns:
        角度差（度）
    """
    # 确保四元数归一化
    q1 = q1 / np.linalg.norm(q1)
    q2 = q2 / np.linalg.norm(q2)
    
    # 计算点积
    dot = np.abs(np.dot(q1, q2))
    # 限制在[-1, 1]范围内以避免数值误差
    dot = np.clip(dot, -1.0, 1.0)
    
    # 计算角度差（弧度转度）
    angle_rad = 2.0 * np.arccos(dot)
    angle_deg = np.degrees(angle_rad)
    
    return angle_deg

# 新增：计算每帧末端执行器位置和旋转（xyz + quaternion）
def _compute_end_effector_positions(
    proprio_data: np.ndarray,
    urdf_path: str
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns:
        Tuple[np.ndarray, np.ndarray]: 
            - positions: shape (N, 3), end-effector positions for each frame
            - orientations: shape (N, 4), end-effector orientations (quaternion [x,y,z,w]) for each frame
    """
    print("Initializing PyBullet for forward kinematics...")
    client = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    try:
        robot_id = p.loadURDF(urdf_path, useFixedBase=True)
    except p.error as e:
        print(f"Error loading URDF: {e}")
        p.disconnect()
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 4), dtype=np.float32)

    num_joints = p.getNumJoints(robot_id)
    name_to_index = {p.getJointInfo(robot_id, i)[1].decode('utf-8'): i for i in range(num_joints)}
    joint_names = [f'left_arm_joint{i}' for i in range(1, 8)]
    end_effector_link_name = 'left_arm_joint7'
    if end_effector_link_name not in name_to_index:
        print(f"Error: End effector link '{end_effector_link_name}' not found in URDF.")
        p.disconnect()
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 4), dtype=np.float32)

    joint_indices = [name_to_index[name] for name in joint_names]
    end_effector_link_index = name_to_index[end_effector_link_name]

    print(f"Calculating end-effector poses for {len(proprio_data)} frames...")
    positions = np.zeros((len(proprio_data), 3), dtype=np.float32)
    orientations = np.zeros((len(proprio_data), 4), dtype=np.float32)
    
    for i in range(len(proprio_data)):
        qpos = proprio_data[i, :7]
        for joint_idx, joint_val in zip(joint_indices, qpos):
            p.resetJointState(robot_id, joint_idx, float(joint_val))
        link_state = p.getLinkState(robot_id, end_effector_link_index, computeForwardKinematics=1)
        pos = link_state[0]
        orn = link_state[1]  # 四元数 [x, y, z, w]
        positions[i, :] = pos[:3]
        orientations[i, :] = orn
    
    p.disconnect()
    print("Kinematics calculation complete.")
    return positions, orientations

# 新增：基于位置、旋转与夹爪状态过滤静止帧并降采样
def _build_keep_indices(
    proprio: np.ndarray,
    urdf_path: str,
    pos_threshold: float,
    gripper_tol: float,
    src_hz: float,
    target_hz: float,
    rot_threshold_deg: float = 0.5  # 新增：旋转阈值参数
) -> List[int]:
    """
    规则：
    - 静止定义：相邻帧末端位置变化 <= pos_threshold 且 旋转变化 <= rot_threshold_deg 且 夹爪变化 <= gripper_tol
    - 对静止片段：仅保留片段第一帧，丢弃后续静止帧
    - 降采样：对静止过滤后的索引序列，按步长 step = round(src_hz/target_hz) 采样
    """
    n = len(proprio)
    if n == 0:
        return []
    if n == 1:
        return [0]

    positions, orientations = _compute_end_effector_positions(proprio, urdf_path)
    if positions.shape[0] != n or orientations.shape[0] != n:
        # FK失败时，保留全部帧，再做降采样（避免误删）
        print("Warning: FK computation failed or returned incomplete data, keeping all frames")
        base_indices = list(range(n))
    else:
        # 去静止：保留第一帧；当(i-1)->i为静止则跳过i
        base_indices = [0]
        for i in range(1, n):
            # 计算位置变化
            pos_diff = np.linalg.norm(positions[i] - positions[i - 1])
            
            # 计算旋转变化（角度）
            rot_diff_deg = _quaternion_angle_diff(orientations[i], orientations[i - 1])
            
            # 计算夹爪变化
            gripper_diff = abs(float(proprio[i, 7]) - float(proprio[i - 1, 7])) if proprio.shape[1] >= 8 else 0.0
            
            # 同时满足位置、旋转和夹爪变化都在阈值内才判定为静止
            is_static = (pos_diff <= pos_threshold) and (rot_diff_deg <= rot_threshold_deg) and (gripper_diff <= gripper_tol)
            
            if not is_static:
                base_indices.append(i)
                if i < 5:  # 打印前几帧的详细信息用于调试
                    print(f"  Frame {i}: pos_diff={pos_diff:.5f}m, rot_diff={rot_diff_deg:.3f}°, gripper_diff={gripper_diff:.4f} -> kept")
            elif i < 5:
                print(f"  Frame {i}: pos_diff={pos_diff:.5f}m, rot_diff={rot_diff_deg:.3f}°, gripper_diff={gripper_diff:.4f} -> removed (static)")

    # 降采样
    if target_hz is None or target_hz <= 0 or src_hz <= 0 or target_hz >= src_hz:
        keep_indices = base_indices
    else:
        step = int(max(1, round(float(src_hz) / float(target_hz))))
        keep_indices = base_indices[::step]
        # 确保最后一帧保留
        if keep_indices and keep_indices[-1] != base_indices[-1]:
            keep_indices.append(base_indices[-1])

    return keep_indices

def _quaternion_to_euler(q: np.ndarray) -> np.ndarray:
    """
    将四元数转换为欧拉角（roll, pitch, yaw）单位：度
    Args:
        q: 四元数 [x, y, z, w]
    Returns:
        欧拉角 [roll, pitch, yaw] (度)
    """
    x, y, z, w = q
    # Roll (x-axis rotation)
    sinr_cosp = 2 * (w * x + y * z)
    cosr_cosp = 1 - 2 * (x * x + y * y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)
    
    # Pitch (y-axis rotation)
    sinp = 2 * (w * y - z * x)
    pitch = np.arcsin(np.clip(sinp, -1.0, 1.0))
    
    # Yaw (z-axis rotation)
    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)
    
    return np.degrees([roll, pitch, yaw])

def visualize_filtering_result(
    proprio: np.ndarray,
    positions: np.ndarray,
    orientations: np.ndarray,
    keep_indices: List[int],
    output_path: str
):
    """
    可视化过滤结果：左侧显示8个关节数据，右侧显示末端6D姿态
    用红色半透明区域标记被删除的帧
    
    Args:
        proprio: 原始proprioception数据 (N, 8)
        positions: 末端位置数据 (N, 3)
        orientations: 末端四元数数据 (N, 4)
        keep_indices: 保留的帧索引列表（去重前）
        output_path: 输出图片路径
    """
    n_frames = len(proprio)
    if n_frames == 0:
        print("Warning: No data to visualize")
        return
    
    # 创建保留帧的mask
    keep_set = set(keep_indices)
    removed_mask = np.array([i not in keep_set for i in range(n_frames)])
    
    # 转换四元数为欧拉角
    euler_angles = np.array([_quaternion_to_euler(orientations[i]) for i in range(len(orientations))])
    
    # 创建大图：2行布局
    fig = plt.figure(figsize=(20, 12))
    
    # 左侧：8个关节数据 (4行2列)
    joint_labels = [f'Joint {i+1}' for i in range(7)] + ['Gripper']
    for i in range(8):
        ax = plt.subplot(4, 4, i+1)
        ax.plot(range(n_frames), proprio[:, i], 'b-', linewidth=1.5, label='Original')
        
        # 标记被删除的区域
        _mark_removed_regions(ax, removed_mask, n_frames, proprio[:, i])
        
        ax.set_xlabel('Frame Index')
        ax.set_ylabel('Value')
        ax.set_title(joint_labels[i])
        ax.grid(True, alpha=0.3)
        ax.legend()
    
    # 右侧：末端6D姿态 (3个位置 + 3个欧拉角)
    pose_labels = ['X (m)', 'Y (m)', 'Z (m)', 'Roll (°)', 'Pitch (°)', 'Yaw (°)']
    pose_data = np.hstack([positions, euler_angles])
    
    for i in range(6):
        ax = plt.subplot(4, 4, i+9)
        ax.plot(range(n_frames), pose_data[:, i], 'g-', linewidth=1.5, label='Original')
        
        # 标记被删除的区域
        _mark_removed_regions(ax, removed_mask, n_frames, pose_data[:, i])
        
        ax.set_xlabel('Frame Index')
        ax.set_ylabel(pose_labels[i].split()[0])
        ax.set_title(f'End-Effector {pose_labels[i]}')
        ax.grid(True, alpha=0.3)
        ax.legend()
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Visualization saved to: {output_path}")

def _mark_removed_regions(ax, removed_mask: np.ndarray, n_frames: int, y_data: np.ndarray):
    """
    在图表上用红色半透明区域标记被删除的帧
    
    Args:
        ax: matplotlib axes对象
        removed_mask: 布尔数组，标记哪些帧被删除
        n_frames: 总帧数
        y_data: Y轴数据，用于确定区域高度
    """
    if not np.any(removed_mask):
        return
    
    y_min, y_max = ax.get_ylim() if ax.get_ylim() != (0, 1) else (y_data.min(), y_data.max())
    if y_min == y_max:
        y_min -= 0.5
        y_max += 0.5
    
    # 找到连续的被删除区域
    i = 0
    while i < n_frames:
        if removed_mask[i]:
            start = i
            while i < n_frames and removed_mask[i]:
                i += 1
            end = i
            # 绘制红色半透明矩形
            rect = patches.Rectangle(
                (start, y_min), end - start, y_max - y_min,
                linewidth=0, edgecolor=None, facecolor='red', alpha=0.2
            )
            ax.add_patch(rect)
        else:
            i += 1

def trim_h5_episode(
    input_h5_path: str,
    output_h5_path: str,
    urdf_path: str,
    pos_threshold: float = 0.001,
    rot_threshold_deg: float = 0.5,
    gripper_tol: float = 1e-3,
    src_hz: float = 15.0,
    target_hz: float = 15.0,
    audio_duration: float = 5.0,
    task_instruction: str = "",
    visualize: bool = False,
    audio_gain: float = 0,
    audio_normalize: bool = False,
    noise_file: str = None,
    denoise_alpha: float = 2.0,
    denoise_beta: float = 0.1,
    tail_strategy: str = "duplicate"  # 新增：尾部处理策略
):
    """
    Loads an episode, removes static frames across the whole episode, optionally downsamples,
    and saves a new HDF5 file with multi-camera and audio support.
    Adds task_instruction metadata to the output episode.
    
    Args:
        input_h5_path: 输入HDF5文件路径
        output_h5_path: 输出HDF5文件路径
        urdf_path: URDF文件路径，用于正向运动学计算
        pos_threshold: 位置变化阈值（米），用于静止帧检测
        rot_threshold_deg: 旋转变化阈值（度），保留兼容性，目前未使用
        gripper_tol: 夹爪状态变化容忍度，用于静止帧检测
        src_hz: 源帧率（Hz），即原始数据的帧率
        target_hz: 目标帧率（Hz），降采样后期望的帧率
        audio_duration: 音频持续时间（秒），每帧对应的音频时长
        task_instruction: 任务指令字符串，将附加到输出集的元数据中
        visualize: 是否生成可视化图像，仅在单文件处理时有效
        audio_gain: 音频增益(分贝)，例如 20 表示放大约10倍 (默认 0)
        audio_normalize: 是否归一化音频到最大值,防止削波失真
        noise_file: 底噪样本文件路径，用于降噪
        denoise_alpha: 降噪过减因子，控制降噪强度 (推荐 1.5-3.0)
        denoise_beta: 降噪谱下限因子，防止过度抑制 (推荐 0.0-0.2)
        tail_strategy: 尾部处理策略，"duplicate"=复制最后帧2次，"sample"=从最后1.5秒随机采样10帧
    """
    if not os.path.exists(input_h5_path):
        print(f"Error: Input file not found at {input_h5_path}")
        return

    if not os.path.exists(urdf_path):
        print(f"Error: URDF file not found at {urdf_path}")
        return

    print(f"Loading data from: {input_h5_path}")
    with h5py.File(input_h5_path, 'r') as f:
        if 'proprio' not in f:
            print("Error: 'proprio' dataset not found in HDF5 file.")
            return
        proprio = np.array(f['proprio'])
        original_frame_count = len(proprio)

    # 新增：计算最后1.5秒对应的帧数（仅在sample策略时使用）
    tail_duration = 1.5  # 秒
    tail_frame_count = int(tail_duration * src_hz)
    tail_frame_count = min(tail_frame_count, original_frame_count)  # 防止超出总帧数
    
    if tail_strategy == "sample":
        # 分离最后1.5秒的帧和其余帧
        if tail_frame_count > 0:
            tail_start_idx = original_frame_count - tail_frame_count
            proprio_main = proprio[:tail_start_idx]
            proprio_tail = proprio[tail_start_idx:]
            print(f"使用sample策略: 保留最后 {tail_duration}s 的数据: {tail_frame_count} 帧 (索引 {tail_start_idx}-{original_frame_count-1})")
            print(f"用于过滤的主体数据: {len(proprio_main)} 帧 (索引 0-{tail_start_idx-1})")
        else:
            proprio_main = proprio
            proprio_tail = np.array([])
            tail_start_idx = original_frame_count
            print("警告: 数据长度不足1.5秒，将处理全部数据")
    else:
        # duplicate策略：处理全部数据，不分离尾部
        proprio_main = proprio
        tail_start_idx = original_frame_count
        print(f"使用duplicate策略: 处理全部 {original_frame_count} 帧数据")

    # 1) 对主体部分生成保留索引（全局去静止 + 降采样）
    keep_indices_main = _build_keep_indices(
        proprio=proprio_main,
        urdf_path=urdf_path,
        pos_threshold=pos_threshold,
        gripper_tol=gripper_tol,
        src_hz=src_hz,
        target_hz=target_hz,
        rot_threshold_deg=rot_threshold_deg
    )
    if not keep_indices_main and len(proprio_main) > 0:
        print("Warning: No frames selected after filtering main portion. Copying original file.")
        shutil.copy(input_h5_path, output_h5_path)
        print(f"File copied to {output_h5_path}")
        return

    # 新增：可视化功能（仅针对主体部分）
    if visualize and len(proprio_main) > 0:
        print("Generating visualization...")
        positions, orientations = _compute_end_effector_positions(proprio_main, urdf_path)
        if positions.shape[0] == len(proprio_main):
            vis_output_path = output_h5_path.replace('.h5', '_filtering_vis.png')
            visualize_filtering_result(
                proprio=proprio_main,
                positions=positions,
                orientations=orientations,
                keep_indices=keep_indices_main,
                output_path=vis_output_path
            )
        else:
            print("Warning: Cannot generate visualization due to FK computation issues")

    # 根据策略选择处理尾部
    if tail_strategy == "duplicate":
        # 策略1：将主体部分最后一帧复制两次（持续三帧）
        if keep_indices_main:
            dup_count = 3
            keep_indices_all_final = keep_indices_main + [keep_indices_main[-1]] * dup_count
            print(f"duplicate策略: 最后一帧复制 {dup_count} 次 (总共持续 {dup_count + 1} 帧)")
        else:
            keep_indices_all_final = []
    elif tail_strategy == "sample":
        # 策略2：从最后1.5秒随机采样10帧
        tail_sample_count = 10
        if tail_frame_count > 0:
            # 生成尾部帧的全局索引（相对于原始数据）
            tail_indices_global = list(range(tail_start_idx, original_frame_count))
            
            if len(tail_indices_global) >= tail_sample_count:
                # 随机采样10帧（不重复）
                sampled_tail_indices = sorted(np.random.choice(
                    tail_indices_global, 
                    size=tail_sample_count, 
                    replace=False
                ).tolist())
                print(f"sample策略: 从最后1.5秒随机采样 {tail_sample_count} 帧: {sampled_tail_indices}")
            else:
                # 如果不足10帧，全部保留
                sampled_tail_indices = tail_indices_global
                print(f"sample策略: 最后1.5秒仅有 {len(tail_indices_global)} 帧，全部保留")
        else:
            sampled_tail_indices = []
        
        # 合并主体过滤后的索引和尾部采样索引
        keep_indices_all_final = keep_indices_main + sampled_tail_indices
    else:
        raise ValueError(f"无效的尾部策略: {tail_strategy}，必须是 'duplicate' 或 'sample'")
    
    # 统计信息
    after_static = len(set(_build_keep_indices(
        proprio=proprio_main if len(proprio_main) > 0 else proprio,
        urdf_path=urdf_path,
        pos_threshold=pos_threshold,
        gripper_tol=gripper_tol,
        src_hz=src_hz,
        target_hz=src_hz,
        rot_threshold_deg=rot_threshold_deg
    )))
    final_count = len(keep_indices_all_final)

    # 2) 写出新文件（支持多相机数据和音频）
    print(f"Writing filtered episode to: {output_h5_path}")
    with h5py.File(input_h5_path, 'r') as f_in, h5py.File(output_h5_path, 'w') as f_out:
        keys = list(f_in.keys())
        
        # 检查多相机数据结构
        has_multicam = any(key.endswith('_r') or key.endswith('_l') for key in keys)
        
        # 相机数据键名映射
        camera_keys = {
            'main': ('rgb_data', 'rgb_sizes', 'depth_data', 'depth_sizes'),
            'r': ('rgb_data_r', 'rgb_sizes_r', 'depth_data_r', 'depth_sizes_r'), 
            'l': ('rgb_data_l', 'rgb_sizes_l', 'depth_data_l', 'depth_sizes_l')
        }
        
        # 收集所有相机相关的键和需要跳过的键
        all_camera_keys = set()
        for cam_keys in camera_keys.values():
            all_camera_keys.update(cam_keys)
        
        # 需要特殊处理的键
        special_keys = {'proprio', 'audio', 'meta'} | all_camera_keys

        # 先显式写出 'proprio'
        if 'proprio' in f_in:
            proprio_in = f_in['proprio']
            proprio_arr = proprio_in[...]
            f_out.create_dataset('proprio', data=proprio_arr[keep_indices_all_final])

        # 加载底噪样本（如果提供）
        noise_psd = None
        if noise_file and os.path.exists(noise_file):
            print(f"加载底噪样本: {noise_file}")
            noise_psd, noise_sr = _load_noise_profile(noise_file)
            if noise_psd is None:
                print("警告: 底噪样本加载失败，跳过降噪处理")
        elif noise_file:
            print(f"警告: 底噪样本文件不存在: {noise_file}")
        
        # 处理音频数据（传入降噪参数）
        if 'audio' in f_in:
            _process_audio_data(f_in, f_out, keep_indices_all_final, audio_duration, original_frame_count,
                              audio_gain=audio_gain, audio_normalize=audio_normalize,
                              noise_psd=noise_psd, denoise_alpha=denoise_alpha, denoise_beta=denoise_beta)

        # 处理其他非相机、非特殊处理的数据
        for key in keys:
            if key in special_keys:
                continue  # 跳过已处理或将要特殊处理的键
                
            obj = f_in[key]
            if isinstance(obj, h5py.Dataset):
                if obj.ndim >= 1 and obj.shape[0] == original_frame_count:
                    arr = obj[...]
                    f_out.create_dataset(key, data=arr[keep_indices_all_final])
                else:
                    f_in.copy(key, f_out)
            elif isinstance(obj, h5py.Group):
                # 跳过group，因为meta已经在音频处理中创建
                pass
            else:
                f_in.copy(key, f_out)

        # 处理多相机RGB/深度数据
        for cam_name, cam_keys in camera_keys.items():
            rgb_data_key, rgb_sizes_key, depth_data_key, depth_sizes_key = cam_keys
            
            if rgb_sizes_key in f_in and rgb_data_key in f_in:
                _process_camera_rgb_data(
                    f_in, f_out, 
                    rgb_data_key, rgb_sizes_key,
                    keep_indices_all_final, original_frame_count
                )
            
            if depth_sizes_key in f_in and depth_data_key in f_in:
                _process_camera_depth_data(
                    f_in, f_out,
                    depth_data_key, depth_sizes_key, 
                    keep_indices_all_final, original_frame_count
                )

        str_dt = h5py.string_dtype(encoding='utf-8')
        if 'task_instruction' in f_out:
            del f_out['task_instruction']
        f_out.create_dataset('task_instruction', data=np.array(task_instruction, dtype=str_dt), dtype=str_dt)

    # 写出后做一次校验，确保存在 'proprio'
    with h5py.File(output_h5_path, 'r') as f_chk:
        if 'proprio' not in f_chk:
            raise RuntimeError(f"'proprio' dataset missing in written file: {output_h5_path}")

    print("\n--- Filtering Complete ---")
    print(f"Original frame count:   {original_frame_count}")
    if tail_strategy == "sample":
        print(f"Main portion frames:    {len(proprio_main)}")
        print(f"Tail portion frames:    {tail_frame_count}")
    print(f"After static filtering: {after_static}")
    print(f"Strategy used:          {tail_strategy}")
    if tail_strategy == "duplicate":
        print(f"Main filtered + duplicated: {len(keep_indices_all_final)}")
    else:
        print(f"Main filtered frames:   {len(keep_indices_main)}")
        print(f"Tail sampled frames:    {len(keep_indices_all_final) - len(keep_indices_main)}")
    print(f"Final total frames:     {final_count} (target_hz={target_hz}, src_hz={src_hz})")
    print(f"New file saved to:      {output_h5_path}")
    print("-------------------------")

def _process_camera_rgb_data(f_in, f_out, rgb_data_key, rgb_sizes_key, keep_indices, original_frame_count):
    """处理单个相机的RGB数据"""
    rgb_sizes = f_in[rgb_sizes_key][:]
    rgb_data = f_in[rgb_data_key][:]
    
    if len(rgb_sizes) != original_frame_count:
        # 尺寸不匹配则直接全量复制
        f_out.create_dataset(rgb_data_key, data=rgb_data)
        f_out.create_dataset(rgb_sizes_key, data=rgb_sizes)
    else:
        # 根据keep_indices重建rgb_data/rgb_sizes
        offsets = np.concatenate([[0], np.cumsum(rgb_sizes[:-1])])
        kept_sizes = rgb_sizes[keep_indices]
        kept_offsets = offsets[keep_indices]
        parts = [rgb_data[s:s + sz] for s, sz in zip(kept_offsets, kept_sizes)]
        new_rgb_data = np.concatenate(parts) if parts else np.array([], dtype=rgb_data.dtype)
        f_out.create_dataset(rgb_data_key, data=new_rgb_data)
        f_out.create_dataset(rgb_sizes_key, data=kept_sizes)

def _process_camera_depth_data(f_in, f_out, depth_data_key, depth_sizes_key, keep_indices, original_frame_count):
    """处理单个相机的深度数据"""
    depth_sizes = f_in[depth_sizes_key][:]
    depth_data = f_in[depth_data_key][:]
    
    if len(depth_sizes) != original_frame_count:
        # 尺寸不匹配则直接全量复制
        f_out.create_dataset(depth_data_key, data=depth_data)
        f_out.create_dataset(depth_sizes_key, data=depth_sizes)
    else:
        # 根据keep_indices重建depth_data/depth_sizes
        offsets = np.concatenate([[0], np.cumsum(depth_sizes[:-1])])
        kept_sizes = depth_sizes[keep_indices]
        kept_offsets = offsets[keep_indices]
        parts = [depth_data[s:s + sz] for s, sz in zip(kept_offsets, kept_sizes)]
        new_depth_data = np.concatenate(parts) if parts else np.array([], dtype=depth_data.dtype)
        f_out.create_dataset(depth_data_key, data=new_depth_data)
        f_out.create_dataset(depth_sizes_key, data=kept_sizes)

def _segment_audio_for_all_frames(audio_data: np.ndarray, t_data: np.ndarray, 
                                   original_samplerate: int, audio_duration: float,
                                   audio_gain: float = 0, audio_normalize: bool = False,
                                   noise_psd: np.ndarray = None, denoise_alpha: float = 2.0,
                                   denoise_beta: float = 0.1) -> np.ndarray:
    """
    为所有帧分割音频数据，包含降噪功能
    
    Args:
        audio_data: 原始音频数据（1D数组）
        t_data: 时间戳数据
        original_samplerate: 原始采样率
        audio_duration: 每帧音频时长（秒）
        audio_gain: 音频增益(分贝)
        audio_normalize: 是否归一化音频
        noise_psd: 噪声功率谱密度（用于降噪）
        denoise_alpha: 降噪过减因子
        denoise_beta: 降噪谱下限因子
    
    Returns:
        np.ndarray: 分割后的音频数据，shape=(n_frames, target_samples)
    """
    print(f"为所有 {len(t_data)} 帧分割音频数据")
    print(f"原始采样率={original_samplerate}Hz, 目标采样率={SAMPLE_RATE}Hz")
    print(f"音频数据形状: {audio_data.shape}, 时间数据长度: {len(t_data)}")
    
    # 检查音频数据维度并转换为单声道
    if audio_data.ndim > 1:
        print(f"警告: 音频数据为多维 {audio_data.shape}，转换为单声道")
        audio_data = np.mean(audio_data, axis=1) if audio_data.shape[1] < audio_data.shape[0] else np.mean(audio_data, axis=0)
    
    # 确保是1D数组
    audio_data = np.squeeze(audio_data)
    
    # 将音频数据降采样到目标采样率
    if original_samplerate != SAMPLE_RATE:
        print(f"降采样音频: {original_samplerate}Hz -> {SAMPLE_RATE}Hz")
        audio_data = librosa.resample(
            audio_data.astype(np.float32), 
            orig_sr=original_samplerate, 
            target_sr=SAMPLE_RATE
        )
    else:
        audio_data = audio_data.astype(np.float32)
    
    # 降噪处理原始音频
    if noise_psd is not None:
        print(f"对原始音频进行降噪处理 (alpha={denoise_alpha}, beta={denoise_beta})")
        rms_before = np.sqrt(np.mean(audio_data**2))
        audio_data = _reduce_noise_spectral_subtraction(
            audio_data, noise_psd, SAMPLE_RATE, 
            alpha=denoise_alpha, beta=denoise_beta
        )
        rms_after = np.sqrt(np.mean(audio_data**2))
        print(f"原始音频降噪完成: RMS {rms_before:.6f} → {rms_after:.6f}")
    
    # 应用增益到原始音频
    audio_data = _apply_audio_gain(audio_data, audio_gain, audio_normalize)
    
    # 加载填充音频并进行相同的处理
    padding_audio = _load_padding_audio()
    if padding_audio is not None:
        # 对填充音频也进行降噪
        if noise_psd is not None:
            print("对填充音频进行降噪处理")
            rms_before = np.sqrt(np.mean(padding_audio**2))
            padding_audio = _reduce_noise_spectral_subtraction(
                padding_audio, noise_psd, SAMPLE_RATE,
                alpha=denoise_alpha, beta=denoise_beta
            )
            rms_after = np.sqrt(np.mean(padding_audio**2))
            print(f"填充音频降噪完成: RMS {rms_before:.6f} → {rms_after:.6f}")
        
        # 对填充音频应用增益
        padding_audio = _apply_audio_gain(padding_audio, audio_gain, audio_normalize)
    
    # 计算每帧的音频样本数
    target_samples = int(audio_duration * SAMPLE_RATE)
    print(f"每帧目标音频样本数: {target_samples} (时长={audio_duration}秒)")
    
    # 为每一帧生成音频片段
    audio_segments = []
    audio_start_time = t_data[0] if len(t_data) > 0 else 0
    total_audio_duration = len(audio_data) / SAMPLE_RATE
    
    print(f"时间范围: {audio_start_time:.3f}s - {t_data[-1]:.3f}s")
    print(f"降采样后音频总时长: {total_audio_duration:.3f}s, 总样本数: {len(audio_data)}")
    
    for i in range(len(t_data)):
        current_time = t_data[i]
        
        # 计算音频时间窗口 - 当前时刻往前audio_duration秒
        desired_start_time = current_time - audio_duration
        actual_start_time = max(audio_start_time, desired_start_time)
        end_time = current_time
        
        # 转换为相对于音频开始的时间
        relative_start = actual_start_time - audio_start_time
        relative_end = end_time - audio_start_time
        
        # 转换为采样点索引（使用目标采样率）
        start_sample = max(0, int(relative_start * SAMPLE_RATE))
        end_sample = min(len(audio_data), int(relative_end * SAMPLE_RATE))
        
        if start_sample < end_sample and start_sample < len(audio_data):
            # 提取音频片段
            frame_audio = audio_data[start_sample:end_sample]
            
            # 计算缺少的样本数（如果往前的时间不足）
            missing_samples = target_samples - len(frame_audio)
            
            if missing_samples > 0:
                # 需要填充：从wav_padding.wav随机裁剪
                padding_segment = _get_random_padding_audio(missing_samples, padding_audio)
                frame_audio = np.concatenate([padding_segment, frame_audio])
                
                if i < 3:  # 打印前3帧的详细信息
                    padding_duration = missing_samples / SAMPLE_RATE
                    print(f"帧 {i}: 时间={current_time:.3f}s, "
                          f"需求窗口={desired_start_time:.3f}s-{end_time:.3f}s, "
                          f"实际窗口={actual_start_time:.3f}s-{end_time:.3f}s, "
                          f"样本范围={start_sample}-{end_sample}, "
                          f"提取样本数={len(frame_audio)-missing_samples}, "
                          f"填充样本数={missing_samples} ({padding_duration:.2f}秒)")
            elif missing_samples < 0:
                # 超出目标长度，截取最后的target_samples个样本
                frame_audio = frame_audio[-target_samples:]
                
                if i < 3:
                    print(f"帧 {i}: 时间={current_time:.3f}s, "
                          f"音频窗口={actual_start_time:.3f}s-{end_time:.3f}s, "
                          f"样本范围={start_sample}-{end_sample}, "
                          f"截取最后{target_samples}个样本")
            else:
                if i < 3:
                    print(f"帧 {i}: 时间={current_time:.3f}s, "
                          f"音频窗口={actual_start_time:.3f}s-{end_time:.3f}s, "
                          f"样本范围={start_sample}-{end_sample}, "
                          f"提取样本数={len(frame_audio)}")
            
            audio_segments.append(frame_audio.astype(np.float32))
        else:
            # 生成填充音频（整段都是padding）
            frame_audio = _get_random_padding_audio(target_samples, padding_audio)
            audio_segments.append(frame_audio)
            if i < 3:
                print(f"帧 {i}: 完全使用填充音频片段 ({target_samples}个样本)")
    
    # 堆叠为 (n_frames, target_samples) 形状
    segmented_audio = np.array(audio_segments, dtype=np.float32)
    print(f"音频分割完成: {len(audio_segments)}个片段, 每片段{target_samples}样本 @ {SAMPLE_RATE}Hz")
    print(f"分割后音频形状: {segmented_audio.shape}, dtype: {segmented_audio.dtype}")
    
    return segmented_audio


def _filter_segmented_audio(segmented_audio: np.ndarray, keep_indices: List[int]) -> np.ndarray:
    """
    根据keep_indices过滤已分割的音频数据
    
    Args:
        segmented_audio: 已分割的音频数据，shape=(n_frames, target_samples)
        keep_indices: 要保留的帧索引列表（可能包含重复）
    
    Returns:
        np.ndarray: 过滤后的音频数据
    """
    print(f"根据 {len(keep_indices)} 个索引过滤音频帧 (原始帧数: {len(segmented_audio)})")
    
    # 直接使用索引选择帧（支持重复索引）
    filtered_audio = segmented_audio[keep_indices]
    
    print(f"过滤后音频形状: {filtered_audio.shape}")
    return filtered_audio


def _apply_audio_gain(audio_data: np.ndarray, gain_db: float, normalize: bool = False) -> np.ndarray:
    """
    对音频数据应用增益
    
    Args:
        audio_data: 音频数据数组
        gain_db: 增益值(分贝)
        normalize: 是否归一化到最大值(防止削波)
    
    Returns:
        np.ndarray: 处理后的音频数据
    """
    if gain_db == 0 and not normalize:
        return audio_data
    
    audio_processed = audio_data.astype(np.float64)
    
    # 应用增益 (分贝转线性: 10^(dB/20))
    if gain_db != 0:
        gain_linear = 10 ** (gain_db / 20.0)
        audio_processed = audio_processed * gain_linear
        print(f"应用音频增益: {gain_db} dB (放大 {gain_linear:.2f} 倍)")
    
    # 归一化处理(防止削波失真)
    if normalize:
        max_val = np.abs(audio_processed).max()
        if max_val > 0:
            audio_processed = audio_processed / max_val * 0.95  # 留5%余量
            print(f"音频已归一化(最大值: {max_val:.6f})")
    
    # 检查可能的削波
    if np.abs(audio_processed).max() > 1.0:
        print(f"警告: 处理后音频可能存在削波失真(最大值: {np.abs(audio_processed).max():.2f}), 建议启用归一化")
    
    return audio_processed.astype(np.float32)

def _process_audio_data(f_in, f_out, keep_indices_all_final, audio_duration, original_frame_count,
                       audio_gain: float = 0, audio_normalize: bool = False,
                       noise_psd: np.ndarray = None, denoise_alpha: float = 2.0, 
                       denoise_beta: float = 0.1):
    """处理音频数据：先分割所有帧，再根据keep_indices过滤，包含降噪功能"""
    try:
        audio_data = f_in['audio'][:]
        t_data = f_in['t'][:]
        
        # 获取音频元数据
        meta = f_in.get('meta', {})
        original_samplerate = int(meta.attrs.get('audio_samplerate', 44100)) if hasattr(meta, 'attrs') else 44100
        
        # 第一步：为所有原始帧分割音频（传入降噪参数）
        segmented_audio = _segment_audio_for_all_frames(
            audio_data=audio_data,
            t_data=t_data,
            original_samplerate=original_samplerate,
            audio_duration=audio_duration,
            audio_gain=audio_gain,
            audio_normalize=audio_normalize,
            noise_psd=noise_psd,
            denoise_alpha=denoise_alpha,
            denoise_beta=denoise_beta
        )
        
        # 验证分割后的帧数是否匹配
        if len(segmented_audio) != original_frame_count:
            print(f"警告: 分割后的音频帧数 ({len(segmented_audio)}) 与原始帧数 ({original_frame_count}) 不匹配")
            # 尝试调整
            if len(segmented_audio) < original_frame_count:
                # 补充静音帧
                target_samples = segmented_audio.shape[1]
                padding_frames = original_frame_count - len(segmented_audio)
                padding_audio = np.zeros((padding_frames, target_samples), dtype=np.float32)
                segmented_audio = np.vstack([segmented_audio, padding_audio])
            else:
                # 截断多余帧
                segmented_audio = segmented_audio[:original_frame_count]
        
        # 第二步：根据keep_indices过滤和复制帧
        filtered_audio = _filter_segmented_audio(segmented_audio, keep_indices_all_final)
        
        # 保存过滤后的音频数据
        f_out.create_dataset('audio', data=filtered_audio)
        
        # 保存音频元数据
        if 'meta' not in f_out:
            meta_group = f_out.create_group('meta')
            meta_group.attrs['audio_samplerate'] = SAMPLE_RATE
        else:
            f_out['meta'].attrs['audio_samplerate'] = SAMPLE_RATE
        
        print(f"最终输出音频形状: {filtered_audio.shape}, dtype: {filtered_audio.dtype}")
        
    except Exception as e:
        print(f"音频处理出错: {e}")
        import traceback
        traceback.print_exc()
        # 如果音频处理失败，跳过音频数据

def process_path(input_path: str, output_folder: str, urdf_path: str,
                 pos_threshold: float, rot_threshold_deg: float, workers: int = 1,
                 gripper_tol: float = 1e-3, src_hz: float = 15.0, target_hz: float = 15.0,
                 audio_duration: float = 5.0, task_instruction: str = "",
                 visualize: bool = False, audio_gain: float = 0, audio_normalize: bool = False,
                 noise_file: str = None, denoise_alpha: float = 2.0, denoise_beta: float = 0.1,
                 tail_strategy: str = "duplicate"):  # 新增参数
    """
    Process either a single .h5 file or all .h5 files in a directory.
    
    Args:
        ...existing args...
        noise_file: 底噪样本文件路径
        denoise_alpha: 降噪过减因子
        denoise_beta: 降噪谱下限因子
        tail_strategy: 尾部处理策略
    """
    if not os.path.exists(input_path):
        print(f"Error: input path does not exist: {input_path}")
        return

    # Collect files to process
    files_to_process: List[str] = []
    if os.path.isdir(input_path):
        for name in sorted(os.listdir(input_path)):
            if name.lower().endswith('.h5'):
                files_to_process.append(os.path.join(input_path, name))
    else:
        # single file
        if input_path.lower().endswith('.h5'):
            files_to_process.append(input_path)
        else:
            print(f"Warning: input file does not have .h5 extension: {input_path}")
            return

    if not files_to_process:
        print("No .h5 files found to process.")
        return

    os.makedirs(output_folder, exist_ok=True)

    total = len(files_to_process)
    
    # 判断是否为单文件处理
    is_single_file = len(files_to_process) == 1
    
    if workers is None or workers <= 1:
        # 顺序处理（与原行为一致）
        for idx, in_file in enumerate(files_to_process, start=1):
            base = os.path.basename(in_file)
            out_file = os.path.join(output_folder, base)
            print(f"\nProcessing [{idx}/{total}]: {in_file} -> {out_file}")
            try:
                trim_h5_episode(
                    input_h5_path=in_file,
                    output_h5_path=out_file,
                    urdf_path=urdf_path,
                    pos_threshold=pos_threshold,
                    rot_threshold_deg=rot_threshold_deg,
                    gripper_tol=gripper_tol,
                    src_hz=src_hz,
                    target_hz=target_hz,
                    audio_duration=audio_duration,
                    task_instruction=task_instruction,
                    visualize=(visualize and is_single_file),
                    audio_gain=audio_gain,
                    audio_normalize=audio_normalize,
                    noise_file=noise_file,
                    denoise_alpha=denoise_alpha,
                    denoise_beta=denoise_beta,
                    tail_strategy=tail_strategy  # 新增参数传递
                )
            except Exception as e:
                print(f"Error processing {in_file}: {e}")
    else:
        # 并行处理
        if visualize and not is_single_file:
            print("Warning: Visualization is only supported for single file processing, ignoring --visualize flag")
        
        print(f"\nProcessing {total} files in parallel using {workers} workers...")
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
            future_to_file = {
                executor.submit(
                    trim_h5_episode,
                    in_file,
                    os.path.join(output_folder, os.path.basename(in_file)),
                    urdf_path,
                    pos_threshold,
                    rot_threshold_deg,
                    gripper_tol,
                    src_hz,
                    target_hz,
                    audio_duration,
                    task_instruction,
                    False,  # 并行处理时禁用可视化
                    audio_gain,
                    audio_normalize,
                    noise_file,
                    denoise_alpha,
                    denoise_beta,
                    tail_strategy  # 新增参数传递
                ): in_file for in_file in files_to_process
            }
            for idx, future in enumerate(concurrent.futures.as_completed(future_to_file), start=1):
                in_file = future_to_file[future]
                out_file = os.path.join(output_folder, os.path.basename(in_file))
                try:
                    future.result()
                    print(f"[{idx}/{total}] Done: {in_file} -> {out_file}")
                except Exception as e:
                    print(f"[{idx}/{total}] Error processing {in_file}: {e}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Filter static frames across episode and downsample to target Hz.")
    parser.add_argument("--input", "-i", required=False, default='white_bottle_empty',
                        help="Path to a single .h5 episode or a directory containing .h5 episodes.")
    parser.add_argument("--output", "-o", required=False, default='tmp',
                        help="Output directory where filtered files will be saved (keeps original filenames).")
    parser.add_argument("--urdf", "-u", required=False, default='urdf/ridgeback_dual_panda2_nomobile.urdf',
                        help="Path to the robot URDF file used for FK.")
    parser.add_argument("--pos-threshold", type=float, default=0.01,
                        help="Position change threshold in meters for static detection (default 0.005).")
    parser.add_argument("--rot-threshold", type=float, default=1.0,
                        help="Rotation threshold in degrees (kept for compatibility, currently ignored).")
    parser.add_argument("--gripper-tol", type=float, default=0.1,
                        help="Gripper value tolerance to consider unchanged (default 0.1).")
    parser.add_argument("--src-hz", type=float, default=15.0,
                        help="Source frame rate of the episode (default 15).")
    parser.add_argument("--target-hz", type=float, default=12.0,
                        help="Target frame rate after downsampling (default 15 = no downsample).")
    parser.add_argument("--workers", "-w", type=int, default=8,
                        help="Number of parallel worker processes to use (default 8).")
    parser.add_argument("--audio-duration", type=float, default=10.0,
                        help="Audio duration per frame in seconds (default 10.0).")
    parser.add_argument("--task-instruction", type=str, default="Pick up the bottle and place it in the designated boxes according to the sound.",
                        help="Task instruction string to attach to each output episode.")
    parser.add_argument("--visualize", action='store_true', default=False,
                        help="Generate visualization plot for single file processing (ignored for batch processing).")
    parser.add_argument("--audio-gain", type=float, default=20,
                        help="音频增益(分贝), 例如 20 表示放大约10倍 (默认 0)")
    parser.add_argument("--audio-normalize", action='store_true',
                        help="归一化音频到最大值,防止削波失真")
    parser.add_argument("--noise-file", type=str, default='wav_padding.wav',
                        help="底噪样本文件路径，用于音频降噪 (例如 wav_padding.wav)")
    parser.add_argument("--denoise-alpha", type=float, default=3.0,
                        help="降噪过减因子，控制降噪强度 (推荐 1.5-3.0, 默认 2.5)")
    parser.add_argument("--denoise-beta", type=float, default=0.1,
                        help="降噪谱下限因子，防止过度抑制 (推荐 0.0-0.2, 默认 0.05)")
    parser.add_argument("--tail-strategy", type=str, choices=["duplicate", "sample"], default="duplicate",
                        help="尾部处理策略: 'duplicate'=复制最后帧2次, 'sample'=从最后1.5秒随机采样10帧 (默认 duplicate)")
    args = parser.parse_args()

    # Ensure output folder exists
    try:
        os.makedirs(args.output, exist_ok=True)
    except Exception as e:
        print(f"Error creating output directory '{args.output}': {e}")
        sys.exit(1)

    process_path(
        input_path=args.input,
        output_folder=args.output,
        urdf_path=args.urdf,
        pos_threshold=args.pos_threshold,
        rot_threshold_deg=args.rot_threshold,
        workers=getattr(args, "workers", 1),
        gripper_tol=args.gripper_tol,
        src_hz=args.src_hz,
        target_hz=args.target_hz,
        audio_duration=args.audio_duration,
        task_instruction=args.task_instruction,
        visualize=args.visualize,
        audio_gain=args.audio_gain,
        audio_normalize=args.audio_normalize,
        noise_file=args.noise_file,
        denoise_alpha=args.denoise_alpha,
        denoise_beta=args.denoise_beta,
        tail_strategy=args.tail_strategy  # 新增参数传递
    )