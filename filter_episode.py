#!/usr/bin/env python3
"""
A script to analyze an HDF5 robot episode, calculate the end-effector's 6D pose for each frame,
and trim the initial static portion of the episode into a new HDF5 file.
Now supports multi-camera data and audio segmentation.
基于末端位姿xyz删除静止帧
"""

import h5py
import numpy as np
import pybullet as p
import pybullet_data
import os
import shutil
import argparse
import sys
from typing import List
import concurrent.futures
import soundfile as sf  # 新增：用于音频处理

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

# 新增：计算每帧末端执行器位置（xyz）
def _compute_end_effector_positions(
    proprio_data: np.ndarray,
    urdf_path: str
) -> np.ndarray:
    """
    Returns:
        np.ndarray: shape (N, 3), end-effector positions for each frame.
    """
    print("Initializing PyBullet for forward kinematics...")
    client = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    try:
        robot_id = p.loadURDF(urdf_path, useFixedBase=True)
    except p.error as e:
        print(f"Error loading URDF: {e}")
        p.disconnect()
        return np.empty((0, 3), dtype=np.float32)

    num_joints = p.getNumJoints(robot_id)
    name_to_index = {p.getJointInfo(robot_id, i)[1].decode('utf-8'): i for i in range(num_joints)}
    joint_names = [f'left_arm_joint{i}' for i in range(1, 8)]
    end_effector_link_name = 'left_arm_joint7'
    if end_effector_link_name not in name_to_index:
        print(f"Error: End effector link '{end_effector_link_name}' not found in URDF.")
        p.disconnect()
        return np.empty((0, 3), dtype=np.float32)

    joint_indices = [name_to_index[name] for name in joint_names]
    end_effector_link_index = name_to_index[end_effector_link_name]

    print(f"Calculating end-effector poses for {len(proprio_data)} frames...")
    poses = np.zeros((len(proprio_data), 3), dtype=np.float32)
    for i in range(len(proprio_data)):
        qpos = proprio_data[i, :7]
        for joint_idx, joint_val in zip(joint_indices, qpos):
            p.resetJointState(robot_id, joint_idx, float(joint_val))
        link_state = p.getLinkState(robot_id, end_effector_link_index, computeForwardKinematics=1)
        pos = link_state[0]
        poses[i, :] = pos[:3]
    p.disconnect()
    print("Kinematics calculation complete.")
    return poses

# 新增：基于位置与夹爪状态过滤静止帧并降采样
def _build_keep_indices(
    proprio: np.ndarray,
    urdf_path: str,
    pos_threshold: float,
    gripper_tol: float,
    src_hz: float,
    target_hz: float
) -> List[int]:
    """
    规则：
    - 静止定义：相邻帧末端位置变化 <= pos_threshold 且 夹爪变化 <= gripper_tol
    - 对静止片段：仅保留片段第一帧，丢弃后续静止帧
    - 降采样：对静止过滤后的索引序列，按步长 step = round(src_hz/target_hz) 采样
    """
    n = len(proprio)
    if n == 0:
        return []
    if n == 1:
        return [0]

    poses = _compute_end_effector_positions(proprio, urdf_path)
    if poses.shape[0] != n:
        # FK失败时，保留全部帧，再做降采样（避免误删）
        base_indices = list(range(n))
    else:
        # 去静止：保留第一帧；当(i-1)->i为静止则跳过i
        base_indices = [0]
        for i in range(1, n):
            pos_diff = np.linalg.norm(poses[i] - poses[i - 1])
            gripper_diff = abs(float(proprio[i, 7]) - float(proprio[i - 1, 7])) if proprio.shape[1] >= 8 else 0.0
            is_static = (pos_diff <= pos_threshold) and (gripper_diff <= gripper_tol)
            if not is_static:
                base_indices.append(i)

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
    task_instruction: str = ""
):
    """
    Loads an episode, removes static frames across the whole episode, optionally downsamples,
    and saves a new HDF5 file with multi-camera and audio support.
    Adds task_instruction metadata to the output episode.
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

    # 1) 生成保留索引（全局去静止 + 降采样）
    keep_indices_all = _build_keep_indices(
        proprio=proprio,
        urdf_path=urdf_path,
        pos_threshold=pos_threshold,
        gripper_tol=gripper_tol,
        src_hz=src_hz,
        target_hz=target_hz
    )
    if not keep_indices_all:
        print("Warning: No frames selected after filtering. Copying original file.")
        shutil.copy(input_h5_path, output_h5_path)
        print(f"File copied to {output_h5_path}")
        return

    # 新增：将最后一帧复制两次（持续三帧）
    dup_count = 2
    keep_indices_all_final = keep_indices_all + [keep_indices_all[-1]] * dup_count
    print(f"Note: Last frame duplicated {dup_count}x (total last-frame duration = {dup_count + 1} frames).")

    # 统计信息
    after_static = len(set(_build_keep_indices(
        proprio=proprio,
        urdf_path=urdf_path,
        pos_threshold=pos_threshold,
        gripper_tol=gripper_tol,
        src_hz=src_hz,
        target_hz=src_hz  # 先不过降采样，统计静止过滤后数量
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
        
        # 收集所有相机相关的键
        all_camera_keys = set()
        for cam_keys in camera_keys.values():
            all_camera_keys.update(cam_keys)

        # 先显式写出 'proprio'
        if 'proprio' in f_in:
            proprio_in = f_in['proprio']
            proprio_arr = proprio_in[...]
            f_out.create_dataset('proprio', data=proprio_arr[keep_indices_all_final])

        # 处理音频数据
        if 'audio' in f_in:
            _process_audio_data(f_in, f_out, keep_indices_all_final, audio_duration)

        # 处理其他非相机数据
        for key in keys:
            if key == 'proprio' or key == 'audio' or key in all_camera_keys:
                continue  # 跳过已处理或将要特殊处理的键
                
            obj = f_in[key]
            if isinstance(obj, h5py.Dataset):
                if obj.ndim >= 1 and obj.shape[0] == original_frame_count:
                    arr = obj[...]
                    f_out.create_dataset(key, data=arr[keep_indices_all_final])
                else:
                    f_in.copy(key, f_out)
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
    print(f"After static filtering: {after_static}")
    print(f"Final (downsampled):    {final_count} (target_hz={target_hz}, src_hz={src_hz})")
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

def _process_audio_data(f_in, f_out, keep_indices_all_final, audio_duration):
    """处理音频数据分割"""
    try:
        audio_data = f_in['audio'][:]
        t_data = f_in['t'][:]
        
        # 获取音频元数据
        meta = f_in.get('meta', {})
        samplerate = int(meta.attrs.get('audio_samplerate', 44100)) if hasattr(meta, 'attrs') else 44100
        
        print(f"处理音频数据: 采样率={samplerate}, 总长度={len(audio_data)/samplerate:.2f}秒")
        print(f"音频数据形状: {audio_data.shape}, 时间数据长度: {len(t_data)}")
        
        # 检查音频数据维度
        if audio_data.ndim > 1:
            print(f"警告: 音频数据为多维 {audio_data.shape}，将展平为1D")
            audio_data = audio_data.flatten()
        
        # 计算每帧的音频样本数
        target_samples = int(audio_duration * samplerate)
        print(f"每帧目标音频样本数: {target_samples}")
        
        # 为每个保留的帧生成音频片段
        audio_segments = []
        audio_start_time = t_data[0] if len(t_data) > 0 else 0
        audio_end_time = t_data[-1] if len(t_data) > 0 else 0
        total_audio_duration = len(audio_data) / samplerate
        
        print(f"时间范围: {audio_start_time:.3f}s - {audio_end_time:.3f}s")
        print(f"音频时长: {total_audio_duration:.3f}s")
        
        for i, frame_idx in enumerate(keep_indices_all_final):
            # 处理重复的最后帧
            actual_idx = min(frame_idx, len(t_data) - 1)
            current_time = t_data[actual_idx]
            
            # 计算音频时间窗口 - 当前时刻往前audio_duration秒
            start_time = max(audio_start_time, current_time - audio_duration)
            end_time = current_time
            
            # 转换为相对于音频开始的时间
            relative_start = start_time - audio_start_time
            relative_end = end_time - audio_start_time
            
            # 转换为采样点索引
            start_sample = max(0, int(relative_start * samplerate))
            end_sample = min(len(audio_data), int(relative_end * samplerate))
            
            if start_sample < end_sample and start_sample < len(audio_data):
                # 提取音频片段
                frame_audio = audio_data[start_sample:end_sample]
                
                # 如果音频长度不足目标长度，用静音填充到前面
                if len(frame_audio) < target_samples:
                    padding = target_samples - len(frame_audio)
                    frame_audio = np.pad(frame_audio, (padding, 0), mode='constant', constant_values=0)
                elif len(frame_audio) > target_samples:
                    # 如果超出目标长度，截取最后的target_samples个样本
                    frame_audio = frame_audio[-target_samples:]
                
                audio_segments.append(frame_audio.astype(np.float32))
                
                if i < 3:  # 只打印前3帧的详细信息
                    print(f"帧 {i} (idx={frame_idx}): 时间={current_time:.3f}s, "
                          f"音频窗口={start_time:.3f}s-{end_time:.3f}s, "
                          f"样本范围={start_sample}-{end_sample}, "
                          f"提取样本数={len(frame_audio)}")
            else:
                # 生成静音音频
                frame_audio = np.zeros(target_samples, dtype=np.float32)
                audio_segments.append(frame_audio)
                print(f"帧 {i} (idx={frame_idx}): 生成静音片段")
        
        # 将所有音频片段连接并保存
        if audio_segments:
            # 直接堆叠而不是连接，保持每帧独立的音频
            segmented_audio = np.array(audio_segments, dtype=np.float32)  # shape: (n_frames, target_samples)
            f_out.create_dataset('audio', data=segmented_audio)
            print(f"音频分割完成: {len(audio_segments)}个片段, 每片段{target_samples}样本")
            print(f"输出音频形状: {segmented_audio.shape}")
        else:
            print("未生成任何音频片段")
        
    except Exception as e:
        print(f"音频处理出错: {e}")
        import traceback
        traceback.print_exc()
        # 如果音频处理失败，跳过音频数据

def process_path(input_path: str, output_folder: str, urdf_path: str,
                 pos_threshold: float, rot_threshold_deg: float, workers: int = 1,
                 gripper_tol: float = 1e-3, src_hz: float = 15.0, target_hz: float = 15.0,
                 audio_duration: float = 5.0, task_instruction: str = ""):
    """
    Process either a single .h5 file or all .h5 files in a directory.
    For each input file produce an output file in output_folder with the same basename.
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
                    task_instruction=task_instruction
                )
            except Exception as e:
                print(f"Error processing {in_file}: {e}")
    else:
        # 并行处理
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
                    task_instruction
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
    parser.add_argument("--input", "-i", required=False, default='white_bottle_45_short',
                        help="Path to a single .h5 episode or a directory containing .h5 episodes.")
    parser.add_argument("--output", "-o", required=False, default='white_bottle_short',
                        help="Output directory where filtered files will be saved (keeps original filenames).")
    parser.add_argument("--urdf", "-u", required=False, default='urdf/ridgeback_dual_panda2_nomobile.urdf',
                        help="Path to the robot URDF file used for FK.")
    parser.add_argument("--pos-threshold", type=float, default=0.01,
                        help="Position change threshold in meters for static detection (default 0.005).")
    parser.add_argument("--rot-threshold", type=float, default=0.5,
                        help="Rotation threshold in degrees (kept for compatibility, currently ignored).")
    parser.add_argument("--gripper-tol", type=float, default=0.1,
                        help="Gripper value tolerance to consider unchanged (default 0.1).")
    parser.add_argument("--src-hz", type=float, default=15.0,
                        help="Source frame rate of the episode (default 15).")
    parser.add_argument("--target-hz", type=float, default=15.0,
                        help="Target frame rate after downsampling (default 15 = no downsample).")
    parser.add_argument("--workers", "-w", type=int, default=8,
                        help="Number of parallel worker processes to use (default 8).")
    parser.add_argument("--audio-duration", type=float, default=5.0,
                        help="Audio duration per frame in seconds (default 5.0).")
    parser.add_argument("--task-instruction", type=str, default="Pick up the bottle and place it in the box.",
                        help="Task instruction string to attach to each output episode.")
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
        task_instruction=args.task_instruction
    )