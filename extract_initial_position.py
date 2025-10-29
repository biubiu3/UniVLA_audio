#!/usr/bin/env python3
"""
从H5文件中提取初始关节位置的脚本
"""

import h5py
import json
import argparse
import os
import numpy as np

def extract_initial_position(h5_file_path: str, output_file: str = None, frame: int = 0):
    """
    从H5文件中提取指定帧的qpos作为初始位置
    
    Args:
        h5_file_path: H5文件路径
        output_file: 输出JSON文件路径，如果为None则使用默认路径
        frame: 要提取的帧索引（可以为负数，表示从末尾计数）
    """
    if not os.path.exists(h5_file_path):
        raise FileNotFoundError(f"H5 file not found: {h5_file_path}")
    
    try:
        with h5py.File(h5_file_path, 'r') as f:
            print(f"Loading data from: {h5_file_path}")
            
            # 检查可用的数据集
            print("Available datasets:", list(f.keys()))
            
            # 提取proprio数据（包含关节位置）
            if 'proprio' in f:
                proprio_data = f['proprio'][:]
                print(f"Proprio data shape: {proprio_data.shape}")
                
                # 计算总帧数并处理负索引
                if proprio_data.ndim == 1:
                    total_frames = proprio_data.shape[0]
                else:
                    total_frames = proprio_data.shape[0]
                
                # 允许负索引（类似Python）
                if frame < 0:
                    frame = total_frames + frame
                
                if frame < 0 or frame >= total_frames:
                    raise IndexError(f"Frame index out of range: {frame} (total frames: {total_frames})")
                
                # 获取指定帧的前8个值（7个关节 + 夹爪）
                initial_qpos = proprio_data[frame][:8].tolist()
                
                print(f"Initial joint positions (frame {frame}):")
                joint_names = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6', 'joint7', 'gripper']
                for i, (name, pos) in enumerate(zip(joint_names, initial_qpos)):
                    print(f"  {name}: {pos:.6f}")
                
                # 准备保存的数据
                data_to_save = {
                    'initial_qpos': initial_qpos,
                    'source_file': h5_file_path,
                    'extraction_info': {
                        'total_frames': int(total_frames),
                        'proprio_dimensions': int(proprio_data.shape[1]) if proprio_data.ndim > 1 else 1,
                        'extracted_frame': int(frame)
                    }
                }
                
                # 确定输出文件路径
                if output_file is None:
                    base_name = os.path.splitext(os.path.basename(h5_file_path))[0]
                    output_file = f"{base_name}_initial_position_frame{frame}.json"
                
                # 保存到JSON文件
                with open(output_file, 'w') as json_file:
                    json.dump(data_to_save, json_file, indent=2)
                
                print(f"\nInitial position saved to: {output_file}")
                print(f"You can use this file with: --initial-pos-file {output_file}")
                
                return initial_qpos
                
            else:
                raise ValueError("No 'proprio' dataset found in H5 file")
                
    except Exception as e:
        print(f"Error reading H5 file: {str(e)}")
        raise

def main():
    parser = argparse.ArgumentParser(description="Extract initial joint position from H5 episode file")
    parser.add_argument("--h5_file", help="Path to the H5 episode file", default='white_bottle/white_bottle_episode_0_20250913_123553.h5')
    parser.add_argument("-o", "--output", help="Output JSON file path", default='initial_position.json')
    parser.add_argument("-f", "--frame", type=int, default=0,
                        help="Frame index to extract (default 0, negative values count from end)")
    parser.add_argument("--show-only", action="store_true", 
                       help="Only show the position without saving to file")
    
    args = parser.parse_args()
    
    try:
        if args.show_only:
            # 只显示位置，不保存文件（支持指定帧）
            with h5py.File(args.h5_file, 'r') as f:
                if 'proprio' in f:
                    proprio_data = f['proprio'][:]
                    total_frames = proprio_data.shape[0]
                    frame = args.frame
                    if frame < 0:
                        frame = total_frames + frame
                    if frame < 0 or frame >= total_frames:
                        print(f"Frame index out of range: {args.frame} (resolved to {frame}), total frames: {total_frames}")
                        return 1
                    initial_qpos = proprio_data[frame][:8]
                    print(f"Initial joint positions (frame {frame}):")
                    joint_names = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6', 'joint7', 'gripper']
                    for name, pos in zip(joint_names, initial_qpos):
                        print(f"  {name}: {pos:.6f}")
                    print(f"\nAs list: {initial_qpos.tolist()}")
                else:
                    print("No 'proprio' dataset found in H5 file")
        else:
            # 提取并保存位置（支持指定帧）
            initial_qpos = extract_initial_position(args.h5_file, args.output, args.frame)
            
    except Exception as e:
        print(f"Error: {str(e)}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())
