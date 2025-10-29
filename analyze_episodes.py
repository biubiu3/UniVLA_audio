#!/usr/bin/env python3
"""
Analyze the processed HDF5 episode dataset, count the frames, and visualize
"""

import h5py
import numpy as np
import matplotlib.pyplot as plt
import os
import argparse
from pathlib import Path
from typing import List, Dict


def analyze_episodes(folder_path: str) -> Dict:
    """
    Analyze the frame count statistics of all HDF5 files in the folder
    
    Args:
        folder_path: Path to the folder containing HDF5 files
    
    Returns:
        Dict: A dictionary containing the statistics
    """
    h5_files = sorted(Path(folder_path).glob('*.h5'))
    
    if not h5_files:
        print(f"Warning: No .h5 files found in {folder_path}")
        return None
    
    print(f"Found {len(h5_files)} HDF5 files")
    
    frame_counts = []
    file_info = []
    
    for h5_file in h5_files:
        try:
            with h5py.File(h5_file, 'r') as f:
                if 'proprio' not in f:
                    print(f"Warning: 'proprio' dataset is missing in {h5_file.name}")
                    continue
                
                n_frames = len(f['proprio'])
                frame_counts.append(n_frames)
                file_info.append({
                    'filename': h5_file.name,
                    'frames': n_frames,
                    'path': str(h5_file)
                })
                
        except Exception as e:
            print(f"Error reading {h5_file.name}: {e}")
            continue
    
    if not frame_counts:
        print("Error: No valid HDF5 files were successfully read")
        return None
    
    # Calculate statistics
    frame_counts = np.array(frame_counts)
    stats = {
        'total_episodes': len(frame_counts),
        'total_frames': int(np.sum(frame_counts)),
        'mean_frames': float(np.mean(frame_counts)),
        'median_frames': float(np.median(frame_counts)),
        'std_frames': float(np.std(frame_counts)),
        'min_frames': int(np.min(frame_counts)),
        'max_frames': int(np.max(frame_counts)),
        'q25_frames': float(np.percentile(frame_counts, 25)),
        'q75_frames': float(np.percentile(frame_counts, 75)),
        'frame_counts': frame_counts,
        'file_info': file_info,
        # 新增：总的 .h5 文件数 和 无效文件数（未包含 'proprio' 或读取失败）
        'total_h5_files': len(h5_files),
        'invalid_h5_files': len(h5_files) - len(frame_counts)
    }
    
    return stats


def print_statistics(stats: Dict):
    """Print the statistics"""
    print("\n" + "="*60)
    print("Episode Frame Count Statistics Report")
    print("="*60)
    # 新增显示扫描到的 h5 总数与无效文件数
    print(f"Total HDF5 files (found): {stats.get('total_h5_files', 'N/A')}")
    print(f"Valid Episodes (with 'proprio'): {stats['total_episodes']}")
    print(f"Invalid HDF5 files (missing 'proprio' or read error): {stats.get('invalid_h5_files', 0)}")
    print(f"Total Frames:          {stats['total_frames']:,}")
    print(f"Mean Frames:           {stats['mean_frames']:.2f}")
    print(f"Median Frames:         {stats['median_frames']:.1f}")
    print(f"Standard Deviation:    {stats['std_frames']:.2f}")
    print(f"Minimum Frames:        {stats['min_frames']}")
    print(f"Maximum Frames:        {stats['max_frames']}")
    print(f"25th Percentile:       {stats['q25_frames']:.1f}")
    print(f"75th Percentile:       {stats['q75_frames']:.1f}")
    print("="*60)
    
    # Find the files with minimum and maximum frames
    file_info = stats['file_info']
    min_idx = np.argmin(stats['frame_counts'])
    max_idx = np.argmax(stats['frame_counts'])
    
    print(f"\nFile with Minimum Frames: {file_info[min_idx]['filename']} ({file_info[min_idx]['frames']} frames)")
    print(f"File with Maximum Frames: {file_info[max_idx]['filename']} ({file_info[max_idx]['frames']} frames)")
    print("="*60 + "\n")


def plot_statistics(stats: Dict, output_path: str):
    """
    Plot the statistics
    
    Args:
        stats: Statistics dictionary
        output_path: Path to save the output figure
    """
    frame_counts = stats['frame_counts']
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 1. Histogram
    ax1 = axes[0, 0]
    n_bins = min(30, len(frame_counts) // 2) if len(frame_counts) > 10 else 10
    ax1.hist(frame_counts, bins=n_bins, color='skyblue', edgecolor='black', alpha=0.7)
    ax1.axvline(stats['mean_frames'], color='red', linestyle='--', linewidth=2, label=f"Mean: {stats['mean_frames']:.1f}")
    ax1.axvline(stats['median_frames'], color='green', linestyle='--', linewidth=2, label=f"Median: {stats['median_frames']:.1f}")
    ax1.set_xlabel('Frame Count', fontsize=12)
    ax1.set_ylabel('Number of Episodes', fontsize=12)
    ax1.set_title('Frame Count Distribution (Histogram)', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Boxplot
    ax2 = axes[0, 1]
    bp = ax2.boxplot(frame_counts, vert=True, patch_artist=True)
    bp['boxes'][0].set_facecolor('lightgreen')
    bp['boxes'][0].set_alpha(0.7)
    ax2.set_ylabel('Frame Count', fontsize=12)
    ax2.set_title('Frame Count Boxplot', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Add statistical annotations
    ax2.text(1.15, stats['max_frames'], f"Max: {stats['max_frames']}", 
             verticalalignment='center', fontsize=10, color='red')
    ax2.text(1.15, stats['min_frames'], f"Min: {stats['min_frames']}", 
             verticalalignment='center', fontsize=10, color='red')
    ax2.text(1.15, stats['median_frames'], f"Median: {stats['median_frames']:.1f}", 
             verticalalignment='center', fontsize=10, color='green')
    
    # 3. Line plot of each episode
    ax3 = axes[1, 0]
    episode_indices = np.arange(1, len(frame_counts) + 1)
    ax3.plot(episode_indices, frame_counts, marker='o', linestyle='-', 
             markersize=4, linewidth=1, color='blue', alpha=0.6)
    ax3.axhline(stats['mean_frames'], color='red', linestyle='--', 
                linewidth=1.5, alpha=0.7, label=f"Mean: {stats['mean_frames']:.1f}")
    ax3.set_xlabel('Episode Index', fontsize=12)
    ax3.set_ylabel('Frame Count', fontsize=12)
    ax3.set_title('Frame Count per Episode', fontsize=14, fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. CDF
    ax4 = axes[1, 1]
    sorted_counts = np.sort(frame_counts)
    cumulative = np.arange(1, len(sorted_counts) + 1) / len(sorted_counts) * 100
    ax4.plot(sorted_counts, cumulative, linewidth=2, color='purple')
    ax4.axvline(stats['median_frames'], color='green', linestyle='--', 
                linewidth=2, label=f"Median: {stats['median_frames']:.1f}")
    ax4.axhline(50, color='green', linestyle='--', linewidth=1, alpha=0.5)
    ax4.set_xlabel('Frame Count', fontsize=12)
    ax4.set_ylabel('Cumulative Percentage (%)', fontsize=12)
    ax4.set_title('Cumulative Distribution (CDF) of Frame Counts', fontsize=14, fontweight='bold')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Saved statistics figure to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Analyze the frame count statistics of HDF5 episode datasets")
    parser.add_argument("--input", "-i", required=False, default='tmp',
                        help="Path to the folder containing HDF5 files")
    parser.add_argument("--output", "-o", default="episode_statistics.png",
                        help="Output file name for the statistics figure (default: episode_statistics.png)")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.input):
        print(f"Error: Input path does not exist: {args.input}")
        return
    
    # Analyze data
    stats = analyze_episodes(args.input)
    
    if stats is None:
        print("Analysis failed, unable to retrieve statistics")
        return
    
    # Print statistics
    print_statistics(stats)
    
    # Generate plots
    plot_statistics(stats, args.output)


if __name__ == '__main__':
    main()