#!/usr/bin/env python3
"""
H5 Episode 渲染脚本

功能：
- 从指定的H5文件中读取机器人关节位置(qpos)。
- 使用PyBullet物理引擎，根据qpos数据逐帧渲染机器人姿态。
- 将渲染出的图像帧序列合成为一个MP4视频文件。

此脚本无需网络连接或模型推理，仅用于可视化已记录的机器人动作。
"""

import os
import time
import argparse
import logging
import subprocess
import h5py
import numpy as np
import pybullet as p
import pybullet_data
from PIL import Image
# 新增：绘图与图像处理依赖
import io
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from PIL import ImageDraw, ImageFont

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_qpos_from_episode(episode_path):
    """
    从H5文件中加载关节位置(proprio)数据。

    Args:
        episode_path (str): H5文件的路径。

    Returns:
        np.ndarray: 包含所有时间步的关节位置数据的Numpy数组，
                    如果文件或数据不存在则返回None。
    """
    logger.info(f"正在从 {episode_path} 加载episode数据...")
    try:
        with h5py.File(episode_path, 'r') as f:
            if "proprio" not in f:
                logger.error(f"错误: H5文件中未找到 'proprio' 数据集。")
                return None
            proprio = np.array(f["proprio"])
            # 通常我们需要的是前8个关节（7个臂关节 + 1个夹爪）
            qpos_data = proprio[:, :8]
        logger.info(f"成功加载 {len(qpos_data)} 帧的qpos数据。")
        return qpos_data
    except Exception as e:
        logger.error(f"加载H5文件失败: {e}")
        return None

# 新增：从H5解码RGB帧（若不存在则返回空列表）
def load_rgb_from_episode(episode_path):
    """
    从H5文件解码RGB图像帧（若包含rgb_sizes/rgb_data）。
    Returns: [PIL.Image(RGB), ...] 或 空列表
    """
    frames = []
    try:
        with h5py.File(episode_path, 'r') as f:
            if "rgb_sizes" in f and "rgb_data" in f:
                rgb_sizes = f["rgb_sizes"][:]
                rgb_data = f["rgb_data"][:]
                ptr = 0
                for sz in rgb_sizes:
                    chunk = rgb_data[ptr:ptr+sz].tobytes()
                    ptr += sz
                    arr = np.frombuffer(chunk, np.uint8)
                    img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if img_bgr is None:
                        continue
                    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                    frames.append(Image.fromarray(img_rgb))
                logger.info(f"成功解码 {len(frames)} 帧RGB图像。")
            else:
                logger.warning("H5中未找到 rgb_sizes / rgb_data，左列将使用仿真帧替代。")
    except Exception as e:
        logger.warning(f"解码H5 RGB帧失败: {e}，左列将使用仿真帧替代。")
    return frames

def setup_pybullet_renderer(urdf_path, width=1280, height=720):
    """
    设置PyBullet渲染环境，加载机器人模型和摄像头。

    Args:
        urdf_path (str): 机器人URDF文件的路径。
        width (int): 渲染图像的宽度。
        height (int): 渲染图像的高度。

    Returns:
        tuple: 包含PyBullet客户端ID, 机器人ID, 臂部关节索引, 夹爪关节索引,
               以及视图和投影矩阵。
    """
    logger.info("初始化PyBullet渲染环境...")
    # 使用 DIRECT 模式，不显示GUI窗口，仅用于后台渲染
    client = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.resetSimulation()
    p.setGravity(0, 0, -9.8)

    # 加载地面和机器人
    p.loadURDF("plane.urdf")
    robot_id = p.loadURDF(urdf_path, useFixedBase=True, flags=p.URDF_USE_INERTIA_FROM_FILE)
    logger.info(f"已加载URDF模型: {urdf_path}")

    # 获取关节名称到索引的映射
    num_joints = p.getNumJoints(robot_id)
    name_to_index = {
        p.getJointInfo(robot_id, i)[1].decode('utf-8'): i
        for i in range(num_joints)
    }

    # 确定需要控制的关节
    joint_names = [
        'left_arm_joint1', 'left_arm_joint2', 'left_arm_joint3', 'left_arm_joint4',
        'left_arm_joint5', 'left_arm_joint6', 'left_arm_joint7'
    ]
    arm_target_joints = [name_to_index[name] for name in joint_names if name in name_to_index]
    finger_idx = name_to_index.get("left_arm_finger_joint1", None)
    
    if len(arm_target_joints) != 7:
        logger.warning("警告: URDF中找到的臂部关节数量不为7。")
    if finger_idx is None:
        logger.warning("警告: URDF中未找到'left_arm_finger_joint1'。")

    # 设置摄像头视角
    view_eye = [1.5, 0.0, 1.0]
    view_target = [0.0, 0.0, 1.2]
    view_up = [0.0, 0.0, 1.0]
    view_matrix = p.computeViewMatrix(view_eye, view_target, view_up)
    proj_matrix = p.computeProjectionMatrixFOV(fov=60.0, aspect=float(width)/height, nearVal=0.01, farVal=100.0)

    return client, robot_id, arm_target_joints, finger_idx, view_matrix, proj_matrix

def render_frame_from_qpos(robot_id, qpos, arm_target_joints, finger_idx, view_matrix, proj_matrix, width, height):
    """
    根据给定的qpos渲染单帧图像。

    Args:
        robot_id (int): 机器人的PyBullet ID。
        qpos (np.ndarray): 当前帧的关节位置 (长度应>=8)。
        arm_target_joints (list): 臂部关节的索引列表。
        finger_idx (int): 夹爪关节的索引。
        view_matrix (list): 视图矩阵。
        proj_matrix (list): 投影矩阵。
        width (int): 输出图像宽度。
        height (int): 输出图像高度。

    Returns:
        np.ndarray: 渲染出的RGB图像数组。
    """
    # 更新机器人臂部关节状态
    for jid, val in zip(arm_target_joints, qpos[:7]):
        p.resetJointState(robot_id, jid, targetValue=float(val), targetVelocity=0)

    # 更新夹爪状态 (基于第八个qpos值)
    if finger_idx is not None and len(qpos) >= 8:
        # 这里的逻辑需要根据你的qpos数据定义来确定。
        # 假设qpos[7]直接对应夹爪的开合程度，且0.05为闭合，0.0为张开
        raw = np.clip(float(qpos[7]), 0.0, 0.05)
        grip_val = np.clip(0.05 - raw, 0.0, 0.05)
        p.resetJointState(robot_id, finger_idx, targetValue=grip_val, targetVelocity=0)
    
    # 获取渲染图像
    img_arr = p.getCameraImage(width=width, height=height, viewMatrix=view_matrix,
                               projectionMatrix=proj_matrix, renderer=p.ER_TINY_RENDERER)
    
    rgba = np.reshape(np.array(img_arr[2], dtype=np.uint8), (height, width, 4))
    rgb = rgba[:, :, :3]  # 丢弃 alpha 通道
    return rgb

# 新增：右上角标题叠加
def _draw_title_top_right(pil_img, text, font_path="/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_size=20, margin=8, pad=6):
    if pil_img.mode != "RGBA":
        base = pil_img.convert("RGBA")
    else:
        base = pil_img
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    try:
        font = ImageFont.truetype(font_path, font_size)
    except Exception:
        font = ImageFont.load_default()
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x1 = base.width - margin - tw - 2 * pad
    y1 = margin
    x2 = base.width - margin
    y2 = margin + th + 2 * pad
    draw.rectangle((x1, y1, x2, y2), fill=(0, 0, 0, 160))
    draw.text((x1 + pad, y1 + pad), text, font=font, fill=(255, 255, 255, 255))
    return Image.alpha_composite(base, overlay).convert("RGB")

# 新增：保持纵横比缩放并留白
def _resize_keep_aspect_with_padding(img, target_size, background=(255, 255, 255)):
    tgt_w, tgt_h = target_size
    src_w, src_h = img.size
    if src_w == 0 or src_h == 0:
        return Image.new("RGB", (tgt_w, tgt_h), background)
    scale = min(tgt_w / src_w, tgt_h / src_h)
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))
    resample_filter = Image.Resampling.LANCZOS if hasattr(Image, 'Resampling') else Image.LANCZOS
    resized = img.resize((new_w, new_h), resample_filter)
    canvas = Image.new("RGB", (tgt_w, tgt_h), color=background)
    offset = ((tgt_w - new_w) // 2, (tgt_h - new_h) // 2)
    canvas.paste(resized, offset)
    return canvas

# 新增：绘制qpos曲线（全局）并标注当前step
def create_qpos_plot(qpos_all, current_step, target_size=None, dpi=220):
    """
    qpos_all: (T, 8) 全部帧的qpos
    current_step: 当前执行的帧索引
    target_size: (w, h) 目标像素尺寸，直接按该分辨率渲染
    """
    if target_size is not None:
        fig_w_px, fig_h_px = target_size
        dpi_val = dpi
        figsize = (fig_w_px / dpi_val, fig_h_px / dpi_val)
    else:
        dpi_val = dpi
        figsize = (8, 4)

    T = len(qpos_all)
    x_axis = np.arange(T)

    fig, axes = plt.subplots(4, 2, figsize=figsize, dpi=dpi_val, constrained_layout=False)
    axes = axes.flatten()

    for i in range(8):
        ax = axes[i]
        ax.plot(x_axis, qpos_all[:, i], color='dodgerblue', linewidth=0.7, label='qpos')
        ax.axvline(x=current_step, color='green', linestyle='-', linewidth=0.7, label='Current Step' if i == 0 else None)
        ax.set_title(f"Joint {i+1}", fontsize=4, pad=0.7)
        ax.tick_params(axis='both', labelsize=3, length=1.5, width=0.2, pad=1)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune='both'))
        ax.grid(True, linestyle=':', linewidth=0.5, alpha=0.5)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.subplots_adjust(left=0.06, right=0.995, top=0.93, bottom=0.11, wspace=0.16, hspace=0.59)
    if handles:
        fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, -0.01), ncol=3, frameon=False, prop={'size':4})
    fig.suptitle('Qpos over time', fontsize=4, y=0.98)

    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=dpi_val, facecolor='white')
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf)

# 新增：一行三列拼图（右图等比留白，左中可拉伸）
def combine_frames_three(left_img, mid_img, right_img, size=(1280, 720)):
    grid_w, grid_h = size
    col_w = grid_w // 3

    # 为避免拉伸，所有列均使用等比缩放并在不足处留白
    left_resized = _resize_keep_aspect_with_padding(left_img, (col_w, grid_h), background=(255, 255, 255))
    mid_resized = _resize_keep_aspect_with_padding(mid_img, (col_w, grid_h), background=(255, 255, 255))
    right_resized = _resize_keep_aspect_with_padding(right_img, (col_w, grid_h), background=(255, 255, 255))

    # 右上角标题
    left_annot = _draw_title_top_right(left_resized, "Original")
    mid_annot = _draw_title_top_right(mid_resized, "Simulation")
    right_annot = _draw_title_top_right(right_resized, "Qpos Plot")

    canvas = Image.new('RGB', (grid_w, grid_h), color=(255, 255, 255))
    canvas.paste(left_annot, (0, 0))
    canvas.paste(mid_annot, (col_w, 0))
    canvas.paste(right_annot, (2 * col_w, 0))
    return canvas

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='从H5文件渲染机器人动作视频')
    parser.add_argument('--episode', required=False, help='输入的H5 episode文件路径', default='white_bottle_45_short/white_bottle_episode_0_20250928_165312.h5')
    parser.add_argument('--urdf', default='urdf/ridgeback_dual_panda2_nomobile.urdf', help='机器人URDF文件路径')
    parser.add_argument('--out_dir', default='episode_renders_filter', help='渲染帧和视频的输出目录')
    parser.add_argument('--fps', type=int, default=10, help='输出视频的帧率')
    parser.add_argument('--width', type=int, default=1280, help='渲染宽度')
    parser.add_argument('--height', type=int, default=720, help='渲染高度')
    
    args = parser.parse_args()

    # 检查文件和目录
    if not os.path.exists(args.episode):
        logger.error(f"H5文件不存在: {args.episode}")
        return
    if not os.path.exists(args.urdf):
        logger.error(f"URDF文件不存在: {args.urdf}")
        return
    os.makedirs(args.out_dir, exist_ok=True)
    
    start_time = time.time()

    # 1. 加载数据
    qpos_data = load_qpos_from_episode(args.episode)
    if qpos_data is None:
        return
    num_frames = len(qpos_data)

    # 新增：尝试加载H5中原始RGB帧
    rgb_frames = load_rgb_from_episode(args.episode)
    has_rgb = len(rgb_frames) == num_frames
    if not has_rgb and len(rgb_frames) > 0:
        logger.warning(f"RGB帧数量({len(rgb_frames)})与qpos帧数量({num_frames})不一致，将按可用范围使用。")

    # 2. 设置渲染环境
    pybullet_client, robot_id, arm_joints, finger_joint, view_mat, proj_mat = setup_pybullet_renderer(
        args.urdf, args.width, args.height
    )
    
    # 3. 循环渲染每一帧（保存为一行三列合成帧）
    logger.info(f"开始渲染 {num_frames} 帧图像...")
    for i, qpos in enumerate(qpos_data):
        try:
            # 仿真渲染
            rgb_frame = render_frame_from_qpos(
                robot_id, qpos, arm_joints, finger_joint,
                view_mat, proj_mat, args.width, args.height
            )
            sim_frame_pil = Image.fromarray(rgb_frame)

            # 中图左上角叠加 step 文本
            try:
                if sim_frame_pil.mode != "RGBA":
                    sim_frame_pil_rgba = sim_frame_pil.convert("RGBA")
                else:
                    sim_frame_pil_rgba = sim_frame_pil
                overlay = Image.new("RGBA", sim_frame_pil_rgba.size, (0, 0, 0, 0))
                draw = ImageDraw.Draw(overlay)
                try:
                    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
                except Exception:
                    font = ImageFont.load_default()
                info_text = f"Step: {i}"
                bbox = draw.textbbox((0, 0), info_text, font=font)
                tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
                pad = 8
                draw.rectangle((5, 5, 5 + tw + 2 * pad, 5 + th + 2 * pad), fill=(0, 0, 0, 180))
                draw.text((5 + pad, 5 + pad), info_text, font=font, fill=(255, 255, 255, 255))
                sim_frame_pil = Image.alpha_composite(sim_frame_pil_rgba, overlay).convert("RGB")
            except Exception as e:
                logger.warning(f"叠加Step文本失败: {e}")

            # 左图：原始帧（若无则使用仿真帧）
            if i < len(rgb_frames):
                left_frame_pil = rgb_frames[i]
            else:
                left_frame_pil = sim_frame_pil

            # 右图：qpos曲线+当前step
            plot_pil = create_qpos_plot(
                qpos_all=qpos_data,
                current_step=i,
                target_size=(args.width, args.height)
            )

            # 合成一行三列
            final_frame = combine_frames_three(
                left_img=left_frame_pil,
                mid_img=sim_frame_pil,
                right_img=plot_pil,
                size=(args.width*3, args.height)
            )

            # 保存合成帧
            frame_path = os.path.join(args.out_dir, f"frame_{i:05d}.png")
            final_frame.save(frame_path)

            if (i + 1) % 50 == 0:
                logger.info(f"已渲染 {i + 1}/{num_frames} 帧")
        
        except Exception as e:
            logger.error(f"处理帧 #{i} 时出错: {e}")
            break

    p.disconnect()
    logger.info("渲染完成，已断开PyBullet连接。")

    # 4. 使用ffmpeg将帧合成为视频
    video_filename = os.path.basename(args.episode).replace('.h5', '.mp4')
    mp4_path = os.path.join(args.out_dir, video_filename)
    
    ffmpeg_cmd = [
        "ffmpeg",
        "-y",  # 覆盖已存在的文件
        "-framerate", str(args.fps),
        "-i", os.path.join(args.out_dir, "frame_%05d.png"),
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        mp4_path
    ]
    
    logger.info(f"正在生成视频: {mp4_path}")
    try:
        subprocess.run(ffmpeg_cmd, check=True, capture_output=True, text=True)
        logger.info(f"视频已成功生成！")
    except FileNotFoundError:
        logger.warning("未找到ffmpeg命令。无法生成MP4视频。帧图像已保存在输出目录中。")
    except subprocess.CalledProcessError as e:
        logger.error(f"生成视频时出错: {e}")
        logger.error(f"FFmpeg stderr: {e.stderr}")

    # 打印最终统计信息
    elapsed_time = time.time() - start_time
    print("\n" + "="*50)
    print("H5 Episode渲染完成 - 最终统计信息:")
    print(f"总运行时间: {elapsed_time:.2f}秒")
    print(f"总帧数: {num_frames}")
    if elapsed_time > 0:
        print(f"平均渲染速度: {num_frames / elapsed_time:.2f} fps")
    print(f"输出目录: {args.out_dir}")
    print(f"视频文件: {mp4_path}")
    print("="*50)


if __name__ == "__main__":
    main()