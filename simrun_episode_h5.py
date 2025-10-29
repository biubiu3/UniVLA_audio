#!/usr/bin/env python3
"""
H5数据仿真回放脚本
从H5文件读取数据，在仿真环境中重现并导出视频
不包含网络推理，仅用于数据可视化
"""

import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import logging
import cv2
import h5py
import pybullet as p
import pybullet_data
import subprocess
import io
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

np.set_printoptions(formatter={"float": lambda x: "{0:0.3f}".format(x)})

# --- HELPER FUNCTIONS FOR IMAGE MANIPULATION ---

def _draw_title_top_right(pil_img, text, font_path="/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_size=20, margin=8, pad=6):
    """在图像右上角叠加标题"""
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

def create_qpos_plot(qpos_data, current_step, target_size=None, dpi=220):
    """创建整个episode的qpos可视化图表
    
    Args:
        qpos_data: 完整的qpos数据 (num_steps, 8)
        current_step: 当前步数，用红色竖线标记
        target_size: 目标尺寸 (width, height) in pixels
        dpi: DPI设置
    
    Returns:
        PIL.Image对象
    """
    if target_size is not None:
        fig_w_px, fig_h_px = target_size
        dpi_val = dpi
        figsize = (fig_w_px / dpi_val, fig_h_px / dpi_val)
    else:
        dpi_val = dpi
        figsize = (8, 10)

    fig, axes = plt.subplots(4, 2, figsize=figsize, dpi=dpi_val, constrained_layout=False)
    axes = axes.flatten()
    num_steps = len(qpos_data)
    x_axis = np.arange(num_steps)

    from matplotlib.ticker import FixedLocator

    for i in range(8):
        ax = axes[i]
        # 绘制整个episode的qpos曲线
        ax.plot(x_axis, qpos_data[:, i], label='Joint Position', color='dodgerblue', linewidth=0.8)
        
        # 用红色竖线标记当前步
        ax.axvline(x=current_step, color='red', linestyle='-', linewidth=1.0, label='Current Step' if i==0 else None)
        
        ax.set_title(f"Joint {i+1}", fontsize=6, pad=1.5)
        ax.tick_params(axis='both', labelsize=5, length=2, width=0.3, pad=1.5)
        
        # 横坐标显示合理的刻度数量
        max_ticks = 10
        step_size = max(1, num_steps // max_ticks)
        tick_positions = np.arange(0, num_steps, step_size)
        ax.xaxis.set_major_locator(FixedLocator(tick_positions))
        
        # 纵坐标限制刻度数量
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, prune='both'))
        
        ax.grid(True, linestyle=':', linewidth=0.5, alpha=0.5)
        ax.set_xlabel('Step', fontsize=5)
        ax.set_ylabel('Position', fontsize=5)

    # 调整子图间距
    fig.subplots_adjust(left=0.08, right=0.995, top=0.93, bottom=0.08, wspace=0.25, hspace=0.65)
    
    # 添加图例
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, -0.01), 
               ncol=2, frameon=False, prop={'size': 6})
    fig.suptitle('Episode Joint Positions', fontsize=7, y=0.98)

    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=dpi_val, facecolor='white')
    plt.close(fig)
    buf.seek(0)
    plot_img = Image.open(buf)
    return plot_img

def _resize_keep_aspect_with_padding(img, target_size, background=(255, 255, 255)):
    """保持纵横比缩放并填充"""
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

def combine_frames(gt_img, sim_img, plot_img, size=(1920, 1080)):
    """将GT、仿真和qpos图表组合成2x2布局
    
    Layout:
    +-------------+-------------+
    |  GT Image   |  Sim Image  |
    +-------------+-------------+
    | Qpos Plot   | Qpos Plot   |
    | (left half) |(right half) |
    +-------------+-------------+
    """
    grid_w, grid_h = size
    quad_w, quad_h = grid_w // 2, grid_h // 2
    
    resample_filter = Image.Resampling.LANCZOS if hasattr(Image, 'Resampling') else Image.LANCZOS
    
    # 上半部分：GT和仿真图像（保持原始比例）
    gt_img_resized = _resize_keep_aspect_with_padding(gt_img, (quad_w, quad_h))
    sim_img_resized = _resize_keep_aspect_with_padding(sim_img, (quad_w, quad_h))
    
    # 下半部分：qpos图表占据整个下半部分
    plot_img_resized = plot_img.resize((grid_w, quad_h), resample_filter)
    
    # 添加标题
    gt_img_annot = _draw_title_top_right(gt_img_resized, "Ground Truth", font_size=24)
    sim_img_annot = _draw_title_top_right(sim_img_resized, "Simulation", font_size=24)
    
    # 组合图像
    combined_image = Image.new('RGB', (grid_w, grid_h))
    combined_image.paste(gt_img_annot, (0, 0))
    combined_image.paste(sim_img_annot, (quad_w, 0))
    combined_image.paste(plot_img_resized, (0, quad_h))
    
    return combined_image

# --- END HELPER FUNCTIONS ---


if __name__ == "__main__":
    # 配置参数
    episode_path = "white_bottle_full_filtered/white_bottle_episode_5_20251012_143948.h5"
    urdf_path = "urdf/ridgeback_dual_panda2_nomobile.urdf"
    out_dir = "simulation_replay"
    width, height = 1920, 1080  # 提高分辨率以获得更好的视觉效果
    fps = 5

    os.makedirs(out_dir, exist_ok=True)

    # 加载H5数据
    logger.info(f"Loading episode data from {episode_path}")
    with h5py.File(episode_path, 'r') as f:
        rgb_sizes = f["rgb_sizes"][:]
        rgb_data = f["rgb_data"][:]
        proprio = np.array(f["proprio"])
        
        # 解码图像
        decoded_images = []
        rgb_ptr = 0
        for sz in rgb_sizes:
            rgb_bytes = rgb_data[rgb_ptr:rgb_ptr+sz].tobytes()
            rgb_ptr += sz
            rgb_img = cv2.imdecode(np.frombuffer(rgb_bytes, np.uint8), cv2.IMREAD_COLOR)
            decoded_images.append(rgb_img)
        
        # 转换为RGB格式
        images = []
        for raw_image in decoded_images:
            raw_image = cv2.cvtColor(raw_image, cv2.COLOR_BGR2RGB)
            images.append(raw_image)
        
        logger.info(f"Loaded {len(images)} frames from H5 file")
        logger.info(f"Qpos data shape: {proprio.shape}")

    # 初始化PyBullet仿真环境
    logger.info("Initializing PyBullet simulation")
    client = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.resetSimulation()
    p.setGravity(0, 0, -9.8)
    p.loadURDF("plane.urdf")
    robot_id = p.loadURDF(urdf_path, useFixedBase=True, flags=p.URDF_USE_INERTIA_FROM_FILE)

    # 获取关节索引
    num_joints = p.getNumJoints(robot_id)
    name_to_index = {}
    for i in range(num_joints):
        info = p.getJointInfo(robot_id, i)
        jname = info[1].decode('utf-8') if isinstance(info[1], (bytes, bytearray)) else str(info[1])
        name_to_index[jname] = i

    joint_names = ['left_arm_joint1', 'left_arm_joint2', 'left_arm_joint3', 'left_arm_joint4', 
                   'left_arm_joint5', 'left_arm_joint6', 'left_arm_joint7']
    arm_target_joints = [name_to_index[name] for name in joint_names if name in name_to_index]
    finger_idx = name_to_index.get("left_arm_finger_joint1", None)

    # 设置相机视角
    view_eye = [1.5, 0.0, 1.0]
    view_target = [0.0, 0.0, 1.2]
    view_up = [0.0, 0.0, 1.0]
    view_matrix = p.computeViewMatrix(view_eye, view_target, view_up)
    # 修正投影矩阵的宽高比，使用上半部分象限的比例
    quad_aspect = float(width//2) / (height//2)
    proj_matrix = p.computeProjectionMatrixFOV(fov=60.0, aspect=quad_aspect, 
                                               nearVal=0.01, farVal=100.0)
    
    # 提取整个episode的qpos数据（前8个关节）
    qpos_episode = proprio[:, :8]
    
    # 主循环：回放数据
    logger.info("Starting simulation replay")
    for step_idx in range(len(images)):
        if step_idx % 10 == 0:
            logger.info(f"Processing frame {step_idx}/{len(images)}")
        
        # 获取当前帧的qpos
        current_qpos = proprio[step_idx][:8]
        
        # 应用关节状态到机器人
        for jid, val in zip(arm_target_joints, current_qpos[:7]):
            p.resetJointState(robot_id, jid, float(val))
        
        # 设置夹爪状态
        if finger_idx is not None and len(current_qpos) >= 8:
            grip_cmd = float(current_qpos[7])
            if grip_cmd > 0.2:
                p.resetJointState(robot_id, finger_idx, 0.0)  # 打开
            elif grip_cmd < -0.2:
                p.resetJointState(robot_id, finger_idx, 0.05)  # 关闭
        
        # 仿真步进
        for _ in range(10):
            p.stepSimulation()
        
        # 渲染仿真画面（使用上半部分象限的尺寸）
        quad_w, quad_h = width // 2, height // 2
        img = p.getCameraImage(width=quad_w, height=quad_h, 
                              viewMatrix=view_matrix, 
                              projectionMatrix=proj_matrix, 
                              renderer=p.ER_TINY_RENDERER)
        rgba = np.reshape(np.array(img[2], dtype=np.uint8), (quad_h, quad_w, 4))
        rgb = rgba[:, :, :3]
        sim_frame_pil = Image.fromarray(rgb)
        
        # 添加步数信息到仿真帧
        try:
            if sim_frame_pil.mode != "RGBA":
                sim_frame_pil = sim_frame_pil.convert("RGBA")
            try:
                font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
            except Exception:
                font = ImageFont.load_default()
            
            info_text = f"Frame: {step_idx}/{len(images)}"
            overlay = Image.new("RGBA", sim_frame_pil.size, (0, 0, 0, 0))
            draw_overlay = ImageDraw.Draw(overlay)
            bbox = draw_overlay.textbbox((0, 0), info_text, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            rect = (5, 5, 5 + tw + 10, 5 + th + 10)
            draw_overlay.rectangle(rect, fill=(0, 0, 0, 180))
            draw_overlay.text((10, 10), info_text, font=font, fill=(255, 255, 255, 255))
            sim_frame_pil = Image.alpha_composite(sim_frame_pil, overlay).convert("RGB")
        except Exception as e:
            logger.warning(f"Failed to draw text on image: {e}")
            sim_frame_pil = sim_frame_pil.convert("RGB")
        
        # 获取ground truth图像
        gt_frame_pil = Image.fromarray(images[step_idx])
        
        # 创建qpos可视化图表
        plot_pil = create_qpos_plot(
            qpos_data=qpos_episode,
            current_step=step_idx,
            target_size=(width, height // 2),
            dpi=200
        )
        
        # 合并GT、仿真和qpos图表
        final_frame = combine_frames(gt_frame_pil, sim_frame_pil, plot_pil, size=(width, height))
        
        # 保存帧
        frame_path = os.path.join(out_dir, f"frame_{step_idx:04d}.png")
        final_frame.save(frame_path)
    
    # 断开PyBullet连接
    p.disconnect()
    logger.info("Simulation replay completed")

    # 生成视频
    mp4_path = os.path.join(out_dir, "simulation_replay.mp4")
    logger.info(f"Creating video: {mp4_path}")
    ffmpeg_cmd = [
        "ffmpeg", "-y", 
        "-framerate", str(fps), 
        "-i", os.path.join(out_dir, "frame_%04d.png"), 
        "-c:v", "libx264", 
        "-pix_fmt", "yuv420p", 
        mp4_path
    ]
    
    try:
        subprocess.run(ffmpeg_cmd, check=True)
        logger.info(f"Video saved to: {mp4_path}")
    except FileNotFoundError:
        logger.warning("ffmpeg not found. Install ffmpeg to create MP4 video. Frames are saved in PNG format.")
    except subprocess.CalledProcessError as e:
        logger.error(f"Error creating video: {e}. Frames are saved in PNG format.")

    logger.info(f"\nReplay completed! Output saved to: {out_dir}")
    logger.info(f"Total frames processed: {len(images)}")