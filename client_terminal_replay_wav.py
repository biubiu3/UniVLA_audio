#!/usr/bin/env python3
"""
终端客户端脚本 (B)
重放采集的相机图像和机械臂qpos，发送到云端推理，接收动作预测
MODIFIED: 添加音频支持和音频波形叠加
"""

import os
import time
import json
import base64
import asyncio
import websockets
import numpy as np
import cv2
from PIL import Image
# 新增：用于叠字和字体
from PIL import ImageDraw, ImageFont
from io import BytesIO
import logging
import threading
import queue
import gzip
from collections import deque
import h5py
import pybullet as p
import pybullet_data
import subprocess
import torch
# 新增：绘图与合成
import io
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
# 新增：保存音频为wav
import soundfile as sf

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class PerformanceMonitor:
    """性能监控类"""
    def __init__(self, window_size=100):
        self.window_size = window_size
        self.network_delays = deque(maxlen=window_size)
        self.pure_network_delays = deque(maxlen=window_size)  # 纯网络延迟
        self.total_delays = deque(maxlen=window_size)
        self.inference_times = deque(maxlen=window_size)
        
    def add_measurement(self, network_delay, pure_network_delay, total_delay, inference_time):
        self.network_delays.append(network_delay)
        self.pure_network_delays.append(pure_network_delay)
        self.total_delays.append(total_delay)
        self.inference_times.append(inference_time)
        
    def get_statistics(self):
        if not self.network_delays:
            return {}
            
        return {
            'network_delay_avg': np.mean(self.network_delays),
            'network_delay_std': np.std(self.network_delays),
            'network_delay_min': np.min(self.network_delays),
            'network_delay_max': np.max(self.network_delays),
            'pure_network_delay_avg': np.mean(self.pure_network_delays),
            'pure_network_delay_std': np.std(self.pure_network_delays),
            'pure_network_delay_min': np.min(self.pure_network_delays),
            'pure_network_delay_max': np.max(self.pure_network_delays),
            'total_delay_avg': np.mean(self.total_delays),
            'inference_time_avg': np.mean(self.inference_times),
            'sample_count': len(self.network_delays)
        }

class MockDataGenerator:
    """模拟数据生成器"""
    def __init__(self, image_size=(640, 480)):
        self.image_size = image_size
        self.step_count = 0
        
        # 创建一个基础图像模板
        self.base_image = self.create_base_image()
        
        # 模拟机械臂关节角度变化
        self.base_qpos = np.array([0.0, -0.5, 0.0, -2.0, 0.0, 1.5, 0.785, 0.04])
        
    def create_base_image(self):
        """创建基础图像模板"""
        # 创建一个有颜色渐变的图像
        img = np.zeros((*self.image_size, 3), dtype=np.uint8)
        
        # 添加渐变背景
        for i in range(self.image_size[0]):
            for j in range(self.image_size[1]):
                img[i, j, 0] = int(255 * i / self.image_size[0])  # Red gradient
                img[i, j, 1] = int(255 * j / self.image_size[1])  # Green gradient
                img[i, j, 2] = 128  # Constant blue
        
        # 添加一些几何形状
        center = (self.image_size[1]//2, self.image_size[0]//2)
        cv2.circle(img, center, 30, (255, 255, 255), -1)
        cv2.rectangle(img, (50, 50), (100, 100), (0, 255, 255), -1)
        
        return img
    
    def get_mock_data(self):
        """获取模拟数据"""
        # 生成变化的图像
        img = self.base_image.copy()
        
        # 添加随机噪声
        noise = np.random.randint(-20, 21, img.shape, dtype=np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        
        # 添加移动的圆点
        x = int(112 + 50 * np.sin(self.step_count * 0.1))
        y = int(112 + 30 * np.cos(self.step_count * 0.15))
        cv2.circle(img, (x, y), 10, (255, 0, 0), -1)
        
        # 生成变化的qpos
        qpos = self.base_qpos.copy()
        for i in range(7):  # 前7个关节
            qpos[i] += 0.1 * np.sin(self.step_count * 0.05 + i * 0.5)
        
        # 夹爪状态变化
        qpos[7] = 0.04 + 0.02 * np.sin(self.step_count * 0.03)
        
        self.step_count += 1
        return img, qpos

class RobotController:
    """机器人控制器（模拟）"""
    def __init__(self):
        self.current_qpos = np.zeros(8)
        self.target_action = np.zeros(8)
        
    def update_action(self, action):
        """更新目标动作"""
        self.target_action = np.array(action)
        logger.debug(f"接收到新动作: {action[:3]}")
        
    def execute_action(self):
        """执行动作（模拟）"""
        # 简单的平滑控制
        self.current_qpos = 0.9 * self.current_qpos + 0.1 * self.target_action
        
    def get_current_qpos(self):
        """获取当前关节位置"""
        return self.current_qpos.copy()

class CloudInferenceClient:
    def __init__(self, server_uri="ws://192.168.6.3:18001"):
        self.server_uri = server_uri
        
        # 连接状态
        self.connected = False
        self.websocket = None
        
        # 性能监控
        self.performance_monitor = PerformanceMonitor()
        
        # 统计变量
        self.frame_count = 0
        # 新增：重连相关
        self._reconnect_lock = asyncio.Lock()

    def encode_image_base64(self, image):
        """将图像编码为base64，确保为RGB并缩放到224x224"""
        try:
            # 将 numpy 数组或 PIL.Image 统一为 PIL.Image（RGB）
            if isinstance(image, np.ndarray):
                if image.ndim == 3 and image.shape[2] == 3:
                    pil_image = Image.fromarray(image)
                else:
                    pil_image = Image.fromarray(image).convert('RGB')
            elif isinstance(image, Image.Image):
                pil_image = image.convert('RGB')
            else:
                logger.error(f"不支持的图像类型: {type(image)}")
                return None

            # 检查并调整图像大小到 224x224
            target_size = (224, 224)
            if pil_image.size != target_size:
                pil_image = pil_image.resize(target_size, resample=Image.LANCZOS)
                logger.debug(f"图像已缩放到 {target_size}")

            # 压缩图像为JPEG
            buffer = BytesIO()
            pil_image.save(buffer, format='JPEG', quality=85)
            
            # 编码为base64
            encoded = base64.b64encode(buffer.getvalue()).decode('utf-8')
            return encoded
            
        except Exception as e:
            logger.error(f"图像编码失败: {e}")
            return None

    # MODIFIED: 添加音频编码函数
    def encode_audio_base64(self, audio):
        """将音频numpy数组编码为base64"""
        try:
            if audio is None:
                return None
            # 确保是float32类型
            if audio.dtype != np.float32:
                audio = audio.astype(np.float32)
            # 转换为字节
            audio_bytes = audio.tobytes()
            # 编码为base64
            encoded = base64.b64encode(audio_bytes).decode('utf-8')
            return encoded
        except Exception as e:
            logger.error(f"音频编码失败: {e}")
            return None

    def compress_data(self, data):
        """压缩数据"""
        try:
            json_str = json.dumps(data)
            compressed = gzip.compress(json_str.encode('utf-8'))
            return compressed
        except Exception as e:
            logger.error(f"数据压缩失败: {e}")
            return None

    def decompress_data(self, compressed_data):
        """解压数据"""
        try:
            if isinstance(compressed_data, bytes):
                decompressed = gzip.decompress(compressed_data)
                return json.loads(decompressed.decode('utf-8'))
            else:
                return json.loads(compressed_data)
        except Exception as e:
            logger.error(f"数据解压失败: {e}")
            return None

    async def connect(self):
        """连接到云端服务器"""
        max_retries = 5
        retry_delay = 2.0
        for attempt in range(max_retries):
            try:
                logger.info(f"尝试连接服务器 {self.server_uri} (第{attempt+1}次)")
                self.websocket = await websockets.connect(
                    self.server_uri,
                    max_size=10 * 1024 * 1024,
                    # 调整心跳设置，容忍更大的超时，减少误判断开
                    ping_interval=20,
                    ping_timeout=60,
                    close_timeout=10,
                )
                self.connected = True
                logger.info("成功连接到云端服务器")
                return True
            except Exception as e:
                logger.warning(f"连接失败 (第{attempt+1}次): {e}")
                if attempt < max_retries - 1:
                    await asyncio.sleep(retry_delay)
                    retry_delay *= 1.5
        logger.error("无法连接到服务器")
        return False

    async def ensure_connection(self):
        """若未连接则尝试重连（带互斥，避免并发重连）"""
        if self.connected and self.websocket:
            return True
        async with self._reconnect_lock:
            if self.connected and self.websocket:
                return True
            return await self.connect()

    async def inference(self, image, qpos, task_instruction, chunk_size=32, audio=None):
        """发送推理请求并返回结果（支持action chunk和音频），带自动重连与一次重试"""
        # 若未连接，先尝试建立连接
        if not await self.ensure_connection():
            logger.error("未连接到服务器")
            return None
        try:
            preprocess_start = time.time()
            base64_image = self.encode_image_base64(image)
            if base64_image is None:
                return None

            data = {
                'image': base64_image,
                'qpos': qpos.tolist(),
                'task_instruction': task_instruction,
                'chunk_size': int(chunk_size),
                'timestamp': preprocess_start
            }
            
            # MODIFIED: 添加音频数据（如果有）
            if audio is not None:
                base64_audio = self.encode_audio_base64(audio)
                if base64_audio is not None:
                    data['audio'] = base64_audio
                    logger.debug(f"已编码音频数据，原始长度: {len(audio)}")
            
            compressed_data = self.compress_data(data)
            if compressed_data is None:
                return None

            async def _send_and_recv():
                send_timestamp = time.time()
                await self.websocket.send(compressed_data)
                response_data = await self.websocket.recv()
                receive_timestamp = time.time()
                return response_data, send_timestamp, receive_timestamp

            # 发送并接收，失败时重连重试一次
            for attempt in range(2):
                try:
                    response_data, send_timestamp, receive_timestamp = await _send_and_recv()
                    response = self.decompress_data(response_data)
                    if response is None:
                        return None

                    pure_network_delay = receive_timestamp - send_timestamp
                    total_delay = receive_timestamp - preprocess_start
                    preprocess_time = send_timestamp - preprocess_start
                    inference_time = float(response.get('inference_time', 0.0))

                    # 按新定义：网络延迟 = 总延迟 - 推理时间（下限为0）
                    network_delay = max(0.0, total_delay - inference_time)

                    # 把新的网络延迟写入监控；纯网络延迟保持为收发间隔
                    self.performance_monitor.add_measurement(
                        network_delay,
                        pure_network_delay,
                        total_delay,
                        inference_time
                    )
                    self.frame_count += 1

                    # 兼容不同字段名，统一为 numpy (L, 8)
                    action_chunk = None
                    if isinstance(response.get('predicted_action_chunk'), (list, tuple)):
                        action_chunk = np.array(response['predicted_action_chunk'], dtype=float)
                    elif isinstance(response.get('predicted_actions'), (list, tuple)):
                        action_chunk = np.array(response['predicted_actions'], dtype=float)
                    elif response.get('predicted_action') is not None:
                        action_chunk = np.array([response['predicted_action']], dtype=float)
                    if action_chunk is not None and action_chunk.ndim == 1:
                        action_chunk = action_chunk[None, :]  # (1,8)

                    return {
                        'response': response,
                        'predicted_action_chunk': action_chunk,
                        'pure_network_delay': pure_network_delay,
                        'total_delay': total_delay,
                        'inference_time': inference_time
                    }
                except (websockets.exceptions.ConnectionClosed, websockets.exceptions.ConnectionClosedOK, websockets.exceptions.ConnectionClosedError) as e:
                    logger.warning(f"WebSocket连接已关闭或异常: {e}，尝试重连并重试({attempt+1}/2)")
                    # 标记断开并尝试重连
                    self.connected = False
                    try:
                        if self.websocket:
                            await self.websocket.close()
                    except Exception:
                        pass
                    self.websocket = None
                    if not await self.ensure_connection():
                        break  # 重连失败，退出重试
                except Exception as e:
                    logger.error(f"发送推理请求失败: {e}")
                    break
            return None
        except Exception as e:
            logger.error(f"发送推理请求失败(外层): {e}")
            return None

    async def close(self):
        """关闭连接"""
        try:
            if self.websocket:
                await self.websocket.close()
        finally:
            self.websocket = None
            self.connected = False

    def get_statistics(self):
        """对外暴露统计接口"""
        return self.performance_monitor.get_statistics()

def load_episode_data(episode_path):
    """加载H5文件中的episode数据"""
    logger.info(f"从 {episode_path} 加载episode数据")
    
    with h5py.File(episode_path, 'r') as f:
        rgb_sizes = f["rgb_sizes"][:]
        rgb_data = f["rgb_data"][:]
        proprio = np.array(f["proprio"])
        
        # MODIFIED: 加载音频数据（如果存在）
        audio_data = None
        if "audio" in f:
            audio_data = f["audio"][...]
            logger.info(f"成功加载音频数据，形状: {audio_data.shape}")
        else:
            logger.warning("H5文件中未找到音频数据")
        
        # 解码图像
        decoded_images = []
        rgb_ptr = 0
        for sz in rgb_sizes:
            rgb_bytes = rgb_data[rgb_ptr:rgb_ptr+sz].tobytes()
            rgb_ptr += sz
            rgb_img = cv2.imdecode(np.frombuffer(rgb_bytes, np.uint8), cv2.IMREAD_COLOR)
            decoded_images.append(rgb_img)
        
        # 处理图像
        images = []
        for raw_image in decoded_images:
            raw_image = cv2.cvtColor(raw_image, cv2.COLOR_BGR2RGB)
            image_tensor = torch.from_numpy(raw_image).float()
            resized_image = torch.nn.functional.interpolate(
                image_tensor.permute(2, 0, 1).unsqueeze(0),
                size=(224, 224), mode='bilinear', align_corners=False
            )[0]
            images.append(resized_image)
        
        images = torch.stack(images, dim=0)
        
    logger.info(f"成功加载 {len(images)} 帧图像数据")
    # MODIFIED: 返回音频数据
    return images, proprio, audio_data

def setup_pybullet_renderer(urdf_path, width=1280, height=720):
    """设置PyBullet渲染环境"""
    client = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.resetSimulation()
    p.setGravity(0, 0, -9.8)
    p.loadURDF("plane.urdf")
    robot_id = p.loadURDF(urdf_path, useFixedBase=True, flags=p.URDF_USE_INERTIA_FROM_FILE)
    
    # 获取关节映射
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

    # 设置摄像头视角
    view_eye = [1.5, 0.0, 1.0]
    view_target = [0.0, 0.0, 1.2]
    view_up = [0.0, 0.0, 1.0]
    view_matrix = p.computeViewMatrix(view_eye, view_target, view_up)
    proj_matrix = p.computeProjectionMatrixFOV(fov=60.0, aspect=float(width)/height, nearVal=0.01, farVal=100.0)
    
    return client, robot_id, arm_target_joints, finger_idx, view_matrix, proj_matrix

def render_frame(robot_id, predicted_action, arm_target_joints, finger_idx, view_matrix, proj_matrix, width, height):
    """渲染单帧图像"""
    # 更新机器人状态
    for jid, val in zip(arm_target_joints, predicted_action[:7]):
        p.resetJointState(robot_id, jid, float(val))

    if finger_idx is not None and len(predicted_action) >= 8:
        grip_cmd = float(predicted_action[7])
        if grip_cmd > 0.2:
            p.resetJointState(robot_id, finger_idx, 0.0)
        elif grip_cmd < -0.2:
            p.resetJointState(robot_id, finger_idx, 0.05)

    # 物理仿真步进
    for _ in range(10):
        p.stepSimulation()

    # 获取渲染图像
    img = p.getCameraImage(width=width, height=height, viewMatrix=view_matrix, 
                          projectionMatrix=proj_matrix, renderer=p.ER_TINY_RENDERER)
    rgba = np.reshape(np.array(img[2], dtype=np.uint8), (height, width, 4))
    rgb = rgba[:, :, :3]
    
    return rgb

# --- 新增：绘图与拼图工具 ---
def create_action_plot(predicted_chunk, gt_qpos_chunk, action_exec_horizon, current_step_in_chunk, target_size=None, dpi=220):
    """生成动作/GT对比图，返回PIL图像"""
    if target_size is not None:
        fig_w_px, fig_h_px = target_size
        dpi_val = dpi
        figsize = (fig_w_px / dpi_val, fig_h_px / dpi_val)
    else:
        dpi_val = dpi
        figsize = (8, 10)

    fig, axes = plt.subplots(4, 2, figsize=figsize, dpi=dpi_val, constrained_layout=False)
    axes = axes.flatten()
    num_steps = len(gt_qpos_chunk)
    x_axis = np.arange(num_steps)

    from matplotlib.ticker import FixedLocator

    for i in range(8):
        ax = axes[i]
        ax.plot(x_axis, gt_qpos_chunk[:, i], label='Ground Truth qpos', color='dodgerblue', linewidth=0.5, linestyle='--')
        ax.plot(x_axis, predicted_chunk[:num_steps, i], label='Predicted Action', color='crimson', linewidth=0.7)
        ax.axvline(x=current_step_in_chunk, color='green', linestyle='-', linewidth=0.7, label='Current Step' if i==0 else None)
        if 0 <= action_exec_horizon <= num_steps:
            ax.axvline(x=action_exec_horizon, color='orange', linestyle='-', linewidth=0.6, label='Exec Horizon' if i==0 else None)
        ax.set_title(f"Joint {i+1}", fontsize=3, pad=0.7)
        ax.tick_params(axis='both', labelsize=3, length=1.5, width=0.2, pad=1)
        even_ticks = np.arange(0, num_steps, 2)
        if even_ticks.size == 0:
            even_ticks = np.array([0])
        ax.xaxis.set_major_locator(FixedLocator(even_ticks))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune='both'))
        ax.grid(True, linestyle=':', linewidth=0.5, alpha=0.5)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.subplots_adjust(left=0.06, right=0.995, top=0.93, bottom=0.11, wspace=0.16, hspace=0.59)
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, -0.01), ncol=4, frameon=False, prop={'size':4})
    fig.suptitle('Actions vs. Ground Truth Qpos', fontsize=4, y=0.98)

    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=dpi_val, facecolor='white')
    plt.close(fig)
    buf.seek(0)
    plot_img = Image.open(buf)
    return plot_img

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

def combine_frames(inference_img, gt_img, sim_img, plot_img, size=(1280, 720)):
    """把四张图拼为2x2: TL推理帧, TR GT帧, BL仿真帧, BR曲线图"""
    grid_w, grid_h = size
    q_w, q_h = grid_w // 2, grid_h // 2

    resample_filter = Image.Resampling.LANCZOS if hasattr(Image, 'Resampling') else Image.LANCZOS
    inf_img_resized = inference_img.resize((q_w, q_h), resample_filter)
    gt_img_resized = gt_img.resize((q_w, q_h), resample_filter)
    sim_img_resized = sim_img.resize((q_w, q_h), resample_filter)
    plot_img_resized = _resize_keep_aspect_with_padding(plot_img, (q_w, q_h), background=(255, 255, 255))

    inf_img_annot = _draw_title_top_right(inf_img_resized, "Inference")
    gt_img_annot = _draw_title_top_right(gt_img_resized, "Ground Truth")
    sim_img_annot = _draw_title_top_right(sim_img_resized, "Simulation")
    plot_img_annot = _draw_title_top_right(plot_img_resized, "Action/Qpos Plot")

    combined_image = Image.new('RGB', (grid_w, grid_h))
    combined_image.paste(inf_img_annot, (0, 0))
    combined_image.paste(gt_img_annot, (q_w, 0))
    combined_image.paste(sim_img_annot, (0, q_h))
    combined_image.paste(plot_img_annot, (q_w, q_h))
    return combined_image
# --- 结束：绘图与拼图工具 ---

# NEW: 音频波形叠加函数（从 real_world_deployment_chunk_qwen.py 复制）
def overlay_audio_waveform(image_pil, audio_data, overlay_width=80, overlay_height=40, 
                          sample_rate=16000, debug_dir=None):
    """
    在PIL图像的左下角叠加音频波形图
    
    参数:
        image_pil: PIL.Image对象
        audio_data: numpy数组，音频数据
        overlay_width: 波形图宽度
        overlay_height: 波形图高度
        sample_rate: 音频采样率
        debug_dir: 调试目录路径，如果提供则保存调试图像
    
    返回:
        叠加后的PIL.Image对象
    """
    # 创建音频波形图
    fig, ax = plt.subplots(figsize=(overlay_width/100, overlay_height/100), dpi=100)
    
    # 绘制波形
    time_axis = np.linspace(0, len(audio_data)/sample_rate, len(audio_data))
    ax.plot(time_axis, audio_data, linewidth=0.5, color='blue')
    ax.set_ylim(-1.0, 1.0)
    ax.set_xlim(0, time_axis[-1])
    
    # 移除所有坐标轴、刻度和文字
    ax.axis('off')
    
    # 去除边距
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    
    # 转换为图像
    buf = BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
    buf.seek(0)
    waveform_img = Image.open(buf).convert('RGB')
    plt.close(fig)
    
    # 将音频波形覆盖到图像左下角
    result_image = image_pil.copy()
    audio_overlay = waveform_img.resize((overlay_width, overlay_height))
    paste_y = result_image.height - audio_overlay.height
    result_image.paste(audio_overlay, (0, paste_y))
    
    # 保存调试图像
    if debug_dir is not None:
        os.makedirs(debug_dir, exist_ok=True)
        debug_path = os.path.join(debug_dir, f"frame_with_audio_overlay.png")
        result_image.save(debug_path)
    
    return result_image

async def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='机器人云端推理客户端 - H5文件回放')
    parser.add_argument('--server', default='ws://192.168.6.3:18001', help='服务器地址')
    parser.add_argument('--episode', default='white_bottle_empty_filtered/white_bottle_episode_12_20251012_123428.h5', help='H5文件路径')
    parser.add_argument('--urdf', default='urdf/ridgeback_dual_panda2_nomobile.urdf', help='URDF文件路径')
    parser.add_argument('--out_dir', default='inference_renders_client', help='输出目录')
    parser.add_argument('--task', default='Pick up the bottle and place it in the designated boxes according to the sound.', help='任务描述')
    parser.add_argument('--fps', type=int, default=10, help='视频帧率')
    parser.add_argument('--width', type=int, default=1280, help='渲染宽度')
    parser.add_argument('--height', type=int, default=720, help='渲染高度')
    # 新增：chunk长度与每次执行步数
    parser.add_argument('--chunk_size', type=int, default=32, help='单次推理返回的动作序列长度')
    parser.add_argument('--exec_horizon', type=int, default=32, help='每次实际执行的动作步数')
    # 新增：音频采样率参数
    parser.add_argument('--audio_sample_rate', type=int, default=16000, help='音频采样率')
    # 新增：音频波形叠加参数
    parser.add_argument('--enable_audio_overlay', action='store_true', default=False, help='启用音频波形叠加到输入图像')
    parser.add_argument('--audio_overlay_width', type=int, default=80, help='音频波形叠加宽度')
    parser.add_argument('--audio_overlay_height', type=int, default=40, help='音频波形叠加高度')
    # 新增：外部音频目录参数
    parser.add_argument('--external_audio_dir', default='audio', help='外部wav音频文件目录')
    args = parser.parse_args()
    
    # 检查文件是否存在
    if not os.path.exists(args.episode):
        logger.error(f"H5文件不存在: {args.episode}")
        return
        
    if not os.path.exists(args.urdf):
        logger.error(f"URDF文件不存在: {args.urdf}")
        return
    
    # 新增：加载外部音频文件列表
    external_audio_files = []
    if os.path.exists(args.external_audio_dir):
        # 获取所有wav文件并按名称排序
        wav_files = sorted([f for f in os.listdir(args.external_audio_dir) if f.endswith('.wav')])
        external_audio_files = [os.path.join(args.external_audio_dir, f) for f in wav_files]
        logger.info(f"从 {args.external_audio_dir} 加载了 {len(external_audio_files)} 个外部音频文件")
        for i, f in enumerate(external_audio_files[:5]):  # 显示前5个文件
            logger.info(f"  [{i}] {os.path.basename(f)}")
        if len(external_audio_files) > 5:
            logger.info(f"  ... 还有 {len(external_audio_files) - 5} 个文件")
    else:
        logger.warning(f"外部音频目录不存在: {args.external_audio_dir}")
    
    # 创建输出目录
    os.makedirs(args.out_dir, exist_ok=True)
    # 新增：创建音频输出目录
    audio_out_dir = os.path.join(args.out_dir, "audio")
    os.makedirs(audio_out_dir, exist_ok=True)
    # 新增：创建音频叠加调试目录（如果启用）
    audio_overlay_debug_dir = None
    if args.enable_audio_overlay:
        audio_overlay_debug_dir = os.path.join(args.out_dir, "audio_overlay_debug")
        os.makedirs(audio_overlay_debug_dir, exist_ok=True)
    
    # 创建云端推理客户端
    client = CloudInferenceClient(server_uri=args.server)
    
    # 统计变量
    start_time = time.time()
    
    try:
        # 连接服务器
        if not await client.connect():
            return
        
        # MODIFIED: 加载episode数据（包括音频）
        images, proprio, audio_data = load_episode_data(args.episode)
        
        # 设置PyBullet渲染环境
        pybullet_client, robot_id, arm_target_joints, finger_idx, view_matrix, proj_matrix = setup_pybullet_renderer(
            args.urdf, args.width, args.height
        )
        
        logger.info(f"开始处理 {len(images)} 帧数据（按chunk推理，执行{args.exec_horizon}步/次）")
        
        predicted_actions = []
        processed_frames = 0
        # 新增：外部音频文件索引
        external_audio_index = 0

        # 改造：按chunk推理、执行多步，并生成2x2合成图
        step_idx = 0
        while step_idx < len(images):
            try:
                # 当前用于推理的帧
                image_tensor = images[step_idx]
                image_pil = Image.fromarray(np.transpose(image_tensor.cpu().numpy().astype(np.uint8), (1, 2, 0)))
                proprio_tensor = torch.from_numpy(proprio[step_idx][:8]).float()
                if proprio_tensor.dim() == 1:
                    proprio_tensor = proprio_tensor.unsqueeze(0)
                
                # MODIFIED: 优先使用外部wav文件，用完后才使用H5中的音频
                audio_np = None
                audio_source = "None"
                
                # 检查是否还有外部音频文件可用
                if external_audio_index < len(external_audio_files):
                    # 使用外部wav文件
                    try:
                        external_wav_path = external_audio_files[external_audio_index]
                        audio_np, sample_rate = sf.read(external_wav_path)
                        # 确保是float32格式
                        audio_np = audio_np.astype(np.float32)
                        # 如果是立体声，取单声道
                        if audio_np.ndim == 2:
                            audio_np = audio_np.mean(axis=1)
                        audio_source = f"External:{os.path.basename(external_wav_path)}"
                        logger.debug(f"步骤 {step_idx} 使用外部音频文件 [{external_audio_index}]: {os.path.basename(external_wav_path)}, 形状: {audio_np.shape}")
                        external_audio_index += 1
                    except Exception as e:
                        logger.warning(f"读取外部音频文件失败: {e}，回退到H5音频")
                        audio_np = None
                        audio_source = "None"
                
                # 如果没有外部音频或读取失败，使用H5中的音频
                if audio_np is None and audio_data is not None and step_idx < len(audio_data):
                    audio_np = audio_data[step_idx]
                    audio_source = "H5"
                    logger.debug(f"步骤 {step_idx} 使用H5音频数据，形状: {audio_np.shape}")
                
                # 保存当前使用的音频为wav文件（用于调试）
                if audio_np is not None:
                    try:
                        audio_file_path = os.path.join(audio_out_dir, f"audio_frame_{step_idx:04d}.wav")
                        audio_to_save = audio_np.astype(np.float32) if audio_np.dtype != np.float32 else audio_np
                        if audio_to_save.ndim == 2 and audio_to_save.shape[0] < audio_to_save.shape[1]:
                            audio_to_save = audio_to_save.T
                        sf.write(audio_file_path, audio_to_save, args.audio_sample_rate)
                        logger.debug(f"已保存音频到: {audio_file_path}")
                    except Exception as e:
                        logger.warning(f"保存音频文件失败: {e}")
                
                # NEW: 如果启用音频叠加，创建叠加后的图像用于推理和显示
                inference_frame_pil = image_pil.copy()
                if args.enable_audio_overlay and audio_np is not None:
                    try:
                        inference_frame_pil = overlay_audio_waveform(
                            image_pil=inference_frame_pil,
                            audio_data=audio_np,
                            overlay_width=args.audio_overlay_width,
                            overlay_height=args.audio_overlay_height,
                            sample_rate=args.audio_sample_rate,
                            debug_dir=audio_overlay_debug_dir
                        )
                        logger.debug(f"已为步骤 {step_idx} 叠加音频波形")
                    except Exception as e:
                        logger.warning(f"音频波形叠加失败: {e}")
                        inference_frame_pil = image_pil.copy()
                
                # MODIFIED: 一次推理得到一个chunk（传递音频，但发送叠加后的图像）
                result = await client.inference(
                    inference_frame_pil,  # NEW: 使用叠加了音频的图像
                    proprio_tensor.squeeze().numpy(), 
                    args.task, 
                    chunk_size=args.chunk_size,
                    audio=audio_np
                )
                
                if result is not None and result['response'].get('status') == 'success':
                    chunk = result.get('predicted_action_chunk')
                    if chunk is None:
                        logger.warning(f"帧 #{step_idx+1} 未返回chunk，使用单步或零动作回退")
                        # 退化为单步或零动作
                        single = result['response'].get('predicted_action')
                        if single is not None:
                            chunk = np.array([single], dtype=float)
                        else:
                            chunk = np.zeros((args.exec_horizon, 8), dtype=float)
                    # 规范形状
                    if chunk.ndim == 1:
                        chunk = chunk[None, :]
                    elif chunk.ndim == 3 and chunk.shape[0] == 1:
                        chunk = chunk[0]
                else:
                    logger.warning(f"帧 #{step_idx+1} 推理失败，使用零动作chunk")
                    chunk = np.zeros((args.exec_horizon, 8), dtype=float)

                # GT qpos（用于整段可视化；不足时按可得的截断）
                gt_qpos_for_chunk = proprio[step_idx : min(step_idx + chunk.shape[0], len(images)), :8]

                # 实际要执行的步数（不超过剩余帧数与chunk长度与exec_horizon）
                num_steps_to_execute = int(min(args.exec_horizon, len(images) - step_idx, chunk.shape[0]))

                for i in range(num_steps_to_execute):
                    current_sim_step = step_idx + i
                    action_to_execute = chunk[i]
                    predicted_actions.append(action_to_execute)

                    # 应用到仿真
                    for jid, val in zip(arm_target_joints, action_to_execute[:7]):
                        p.resetJointState(robot_id, jid, float(val))
                    if finger_idx is not None and len(action_to_execute) >= 8:
                        grip_cmd = float(action_to_execute[7])
                        if grip_cmd > 0.2:
                            p.resetJointState(robot_id, finger_idx, 0.0)
                        elif grip_cmd < -0.2:
                            p.resetJointState(robot_id, finger_idx, 0.05)

                    # 渲染仿真帧
                    rgb_frame = render_frame(
                        robot_id, action_to_execute, arm_target_joints, finger_idx,
                        view_matrix, proj_matrix, args.width, args.height
                    )
                    sim_frame_pil = Image.fromarray(rgb_frame)

                    # 在仿真图左上角叠加推理步信息
                    try:
                        if sim_frame_pil.mode != "RGBA":
                            sim_frame_pil = sim_frame_pil.convert("RGBA")
                        try:
                            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
                        except Exception:
                            font = ImageFont.load_default()
                        info_text = f"Infer Step: {step_idx} | Executing Action: {i}"
                        overlay = Image.new("RGBA", sim_frame_pil.size, (0, 0, 0, 0))
                        draw_overlay = ImageDraw.Draw(overlay)
                        bbox = draw_overlay.textbbox((0, 0), info_text, font=font)
                        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
                        rect = (5, 5, 5 + tw + 10, 5 + th + 10)
                        draw_overlay.rectangle(rect, fill=(0, 0, 0, 180))
                        draw_overlay.text((10, 10), info_text, font=font, fill=(255, 255, 255, 255))
                        sim_frame_pil = Image.alpha_composite(sim_frame_pil, overlay).convert("RGB")
                    except Exception as e:
                        logger.warning(f"在仿真图上绘制文本失败: {e}")
                        sim_frame_pil = sim_frame_pil.convert("RGB")
                    
                    # 获取GT帧（当前步）
                    gt_frame_tensor = images[current_sim_step]
                    gt_frame_pil = Image.fromarray(np.transpose(gt_frame_tensor.cpu().numpy().astype(np.uint8), (1, 2, 0)))

                    # 生成右下角曲线图
                    plot_pil = create_action_plot(
                        predicted_chunk=chunk,
                        gt_qpos_chunk=gt_qpos_for_chunk,
                        action_exec_horizon=args.exec_horizon,
                        current_step_in_chunk=i,
                        target_size=(args.width // 2, args.height // 2)
                    )

                    # 合成2x2并保存
                    final_frame = combine_frames(
                        inference_img=inference_frame_pil,  # NEW: 使用叠加了音频的图像
                        gt_img=gt_frame_pil,
                        sim_img=sim_frame_pil,
                        plot_img=plot_pil,
                        size=(args.width, args.height)
                    )
                    frame_path = os.path.join(args.out_dir, f"frame_{current_sim_step:04d}.png")
                    final_frame.save(frame_path)
                    processed_frames += 1

                # 记录延迟信息（以本次推理为准）
                if result is not None and result.get('pure_network_delay') is not None:
                    # 新增：网络延迟(总-推理) 的显示，取下限0防止负值
                    net_delay = max(0.0, result['total_delay'] - result['inference_time'])
                    logger.info(
                        f"Chunk@{step_idx}:"
                        f"网络延迟(总-推理)={net_delay*1000:.1f}ms, "
                        f"总延迟={result['total_delay']*1000:.1f}ms, 推理时间={result['inference_time']*1000:.1f}ms, "
                        f"音频来源={audio_source}"
                    )

                # 前进到下一次需要推理的位置
                step_idx += num_steps_to_execute

                # 每10帧输出统计
                if processed_frames % 10 == 0:
                    elapsed = time.time() - start_time
                    progress = (step_idx) / len(images) * 100
                    fps = processed_frames / elapsed if elapsed > 0 else 0.0
                    stats = client.get_statistics()
                    if stats:
                        logger.info(f"进度: {progress:.1f}% ({step_idx}/{len(images)}), "
                                    f"处理速度: {fps:.1f}fps, "
                                    f"平均纯网络延迟: {stats['pure_network_delay_avg']*1000:.1f}ms, "
                                    f"已使用外部音频: {min(external_audio_index, len(external_audio_files))}/{len(external_audio_files)}")
            except Exception as e:
                logger.error(f"处理chunk起点帧 #{step_idx+1} 时出错: {e}")
                # 出错时至少生成一帧零动作的合成图，避免中断
                if step_idx < len(images):
                    zero_action = np.zeros(8, dtype=float)
                    rgb_frame = render_frame(robot_id, zero_action, arm_target_joints, finger_idx, view_matrix, proj_matrix, args.width, args.height)
                    sim_frame_pil = Image.fromarray(rgb_frame)
                    # 在异常回退的仿真图上也添加 step/执行信息（执行0）
                    try:
                        if sim_frame_pil.mode != "RGBA":
                            sim_frame_pil = sim_frame_pil.convert("RGBA")
                        try:
                            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
                        except Exception:
                            font = ImageFont.load_default()
                        info_text = f"Infer Step: {step_idx} | Executing Action: 0"
                        overlay = Image.new("RGBA", sim_frame_pil.size, (0, 0, 0, 0))
                        draw_overlay = ImageDraw.Draw(overlay)
                        bbox = draw_overlay.textbbox((0, 0), info_text, font=font)
                        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
                        rect = (5, 5, 5 + tw + 10, 5 + th + 10)
                        draw_overlay.rectangle(rect, fill=(0, 0, 0, 180))
                        draw_overlay.text((10, 10), info_text, font=font, fill=(255, 255, 255, 255))
                        sim_frame_pil = Image.alpha_composite(sim_frame_pil, overlay).convert("RGB")
                    except Exception as e2:
                        logger.warning(f"在异常回退仿真图上绘制文本失败: {e2}")
                        sim_frame_pil = sim_frame_pil.convert("RGB")
                    gt_frame_tensor = images[step_idx]
                    gt_frame_pil = Image.fromarray(np.transpose(gt_frame_tensor.cpu().numpy().astype(np.uint8), (1, 2, 0)))
                    # NEW: 对错误帧也尝试叠加音频
                    error_inference_frame = gt_frame_pil.copy()
                    if args.enable_audio_overlay and audio_data is not None and step_idx < len(audio_data):
                        try:
                            error_inference_frame = overlay_audio_waveform(
                                image_pil=error_inference_frame,
                                audio_data=audio_data[step_idx],
                                overlay_width=args.audio_overlay_width,
                                overlay_height=args.audio_overlay_height,
                                sample_rate=args.audio_sample_rate
                            )
                        except Exception:
                            pass
                    plot_pil = create_action_plot(
                        predicted_chunk=np.zeros((args.exec_horizon, 8), dtype=float),
                        gt_qpos_chunk=proprio[step_idx:step_idx+args.exec_horizon, :8],
                        action_exec_horizon=args.exec_horizon,
                        current_step_in_chunk=0,
                        target_size=(args.width // 2, args.height // 2)
                    )
                    final_frame = combine_frames(error_inference_frame, gt_frame_pil, sim_frame_pil, plot_pil, size=(args.width, args.height))
                    frame_path = os.path.join(args.out_dir, f"frame_{step_idx:04d}.png")
                    final_frame.save(frame_path)
                    predicted_actions.append(zero_action)
                    processed_frames += 1
                    step_idx += 1

        # 断开PyBullet连接
        p.disconnect()
        
        # 保存预测动作与视频
        predicted_actions_array = np.array(predicted_actions)
        np.save(os.path.join(args.out_dir, "predicted_actions.npy"), predicted_actions_array)
        
        mp4_path = os.path.join(args.out_dir, "inference_episode.mp4")
        ffmpeg_cmd = ["ffmpeg", "-y", "-framerate", str(args.fps), 
                     "-i", os.path.join(args.out_dir, "frame_%04d.png"), 
                     "-c:v", "libx264", "-pix_fmt", "yuv420p", mp4_path]
        try:
            subprocess.run(ffmpeg_cmd, check=True)
            logger.info(f"视频已生成: {mp4_path}")
        except FileNotFoundError:
            logger.warning("未找到ffmpeg，无法生成MP4视频。帧图像已保存为PNG格式")
        except subprocess.CalledProcessError as e:
            logger.error(f"生成视频时出错: {e}")
        
    finally:
        await client.close()
        
        # 打印最终统计
        elapsed = time.time() - start_time
        if elapsed > 0:
            stats = client.get_statistics()
            
            print("\n" + "="*50)
            print("H5文件回放推理完成 - 最终统计信息:")
            print(f"运行时间: {elapsed:.1f}秒")
            print(f"总帧数: {len(predicted_actions) if 'predicted_actions' in locals() else 0}")
            print(f"平均处理速度: {len(predicted_actions)/elapsed if elapsed > 0 and 'predicted_actions' in locals() else 0:.1f} fps")
            
            if stats:
                print(f"纯网络延迟: {stats['pure_network_delay_avg']*1000:.1f}±{stats['pure_network_delay_std']*1000:.1f}ms "
                     f"(范围: {stats['pure_network_delay_min']*1000:.1f}-{stats['pure_network_delay_max']*1000:.1f}ms)")
                # network_delay 此时已经按(总-推理)统计
                print(f"网络延迟: {stats['network_delay_avg']*1000:.1f}±{stats['network_delay_std']*1000:.1f}ms "
                     f"(范围: {stats['network_delay_min']*1000:.1f}-{stats['network_delay_max']*1000:.1f}ms)")
                print(f"总延迟: {stats['total_delay_avg']*1000:.1f}ms")
                print(f"推理时间: {stats['inference_time_avg']*1000:.1f}ms")
                print(f"样本数量: {stats['sample_count']}")
            
            # 新增：外部音频使用统计
            print(f"外部音频使用情况: 使用了 {min(external_audio_index, len(external_audio_files))}/{len(external_audio_files)} 个外部音频文件")
            
            print(f"输出目录: {args.out_dir}")
            # NEW: 输出音频相关目录
            print(f"音频文件目录: {audio_out_dir}")
            if args.enable_audio_overlay:
                print(f"音频叠加调试目录: {audio_overlay_debug_dir}")
            print("="*50)

if __name__ == "__main__":
    asyncio.run(main())