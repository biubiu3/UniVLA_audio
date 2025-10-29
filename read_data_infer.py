#!/usr/bin/env python3
"""
终端客户端脚本 - 控制器
使用hdf5文件中的数据模拟硬件采集环境，
负责读取H5数据，调用脚本A的客户端进行云端推理，
并根据模式选择：
1. (render) 使用脚本A的渲染器将返回的动作实时渲染并保存。
2. (direct) 直接将动作发送给机器人执行（模拟）。
3. (interactive) 渲染待执行动作，等待用户确认后再执行（模拟）。

MODIFIED: 支持在 'render' 和 'direct' 模式下按 'q' 键随时终止。
MODIFIED: 添加音频支持
MODIFIED: 保存每次推理的音频到本地WAV文件
MODIFIED: 添加音频波形叠加到输入图像
"""

import os
import asyncio
import argparse
import time
import numpy as np
from PIL import Image
# 新增导入用于在仿真图上叠字
from PIL import ImageDraw, ImageFont
import logging
import subprocess
import sys
import platform
# MODIFIED: 添加音频保存支持
from scipy.io import wavfile
# MODIFIED: 添加音频波形可视化支持
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from io import BytesIO

# ### MODIFICATION: 为非阻塞键盘监听器导入平台特定模块 ###
try:
    if platform.system() == "Windows":
        import msvcrt
    else:
        import tty
        import termios
        import select
except ImportError:
    # 如果在无法导入这些模块的环境中，键盘监听将不可用
    pass


# 假设脚本A已保存为 client_terminal_replay.py
# 从脚本A中导入我们需要的核心组件
try:
    from client_terminal_replay import (
        CloudInferenceClient,
        load_episode_data,
        setup_pybullet_renderer,
        render_frame,
        # 新增导入：2x2合成相关
        create_action_plot,
        combine_frames
    )
    import pybullet as p # 渲染函数需要pybullet
except ImportError:
    print("错误：无法导入 'client_terminal_replay'。")
    print("请确保您已将原始脚本保存为 'client_terminal_replay.py' 并且它位于当前目录中。")
    exit(1)

# ### MODIFICATION: 尝试导入cv2用于实时显示
try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# ### MODIFICATION START: 新增非阻塞键盘监听器类 ###
class NonBlockingKeyboardListener:
    """
    一个跨平台的非阻塞键盘监听器。
    使用 'with' 语句来确保终端设置在使用后能被正确恢复。
    """
    def __init__(self):
        self.is_windows = platform.system() == "Windows"
        if not self.is_windows:
            if not sys.stdin.isatty():
                raise RuntimeError("非阻塞键盘监听器需要一个交互式终端 (TTY)。")
            self.fd = sys.stdin.fileno()
            self.old_settings = termios.tcgetattr(self.fd)

    def __enter__(self):
        if not self.is_windows:
            tty.setcbreak(self.fd)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if not self.is_windows:
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old_settings)

    def get_char(self):
        """
        非阻塞地获取一个字符。如果没有按键，则返回None。
        """
        if self.is_windows:
            if msvcrt.kbhit():
                try:
                    return msvcrt.getch().decode()
                except UnicodeDecodeError:
                    return None
            return None
        else:
            if select.select([sys.stdin], [], [], 0) == ([sys.stdin], [], []):
                return sys.stdin.read(1)
            return None
# ### MODIFICATION END: 新增非阻塞键盘监听器类 ###


def check_display_available():
    """
    检测是否有可用的显示器
    返回: (bool) True如果有显示器，False如果没有
    """
    # 检查DISPLAY环境变量
    if os.environ.get('DISPLAY') is None:
        return False
    
    # 尝试运行xdpyinfo来验证X11服务器是否可用
    try:
        result = subprocess.run(['xdpyinfo'], 
                              stdout=subprocess.PIPE, 
                              stderr=subprocess.PIPE, 
                              timeout=5)
        return result.returncode == 0
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return False


def execute_action_on_robot(action: np.ndarray):
    """
    (占位符) 此函数应包含与机器人硬件接口通信的代码。
    """
    logger.info(f"[ROBOT CONTROL] 正在执行动作: {np.round(action, 3)}")
    time.sleep(0.05) # 模拟硬件执行耗时
    logger.info("[ROBOT CONTROL] 动作执行完毕。")


def display_or_save_frame(rgb_frame: np.ndarray, step_idx: int, out_dir: str, no_display: bool, display_available: bool):
    """
    根据条件显示或保存渲染的图像。
    - 如果有显示器且cv2可用且未禁用显示，则直接显示。
    - 否则，保存到本地文件并打印路径。
    """
    window_name = "Action Preview"
    
    if CV2_AVAILABLE and not no_display and display_available:
        try:
            bgr_frame = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
            cv2.imshow(window_name, bgr_frame)
            cv2.waitKey(1)
            return
        except Exception as e:
            logger.warning(f"显示图像时出现错误: {e}，将保存到本地文件。")
    
    if step_idx == 0:
        if not display_available:
            logger.info("未检测到可用的显示器，图像将保存到本地而不是直接显示。")
        elif not CV2_AVAILABLE:
            logger.warning("未找到OpenCV，图像将保存到本地而不是直接显示。")
        elif no_display:
            logger.info("用户指定了--no-display，图像将保存到本地而不是直接显示。")
    
    frame_filename = f"preview_frame_{step_idx:04d}.png"
    frame_path = os.path.join(out_dir, frame_filename)
    Image.fromarray(rgb_frame).save(frame_path)
    logger.info(f"预览图像已保存到: {frame_path}")

# --- 新增: 在仿真图左上角叠加文本的简易函数 ---
def _annotate_simulation_frame(pil_img, text, font_path="/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_size=18):
    """
    在给定的 PIL 图像左上角绘制半透明背景的文本注释，返回 RGB 图像。
    容错：字体加载失败时使用默认字体。
    """
    try:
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
        # 计算文本尺寸并绘制半透明矩形背景
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        pad = 6
        rect = (5, 5, 5 + tw + pad * 2, 5 + th + pad * 2)
        draw.rectangle(rect, fill=(0, 0, 0, 180))
        draw.text((5 + pad, 5 + pad), text, font=font, fill=(255, 255, 255, 255))
        combined = Image.alpha_composite(base, overlay).convert("RGB")
        return combined
    except Exception as e:
        logger.warning(f"在仿真图上绘制文本注释失败: {e}")
        return pil_img.convert("RGB")
# --- 结束新增 ---

# --- 新增: 音频波形叠加函数（从 client_terminal_replay.py 复制）---
def overlay_audio_waveform(image_pil, audio_data, overlay_width=80, overlay_height=40, 
                          sample_rate=16000, debug_dir=None, step_idx=None):
    """
    在PIL图像的左下角叠加音频波形图
    
    参数:
        image_pil: PIL.Image对象
        audio_data: numpy数组，音频数据
        overlay_width: 波形图宽度
        overlay_height: 波形图高度
        sample_rate: 音频采样率
        debug_dir: 调试目录路径，如果提供则保存调试图像
        step_idx: 当前步骤索引，用于调试文件命名
    
    返回:
        叠加后的PIL.Image对象
    """
    try:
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
            if step_idx is not None:
                debug_path = os.path.join(debug_dir, f"frame_{step_idx:06d}_with_audio_overlay.png")
            else:
                debug_path = os.path.join(debug_dir, f"frame_with_audio_overlay.png")
            result_image.save(debug_path)
            logger.debug(f"已保存音频叠加调试图像到: {debug_path}")
        
        return result_image
    except Exception as e:
        logger.error(f"音频波形叠加失败: {e}")
        return image_pil
# --- 结束新增 ---


async def main():
    """主执行函数"""
    parser = argparse.ArgumentParser(description='机器人云端推理控制器 - 调用客户端A进行渲染或执行')
    parser.add_argument('--server', default='ws://192.168.6.3:18001', help='云端推理服务器地址')
    parser.add_argument('--episode', default='white_bottle_empty_filtered_cp/white_bottle_episode_46_20251012_134654.h5', help='要回放的H5文件路径')
    parser.add_argument('--urdf', default='urdf/ridgeback_dual_panda2_nomobile.urdf', help='机器人URDF文件路径')
    parser.add_argument('--out_dir', default='live_rendered_output', help='实时渲染图像的输出目录')
    parser.add_argument('--task', default='Pick up the bottle and place it in the designated boxes according to the sound.', help='任务描述')
    parser.add_argument('--fps', type=int, default=10, help='生成视频的帧率')
    parser.add_argument('--width', type=int, default=1280, help='渲染图像宽度')
    parser.add_argument('--height', type=int, default=720, help='渲染图像高度')
    parser.add_argument('--max-steps', type=int, default=10000, help='最大处理步数（用于截断H5回放）')
    parser.add_argument('--execution-time', type=float, default=0.05, help='每个动作执行后等待的时间（秒），用于模拟机械臂执行延迟')
    parser.add_argument('--chunk_size', type=int, default=38, help='一次推理返回的动作序列长度（chunk size）')
    parser.add_argument('--exec_horizon', type=int, default=38, help='每次实际执行的动作步数（不超过chunk长度）')
    # MODIFIED: 添加音频采样率参数
    parser.add_argument('--audio-sample-rate', type=int, default=16000, help='音频采样率（Hz）')
    # MODIFIED: 添加音频波形叠加参数
    parser.add_argument('--enable-audio-overlay', action='store_true', default=False, help='启用音频波形叠加到输入图像')
    parser.add_argument('--audio-overlay-width', type=int, default=80, help='音频波形叠加宽度')
    parser.add_argument('--audio-overlay-height', type=int, default=40, help='音频波形叠加高度')
    
    parser.add_argument(
        '--mode', 
        type=str, 
        default='render', 
        choices=['render', 'direct', 'interactive'],
        help=(
            "执行模式: "
            "'render' - 渲染所有动作并保存为视频. "
            "'direct' - 不渲染，直接将动作发送给机器人(模拟). "
            "'interactive' - 渲染每个动作，等待用户确认后再执行(模拟)."
        )
    )
    parser.add_argument('--no-display', action='store_true', help='在交互模式下禁用实时窗口显示，仅保存图像文件。')

    args = parser.parse_args()
    logger.info(f"当前执行模式为: {args.mode.upper()}")
    
    # ### MODIFICATION START: 初始化键盘监听器 ###
    # 如果脚本不在交互式终端中运行，则使用一个假的监听器
    class DummyListener:
        def __enter__(self): return self
        def __exit__(self, exc_type, exc_val, exc_tb): pass
        def get_char(self): return None

    try:
        listener_context = NonBlockingKeyboardListener()
    except Exception as e:
        logger.warning(f"无法初始化非阻塞键盘监听器: {e}")
        logger.warning("在 'render' 和 'direct' 模式下，按 'q' 键终止的功能将被禁用。")
        listener_context = DummyListener()
    # ### MODIFICATION END: 初始化键盘监听器 ###


    # ### MODIFICATION: 将核心逻辑包装在监听器的 'with' 块中 ###
    with listener_context as kblistener:
        display_available = check_display_available()
        logger.info(f"显示器可用性: {'是' if display_available else '否'}")

        if not os.path.exists(args.episode):
            logger.error(f"H5文件不存在: {args.episode}")
            return
        
        if args.mode in ['render', 'interactive'] and not os.path.exists(args.urdf):
            logger.error(f"URDF文件在 '{args.mode}' 模式下是必需的，但未找到: {args.urdf}")
            return

        os.makedirs(args.out_dir, exist_ok=True)
        # MODIFIED: 创建音频输出子目录
        audio_out_dir = os.path.join(args.out_dir, 'audio')
        os.makedirs(audio_out_dir, exist_ok=True)
        # MODIFIED: 创建音频叠加调试目录（如果启用）
        audio_overlay_debug_dir = None
        if args.enable_audio_overlay:
            audio_overlay_debug_dir = os.path.join(args.out_dir, 'audio_overlay_debug')
            os.makedirs(audio_overlay_debug_dir, exist_ok=True)
            logger.info(f"音频叠加调试图像将保存到: {audio_overlay_debug_dir}")
        
        logger.info(f"输出文件将保存到: {args.out_dir}")
        logger.info(f"音频文件将保存到: {audio_out_dir}")

        client = CloudInferenceClient(server_uri=args.server)
        
        # MODIFIED: 加载episode数据（包括音频）
        images, proprio, audio_data = load_episode_data(args.episode)
        
        # 支持通过 --max-steps 截断回放（保持以 H5 为数据源的行为）
        total_frames = len(images) if images is not None else 0
        num_frames = min(total_frames, args.max_steps)
        logger.info(f"从 H5 中载入 {total_frames} 帧，实际处理 {num_frames} 帧（受 --max-steps 限制）。")
        
        # MODIFIED: 输出音频数据加载信息
        if audio_data is not None:
            logger.info(f"成功加载音频数据，形状: {audio_data.shape}")
        else:
            logger.warning("H5文件中未找到音频数据，将在无音频模式下运行")
         
        pybullet_client = None
        if args.mode in ['render', 'interactive']:
            logger.info("正在初始化PyBullet渲染环境...")
            pybullet_client, robot_id, arm_target_joints, finger_idx, view_matrix, proj_matrix = setup_pybullet_renderer(
                args.urdf, args.width, args.height
            )
            logger.info("渲染环境初始化完毕。")

        user_quit = False # 用于标记是否是用户手动退出
        try:
            if not await client.connect():
                logger.error("无法连接到服务器，程序退出。")
                if pybullet_client: p.disconnect()
                return

            logger.info(f"成功连接到服务器，开始处理 {num_frames} 帧数据...")
            if args.mode in ['render', 'direct']:
                logger.info("提示：在处理过程中，您可以随时按 'q' 键来终止程序。")

            # 全局帧计数（用于保存文件名），以及可推进的索引
            global_frame_idx = 0
            step_idx = 0
            while step_idx < num_frames:
                frame_start_time = time.time()

                # 当前用于推理的帧及qpos
                current_image_tensor = images[step_idx]
                current_qpos = proprio[step_idx][:8]
                current_image_pil = Image.fromarray(np.transpose(current_image_tensor.cpu().numpy().astype(np.uint8), (1, 2, 0)))

                # MODIFIED: 准备音频数据（如果有）
                audio_np = None
                if audio_data is not None and step_idx < len(audio_data):
                    audio_np = audio_data[step_idx]
                    logger.debug(f"步骤 {step_idx} 使用音频数据，形状: {audio_np.shape}")
                    
                    # MODIFIED: 保存音频到WAV文件
                    try:
                        audio_filename = f"audio_frame_{step_idx:06d}.wav"
                        audio_path = os.path.join(audio_out_dir, audio_filename)
                        # 确保音频数据是正确的格式（int16）
                        if audio_np.dtype != np.int16:
                            # 如果音频是浮点格式（-1到1），转换为int16
                            if audio_np.dtype in [np.float32, np.float64]:
                                audio_to_save = (audio_np * 32767).astype(np.int16)
                            else:
                                audio_to_save = audio_np.astype(np.int16)
                        else:
                            audio_to_save = audio_np
                        
                        wavfile.write(audio_path, args.audio_sample_rate, audio_to_save)
                        logger.info(f"音频已保存到: {audio_path}")
                    except Exception as e:
                        logger.error(f"保存音频文件失败: {e}")

                # MODIFIED: 如果启用音频叠加，创建叠加后的图像用于推理和显示
                inference_image_pil = current_image_pil.copy()
                if args.enable_audio_overlay and audio_np is not None:
                    try:
                        inference_image_pil = overlay_audio_waveform(
                            image_pil=inference_image_pil,
                            audio_data=audio_np,
                            overlay_width=args.audio_overlay_width,
                            overlay_height=args.audio_overlay_height,
                            sample_rate=args.audio_sample_rate,
                            debug_dir=audio_overlay_debug_dir,
                            step_idx=step_idx
                        )
                        logger.debug(f"已为步骤 {step_idx} 叠加音频波形")
                    except Exception as e:
                        logger.warning(f"音频波形叠加失败: {e}")
                        inference_image_pil = current_image_pil.copy()

                logger.info(f"--- [帧 {step_idx+1}/{num_frames}] 正在发送数据进行推理 (chunk_size={args.chunk_size}, audio={'Yes' if audio_np is not None else 'No'}) ---")
                
                # MODIFIED: 传递叠加后的图像和音频数据到推理函数
                result = await client.inference(
                    inference_image_pil,  # 使用叠加了音频的图像
                    current_qpos, 
                    args.task, 
                    chunk_size=args.chunk_size,
                    audio=audio_np
                )

                # 解析返回的 action chunk（兼容多种字段名）
                action_chunk = None
                if result and result.get('response', {}).get('status') == 'success':
                    resp = result['response']
                    if isinstance(result.get('predicted_action_chunk'), (list, tuple, np.ndarray)):
                        action_chunk = np.array(result['predicted_action_chunk'], dtype=float)
                    elif isinstance(resp.get('predicted_actions'), (list, tuple, np.ndarray)):
                        action_chunk = np.array(resp['predicted_actions'], dtype=float)
                    elif resp.get('predicted_action') is not None:
                        action_chunk = np.array([resp['predicted_action']], dtype=float)
                    
                    # MODIFIED: 在日志中添加音频信息
                    audio_status = "with audio" if audio_np is not None else "without audio"
                    logger.info(f"接收到动作chunk ({audio_status}), shape={None if action_chunk is None else action_chunk.shape}")
                else:
                    logger.warning("推理失败或未收到有效动作，将使用零动作chunk。")
                    action_chunk = None

                # 退化到零动作或单步
                if action_chunk is None:
                    action_chunk = np.zeros((args.exec_horizon, 8), dtype=float)
                if action_chunk.ndim == 1:
                    action_chunk = action_chunk[None, :]

                # 实际要执行的步数（不超过chunk长度、exec_horizon与剩余帧数）
                num_steps_to_execute = int(min(args.exec_horizon, action_chunk.shape[0], num_frames - step_idx))

                # 对 chunk 内的每一步进行处理
                for i in range(num_steps_to_execute):
                    predicted_action = action_chunk[i]

                    if args.mode == 'direct':
                        execute_action_on_robot(predicted_action)
                        logger.info(f"等待 {args.execution_time} 秒以模拟执行延迟...")
                        time.sleep(args.execution_time)

                        # 非阻塞监听 q 键以终止
                        char = kblistener.get_char()
                        if char and char.lower() == 'q':
                            logger.info("检测到用户按键 'q'，正在终止...")
                            user_quit = True
                            break

                    elif args.mode == 'interactive':
                        # 将单图预览改成4图2x2合成预览
                        logger.info("正在渲染并生成2x2合成图以供预览...")
                        # 渲染仿真图
                        sim_rgb = render_frame(robot_id, predicted_action, arm_target_joints, finger_idx, 
                                               view_matrix, proj_matrix, args.width, args.height)
                        sim_pil = Image.fromarray(sim_rgb)

                        # 在仿真图左上角叠加 step 信息（与 client 中一致）
                        try:
                            infer_step = step_idx
                            exec_idx = i
                            # MODIFIED: 在文本中添加音频状态指示
                            audio_indicator = " [A]" if audio_np is not None else ""
                            info_text = f"Infer Step: {infer_step} | Executing Action: {exec_idx}{audio_indicator}"
                            sim_pil = _annotate_simulation_frame(sim_pil, info_text)
                        except Exception as e:
                            logger.warning(f"为仿真图添加注释失败: {e}")

                        # 当前步对应的GT图像
                        current_sim_step = step_idx + i
                        gt_frame_tensor = images[current_sim_step]
                        gt_pil = Image.fromarray(np.transpose(gt_frame_tensor.cpu().numpy().astype(np.uint8), (1, 2, 0)))

                        # 触发本次推理的图像作为 inference 图（使用叠加了音频的图像）
                        inference_pil = inference_image_pil.copy()

                        # 曲线图：使用本次动作chunk与对应范围内的GT qpos
                        gt_qpos_for_chunk = proprio[step_idx : min(step_idx + action_chunk.shape[0], num_frames), :8]
                        plot_pil = create_action_plot(
                            predicted_chunk=action_chunk,
                            gt_qpos_chunk=gt_qpos_for_chunk,
                            action_exec_horizon=args.exec_horizon,
                            current_step_in_chunk=i,
                            target_size=(args.width // 2, args.height // 2)
                        )

                        # 合成2x2图
                        final_frame_pil = combine_frames(
                            inference_img=inference_pil,
                            gt_img=gt_pil,
                            sim_img=sim_pil,
                            plot_img=plot_pil,
                            size=(args.width, args.height)
                        )
                        final_frame_np = np.array(final_frame_pil)

                        # 预览/保存
                        display_or_save_frame(final_frame_np, global_frame_idx, args.out_dir, args.no_display, display_available)

                        # 交互确认（空回车视为确认）
                        while True:
                            user_input = input(">>> 是否执行这个动作? (回车/空 表示确认, y/n/q): ").strip().lower()
                            if user_input in ['', 'y', 'yes']:
                                execute_action_on_robot(predicted_action)
                                logger.info(f"等待 {args.execution_time} 秒以模拟执行延迟...")
                                time.sleep(args.execution_time)
                                break
                            elif user_input in ['n', 'no']:
                                logger.info("动作已被操作员取消，跳过到下一步。")
                                break
                            elif user_input in ['q', 'quit']:
                                logger.info("操作员请求退出程序。")
                                user_quit = True
                                break
                            else:
                                logger.warning("无效输入，请输入 'y', 'n', 或 'q'.")
                        if user_quit:
                            break

                    else:  # render 模式：渲染并保存（同时模拟执行）
                        # 将单图保存改为4图2x2合成图保存
                        logger.info(f"正在使用动作生成2x2合成图并保存全局帧 {global_frame_idx} ...")
                        # 渲染仿真图
                        sim_rgb = render_frame(robot_id, predicted_action, arm_target_joints, finger_idx, 
                                               view_matrix, proj_matrix, args.width, args.height)
                        sim_pil = Image.fromarray(sim_rgb)

                        # 在仿真图左上角叠加 step 信息（与 client 中一致）
                        try:
                            infer_step = step_idx
                            exec_idx = i
                            # MODIFIED: 在文本中添加音频状态指示
                            audio_indicator = " [A]" if audio_np is not None else ""
                            info_text = f"Infer Step: {infer_step} | Executing Action: {exec_idx}{audio_indicator}"
                            sim_pil = _annotate_simulation_frame(sim_pil, info_text)
                        except Exception as e:
                            logger.warning(f"为仿真图添加注释失败: {e}")

                        # 当前步对应的GT图像
                        current_sim_step = step_idx + i
                        gt_frame_tensor = images[current_sim_step]
                        gt_pil = Image.fromarray(np.transpose(gt_frame_tensor.cpu().numpy().astype(np.uint8), (1, 2, 0)))

                        # 触发本次推理的图像作为 inference 图（使用叠加了音频的图像）
                        inference_pil = inference_image_pil.copy()

                        # 曲线图：使用本次动作chunk与对应范围内的GT qpos
                        gt_qpos_for_chunk = proprio[step_idx : min(step_idx + action_chunk.shape[0], num_frames), :8]
                        plot_pil = create_action_plot(
                            predicted_chunk=action_chunk,
                            gt_qpos_chunk=gt_qpos_for_chunk,
                            action_exec_horizon=args.exec_horizon,
                            current_step_in_chunk=i,
                            target_size=(args.width // 2, args.height // 2)
                        )

                        # 合成2x2图
                        final_frame_pil = combine_frames(
                            inference_img=inference_pil,
                            gt_img=gt_pil,
                            sim_img=sim_pil,
                            plot_img=plot_pil,
                            size=(args.width, args.height)
                        )

                        # 保存
                        frame_filename = f"frame_{global_frame_idx:06d}.png"
                        frame_path = os.path.join(args.out_dir, frame_filename)
                        final_frame_pil.save(frame_path)

                        # 同步模拟执行
                        execute_action_on_robot(predicted_action)
                        logger.info(f"等待 {args.execution_time} 秒以模拟执行延迟...")
                        time.sleep(args.execution_time)

                    global_frame_idx += 1

                # 推进主索引
                step_idx += num_steps_to_execute

                frame_end_time = time.time()
                logger.info(f"已处理到原始帧索引 {step_idx}/{num_frames}，耗时: {frame_end_time - frame_start_time:.2f}s\n")

                if user_quit:
                    break

                # 非阻塞按键在 render/direct 模式用于随时退出
                if args.mode in ['render', 'direct'] and not user_quit:
                    char = kblistener.get_char()
                    if char and char.lower() == 'q':
                        logger.info("检测到用户按键 'q'，正在终止...")
                        user_quit = True
                        break

        except Exception as e:
            logger.error(f"在主循环中发生未预期的错误: {e}", exc_info=True)
        finally:
            logger.info("处理完成，正在清理资源...")
            if pybullet_client and p.isConnected():
                p.disconnect()
            if CV2_AVAILABLE and not args.no_display and display_available:
                cv2.destroyAllWindows()
            await client.close()

            # ### MODIFICATION: 根据退出方式显示不同信息 ###
            if user_quit:
                logger.info("程序已由用户手动终止。")
            else:
                logger.info("所有帧处理完毕。")
            
            stats = client.get_statistics()
            if stats:
                pass
                
            if args.mode == 'render' and not user_quit: # 仅在完整执行后才生成视频
                logger.info("正在尝试将渲染的图像合成为视频...")
                mp4_path = os.path.join(args.out_dir, "rendered_actions_video.mp4")
                # 与保存文件名 frame_{:06d}.png 保持一致
                ffmpeg_cmd = [
                    "ffmpeg", "-y", "-framerate", str(args.fps),
                    "-i", os.path.join(args.out_dir, "frame_%06d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", mp4_path
                ]
                try:
                    subprocess.run(ffmpeg_cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                    logger.info(f"视频已成功生成: {mp4_path}")
                except FileNotFoundError:
                    logger.warning("未找到ffmpeg命令。无法自动生成视频。渲染的PNG图像已保存在输出目录中。")
                except subprocess.CalledProcessError as e:
                    logger.error(f"使用ffmpeg生成视频失败: {e.stderr.decode('utf-8')}")


if __name__ == "__main__":
    asyncio.run(main())