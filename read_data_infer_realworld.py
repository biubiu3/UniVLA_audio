#!/usr/bin/env python3
"""
终端客户端脚本 - 控制器
从实机读取数据或从H5文件读取数据流进行推理，
并将服务器返回的动作在真实机器人上执行。

支持模式:
1. (render) 渲染返回的动作，保存为视频，并在真实机器人上执行。
2. (direct) 直接将动作发送给机器人执行。
3. (interactive) 渲染待执行动作，等待用户确认后再在真实机器人上执行。

MODIFIED: 支持在 'render' 和 'direct' 模式下按 'q' 键随时终止。
MODIFIED: 支持从真实机器人读取数据并控制真实机械臂。
MODIFIED: 在每次下发指令后，增加一个可配置的等待时间，让机械臂有时间执行动作。
MODIFIED: 新增 '--episode' 参数，允许使用H5文件作为数据源，替代实时相机和传感器输入，同时保持在真实机器人上执行预测动作的能力。
MODIFIED: 添加音频支持，包括从H5加载和真机录制
"""

import os
import asyncio
import argparse
import time
import numpy as np
from PIL import Image
# 新增导入：在仿真图上叠字
from PIL import ImageDraw, ImageFont
import logging
import subprocess
import sys
import platform
import json
import cv2
import warnings
warnings.filterwarnings("ignore")
# 新增：音频处理相关导入
import threading
import librosa  # 用于音频降采样

# 添加机器人硬件接口导入
try:
    import rospy
    from franka_utils.joint_impedance_control import Franka3
    from camera_utils.camera_zed import CameraGimbal
    from camera_utils.camera import Camera_hand
    ROBOT_AVAILABLE = True
except ImportError as e:
    print(f"警告：无法导入机器人控制模块: {e}")
    print("将使用模拟模式运行")
    ROBOT_AVAILABLE = False

# 新增：音频录制相关导入
try:
    import sounddevice as sd
    AUDIO_AVAILABLE = True
except ImportError:
    print("警告：无法导入sounddevice，音频录制功能将不可用")
    AUDIO_AVAILABLE = False

# 新增：音频处理常量
SAMPLE_RATE = 16000  # 目标采样率，与参考代码一致
DEFAULT_AUDIO_DEVICE = 3  # 默认音频设备
DEFAULT_AUDIO_SAMPLERATE = 44100  # 默认原始采样率
AUDIO_DURATION = 8.0  # 每帧音频时长（秒）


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
    # ### MODIFICATION START: Import load_episode_data for H5 file support ###
    from client_terminal_replay import (
        CloudInferenceClient,
        load_episode_data,
        setup_pybullet_renderer,
        render_frame,
        # 新增导入：2x2合成相关
        create_action_plot,
        combine_frames
    )
    # ### MODIFICATION END ###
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


class RealWorldRobotController:
    """真实机器人控制器类"""
    
    def __init__(self, use_base_camera: bool = True, audio_device: int = DEFAULT_AUDIO_DEVICE, 
                 audio_samplerate: int = DEFAULT_AUDIO_SAMPLERATE):
        if not ROBOT_AVAILABLE:
            raise RuntimeError("机器人控制模块不可用，无法初始化真实机器人控制器")
        
        self.use_base_camera = use_base_camera
        self.audio_device = audio_device
        self.audio_samplerate = audio_samplerate
        
        # 音频录制相关
        self._audio_frames = []
        self._audio_thread = None
        self._audio_stop = threading.Event()
        self._audio_recording = False
        self._audio_lock = threading.Lock()
        
        # 初始化ROS节点
        try:
            rospy.init_node("real_robot_controller", anonymous=True)
        except rospy.exceptions.ROSException:
            logger.info("ROS节点已存在，跳过初始化")
        
        # 初始化机器人和相机
        self.franka = Franka3(False)
        if self.use_base_camera:
            self.cam = CameraGimbal()
        else:
            self.cam = Camera_hand()
        
        logger.info(f"机器人控制器初始化完成，使用{'基座' if use_base_camera else '手部'}相机")
        
        # 初始化音频录制（如果可用）
        if AUDIO_AVAILABLE:
            self._init_audio_recording()
    
    def _init_audio_recording(self):
        """初始化音频录制"""
        try:
            device_info = sd.query_devices(self.audio_device)
            device_name = device_info['name'] if device_info else str(self.audio_device)
            logger.info(f"音频设备: {self.audio_device} - {device_name}, 采样率: {self.audio_samplerate}Hz")
        except Exception as e:
            logger.warning(f"查询音频设备信息失败: {e}")
    
    def start_audio_recording(self):
        """开始音频录制"""
        if not AUDIO_AVAILABLE:
            logger.warning("音频录制不可用（sounddevice未安装）")
            return False
        
        if self._audio_recording:
            logger.warning("音频录制已在进行中")
            return True
        
        with self._audio_lock:
            self._audio_frames = []
            self._audio_stop.clear()
            self._audio_recording = True
        
        self._audio_thread = threading.Thread(target=self._audio_loop)
        self._audio_thread.daemon = True
        self._audio_thread.start()
        
        logger.info(f"开始音频录制 - 设备 {self.audio_device}, 采样率 {self.audio_samplerate}Hz")
        return True
    
    def _audio_loop(self):
        """音频录制循环"""
        def audio_callback(indata, frames, time_info, status):
            if status:
                logger.debug(f"音频状态: {status}")
            if not self._audio_stop.is_set():
                with self._audio_lock:
                    self._audio_frames.append(indata.copy())
        
        try:
            with sd.InputStream(
                device=self.audio_device,
                channels=1,  # 单声道
                samplerate=self.audio_samplerate,
                callback=audio_callback
            ):
                while not self._audio_stop.is_set():
                    sd.sleep(100)
        except Exception as e:
            logger.error(f"音频录制出错: {e}")
            with self._audio_lock:
                self._audio_recording = False
    
    def get_current_audio_segment(self, duration: float = AUDIO_DURATION) -> np.ndarray:
        """
        获取当前时刻往前duration秒的音频数据，并降采样到SAMPLE_RATE
        
        Args:
            duration: 音频时长（秒）
        
        Returns:
            降采样后的音频数据 (samples,)，采样率为SAMPLE_RATE
        """
        if not AUDIO_AVAILABLE or not self._audio_recording:
            return None
        
        try:
            with self._audio_lock:
                if not self._audio_frames:
                    logger.warning("未录制到音频数据")
                    # 返回静音
                    return np.zeros(int(duration * SAMPLE_RATE), dtype=np.float32)
                
                # 合并所有音频帧
                audio_data = np.concatenate(self._audio_frames, axis=0)
            
            # 确保是1D数组
            if audio_data.ndim > 1:
                audio_data = np.mean(audio_data, axis=1)
            audio_data = np.squeeze(audio_data).astype(np.float32)
            
            # 计算需要的样本数（原始采样率）
            target_samples_original = int(duration * self.audio_samplerate);
            
            # 截取最后duration秒的数据
            if len(audio_data) > target_samples_original:
                audio_data = audio_data[-target_samples_original:]
            elif len(audio_data) < target_samples_original:
                # 如果不足，用静音填充到前面
                padding = target_samples_original - len(audio_data)
                audio_data = np.pad(audio_data, (padding, 0), mode='constant', constant_values=0)
            
            # 降采样到目标采样率
            if self.audio_samplerate != SAMPLE_RATE:
                audio_data = librosa.resample(
                    audio_data,
                    orig_sr=self.audio_samplerate,
                    target_sr=SAMPLE_RATE
                )
            
            # 确保长度正确
            target_samples = int(duration * SAMPLE_RATE)
            if len(audio_data) > target_samples:
                audio_data = audio_data[-target_samples:]
            elif len(audio_data) < target_samples:
                padding = target_samples - len(audio_data)
                audio_data = np.pad(audio_data, (padding, 0), mode='constant', constant_values=0)
            
            return audio_data
            
        except Exception as e:
            logger.error(f"获取音频段失败: {e}")
            # 返回静音
            return np.zeros(int(duration * SAMPLE_RATE), dtype=np.float32)
    
    def stop_audio_recording(self):
        """停止音频录制"""
        if not self._audio_recording:
            return
        
        self._audio_stop.set()
        if self._audio_thread is not None:
            self._audio_thread.join(timeout=2.0)
        
        with self._audio_lock:
            self._audio_recording = False
            total_duration = sum(len(f) for f in self._audio_frames) / self.audio_samplerate
        
        logger.info(f"音频录制已停止，总时长: {total_duration:.2f}秒")
    
    def get_camera_image(self) -> np.ndarray:
        """获取相机图像"""
        try:
            # 等待相机准备就绪
            max_attempts = 10
            attempt = 0
            while attempt < max_attempts:
                try:
                    image, depth, K = self.cam.read()
                    if image is not None:
                        break
                except Exception as e:
                    logger.warning(f"读取相机数据失败 (尝试 {attempt+1}/{max_attempts}): {e}")
                    time.sleep(0.1)
                    attempt += 1
            
            if image is None:
                raise RuntimeError("无法从相机获取图像")
                
            return image
            
        except Exception as e:
            logger.error(f"获取相机图像时出错: {e}")
            # 返回虚拟图像如果相机失败
            return np.zeros((480, 640, 3), dtype=np.uint8)
    
    def get_robot_state(self) -> np.ndarray:
        """获取机器人本体感受状态"""
        try:
            # 获取8维状态：7个关节角度 + 夹爪状态
            qpos_with_gripper = self.franka.qpos_with_gripper
            return np.array(qpos_with_gripper, dtype=np.float32)
        except Exception as e:
            logger.error(f"获取机器人状态时出错: {e}")
            # 返回虚拟状态如果机器人状态不可用
            return np.zeros(8, dtype=np.float32)
    
    def execute_action(self, action: np.ndarray) -> bool:
        """执行动作"""
        try:
            if len(action) != 8:
                logger.warning(f"期望8维动作，得到{len(action)}维")
                return False
            
            # 分割动作为关节位置和夹爪命令
            joint_positions = action[:7]
            gripper_command = action[7]
            
            # 执行关节运动
            self.franka.step(joint_positions, gripper_flag=False)
            
            # 处理夹爪命令
            # 假设gripper_command: -1 = 打开, 1 = 关闭
            if gripper_command < -0.5:  # 打开夹爪
                current_gripper_state = self.franka.qpos_with_gripper[7]
                if current_gripper_state > -0.5:  # 如果还没有打开
                    self.franka.open()
            elif gripper_command > 0.5:  # 关闭夹爪
                current_gripper_state = self.franka.qpos_with_gripper[7]
                if current_gripper_state < 0.5:  # 如果还没有关闭
                    self.franka.grasp()
            
            return True
            
        except Exception as e:
            logger.error(f"执行动作时出错: {e}")
            return False
    
    def move_to_position(self, target_qpos: np.ndarray) -> bool:
        """移动到指定位置"""
        try:
            # 打开夹爪
            self.franka.open()
            time.sleep(0.5)
            
            # 移动到目标位置
            self.franka.reset(target_qpos[:7])  # 只使用前7个关节角度
            time.sleep(1.0)
            
            logger.info("机器人已移动到目标位置")
            return True
            
        except Exception as e:
            logger.error(f"移动到目标位置时出错: {e}")
            return False


def load_initial_position(json_path: str) -> np.ndarray:
    """从JSON文件加载初始位置"""
    try:
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        initial_qpos = np.array(data['initial_qpos'], dtype=np.float32)
        logger.info(f"从 {json_path} 加载初始位置: {initial_qpos}")
        return initial_qpos
        
    except Exception as e:
        logger.error(f"加载初始位置文件时出错: {e}")
        # 返回默认初始位置
        default_qpos = np.array([
            -0.5188760159204787, 0.9199788035839638, 0.03223164873566554,
            -1.7877406560427047, 0.7553446936494653, 2.1210877865096927,
            -0.29032256965702596, -1.0
        ], dtype=np.float32)
        logger.info(f"使用默认初始位置: {default_qpos}")
        return default_qpos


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


def execute_action_on_robot_simulation(action: np.ndarray, execution_time: float):
    """
    (占位符) 此函数应包含与机器人硬件接口通信的代码。
    仅在没有真实机器人时使用
    """
    logger.info(f"[ROBOT CONTROL SIMULATION] 正在执行动作: {np.round(action, 3)}")
    logger.info(f"[ROBOT CONTROL SIMULATION] 动作已发送，等待 {execution_time} 秒...")
    time.sleep(execution_time) # 使用传入的参数模拟硬件执行耗时
    logger.info("[ROBOT CONTROL SIMULATION] 动作执行完毕。")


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

# --- 新增: 实机模式下的右下角曲线图（预测 chunk + 历史已执行 qpos） ---
def _create_realtime_action_qpos_plot(predicted_chunk, qpos_history, target_size=(640, 360)):
    """
    predicted_chunk: (K, 8) 预测的动作序列
    qpos_history: (T, 8) 历史执行完成后的 qpos（包含当前步）
    target_size: (w, h)
    """
    try:
        K = int(predicted_chunk.shape[0]) if predicted_chunk is not None else 0
        if not MPL_AVAILABLE or K == 0 or qpos_history is None or len(qpos_history) == 0:
            # 回退占位图
            img = Image.new("RGB", target_size, (16, 16, 16))
            draw = ImageDraw.Draw(img)
            msg = f"Pred len: {K}, Hist len: {0 if qpos_history is None else len(qpos_history)}"
            draw.text((10, 10), msg, fill=(240, 240, 240))
            return img

        hist = np.asarray(qpos_history, dtype=float)  # (T, 8)
        pred = np.asarray(predicted_chunk, dtype=float)  # (K, 8)

        # 2x4 子图
        fig, axes = plt.subplots(2, 4, figsize=(target_size[0] / 100.0, target_size[1] / 100.0), dpi=100)
        axes = axes.flatten()
        for d in range(8):
            ax = axes[d]
            ax.plot(range(hist.shape[0]), hist[:, d], color="#1f77b4", label="qpos_hist", linewidth=1.5)
            ax.plot(range(pred.shape[0]), pred[:, d], color="#d62728", linestyle="--", label="pred_chunk", linewidth=1.2)
            ax.set_title(f"Dim {d+1}", fontsize=8)
            ax.grid(True, alpha=0.3)
            if d == 0:
                ax.legend(fontsize=6, loc="best")
        plt.tight_layout()

        # 转 PIL
        from io import BytesIO
        buf = BytesIO()
        fig.savefig(buf, format="png", dpi=100)
        plt.close(fig)
        buf.seek(0)
        plot_img = Image.open(buf).convert("RGB")
        if plot_img.size != target_size:
            plot_img = plot_img.resize(target_size, Image.BILINEAR)
        return plot_img
    except Exception as e:
        logger.warning(f"生成实时曲线图失败: {e}")
        return Image.new("RGB", target_size, (16, 16, 16))

async def main():
    """主执行函数"""
    parser = argparse.ArgumentParser(description='机器人云端推理控制器 - 从真实机器人或H5文件读取数据并控制')
    parser.add_argument('--server', default='ws://192.168.6.3:18001', help='云端推理服务器地址')
    # ### MODIFICATION START: Add --episode argument ###
    parser.add_argument('--episode', type=str, default='white_bottle_cls_filtered/white_bottle_episode_2_20250930_221226.h5', help='要回放的H5文件路径。如果提供，将使用此文件代替真实传感器数据。')
    # parser.add_argument('--episode', type=str, default=None, help='要回放的H5文件路径。如果提供，将使用此文件代替真实传感器数据。')
    # ### MODIFICATION END ###
    parser.add_argument('--initial-position-json', default='initial_position.json', help='初始位置JSON文件路径')
    parser.add_argument('--urdf', default='urdf/ridgeback_dual_panda2_nomobile.urdf', help='机器人URDF文件路径')
    parser.add_argument('--out_dir', default='live_rendered_output', help='实时渲染图像的输出目录')
    parser.add_argument('--task', default='Pick up the bottle and place it in the designated boxes according to the sound.', help='任务描述')
    parser.add_argument('--fps', type=int, default=15, help='生成视频的帧率')
    parser.add_argument('--width', type=int, default=1280, help='渲染图像宽度')
    parser.add_argument('--height', type=int, default=720, help='渲染图像高度')
    parser.add_argument('--max-steps', type=int, default=300, help="最大执行步数 (当不使用'--episode'时生效)")
    parser.add_argument('--use-hand-camera', action='store_true', help='使用手部相机而不是基座相机')
    parser.add_argument('--start-from-current', action='store_true', help='从当前位置开始执行，而不是预定义的初始位置')
    parser.add_argument('--execution-time', type=float, default=0.5, help='每个动作执行后等待的时间（秒）')
    # 新增：chunk 推理与执行视界
    parser.add_argument('--chunk_size', type=int, default=12, help='一次推理返回的动作序列长度（chunk size）')
    parser.add_argument('--exec_horizon', type=int, default=12, help='每次实际执行的动作步数（不超过chunk长度）')
    # 新增：音频相关参数
    parser.add_argument('--audio-device', type=int, default=DEFAULT_AUDIO_DEVICE, help='音频设备ID')
    parser.add_argument('--audio-samplerate', type=int, default=DEFAULT_AUDIO_SAMPLERATE, help='音频原始采样率')
    parser.add_argument('--audio-duration', type=float, default=AUDIO_DURATION, help='每帧音频时长（秒）')

    parser.add_argument(
        '--mode', 
        type=str, 
        default='render', 
        choices=['render', 'direct', 'interactive'],
        help=(
            "执行模式: "
            "'render' - 渲染返回的动作，保存视频，并在真机上执行. "
            "'direct' - 不渲染，直接将动作发送给机器人. "
            "'interactive' - 渲染每个动作，等待用户确认后再在真机上执行."
        )
    )
    parser.add_argument('--no-display', action='store_true', help='在交互模式下禁用实时窗口显示，仅保存图像文件。')
    parser.add_argument('--simulation', action='store_true', help='强制使用模拟模式，即使机器人硬件可用')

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

        # 初始化机器人控制器
        robot_controller = None
        use_real_robot = ROBOT_AVAILABLE and not args.simulation
        
        if use_real_robot:
            try:
                robot_controller = RealWorldRobotController(
                    use_base_camera=not args.use_hand_camera,
                    audio_device=args.audio_device,
                    audio_samplerate=args.audio_samplerate
                )
                logger.info("真实机器人控制器初始化成功")
            except Exception as e:
                logger.error(f"初始化真实机器人控制器失败: {e}")
                logger.info("切换到模拟模式")
                use_real_robot = False
        
        if not use_real_robot:
            logger.info("运行在模拟模式")
        
        # 加载初始位置
        initial_qpos = load_initial_position(args.initial_position_json)
        
        # 检查是否需要移动到初始位置
        if use_real_robot and not args.start_from_current:
            logger.info("正在移动机器人到初始位置...")
            if not robot_controller.move_to_position(initial_qpos):
                logger.error("移动到初始位置失败")
                return
            logger.info("机器人已移动到初始位置")
        elif args.start_from_current:
            logger.info("从当前位置开始执行")

        if args.mode in ['render', 'interactive'] and not os.path.exists(args.urdf):
            logger.error(f"URDF文件在 '{args.mode}' 模式下是必需的，但未找到: {args.urdf}")
            return

        os.makedirs(args.out_dir, exist_ok=True)
        logger.info(f"输出文件将保存到: {args.out_dir}")

        client = CloudInferenceClient(server_uri=args.server)
        
        pybullet_client = None
        if args.mode in ['render', 'interactive']:
            logger.info("正在初始化PyBullet渲染环境...")
            pybullet_client, robot_id, arm_target_joints, finger_idx, view_matrix, proj_matrix = setup_pybullet_renderer(
                args.urdf, args.width, args.height
            )
            logger.info("渲染环境初始化完毕。")

        user_quit = False # 用于标记是否是用户手动退出
        images, proprio, audio_data = None, None, None  # 修改：添加audio_data
        # 新增：记录历史执行后的 qpos（仅实机/非 episode 使用）
        executed_qpos_history = []

        # ### MODIFICATION START: Add H5 data source option with audio ###
        if args.episode:
            if not os.path.exists(args.episode):
                logger.error(f"H5文件不存在: {args.episode}")
                return
            logger.info(f"加载H5数据源: {args.episode}")
            images, proprio, audio_data = load_episode_data(args.episode)  # 修改：接收audio_data
            num_frames = len(images)
            logger.info(f"已加载 {num_frames} 帧数据。将忽略 '--max-steps' 参数。")
            if audio_data is not None:
                logger.info(f"成功加载音频数据，形状: {audio_data.shape}")
            else:
                logger.warning("H5文件中未找到音频数据")
        else:
            num_frames = args.max_steps
            logger.info(f"使用实时机器人数据源，最大步数: {args.max_steps}")
            # 启动音频录制（如果使用真机且音频可用）
            if use_real_robot and AUDIO_AVAILABLE:
                robot_controller.start_audio_recording()
        # ### MODIFICATION END ###
        
        try:
            if not await client.connect():
                logger.error("无法连接到服务器，程序退出。")
                if pybullet_client: p.disconnect()
                return

            logger.info(f"成功连接到服务器，开始实时数据处理...")
            if args.mode in ['render', 'direct']:
                logger.info("提示：在处理过程中，您可以随时按 'q' 键来终止程序。")

            # --- 修改：从逐步单动作改为 chunk 推理并逐步执行 ---
            global_frame_idx = 0
            step_idx = 0
            while step_idx < num_frames:
                if user_quit:
                    break
                frame_start_time = time.time()
                
                # 准备当前用于推理的观测（包括音频）
                audio_np = None
                if args.episode:
                    current_image_tensor = images[step_idx]
                    current_qpos = proprio[step_idx][:8]
                    current_image_pil = Image.fromarray(np.transpose(current_image_tensor.cpu().numpy().astype(np.uint8), (1, 2, 0)))
                    # 从H5加载音频
                    if audio_data is not None and step_idx < len(audio_data):
                        audio_np = audio_data[step_idx]
                        logger.debug(f"从H5加载音频，形状: {audio_np.shape}")
                else:
                    if use_real_robot:
                        current_image_rgb = robot_controller.get_camera_image()
                        current_qpos = robot_controller.get_robot_state()[:8]
                        # 从真机获取音频段
                        if AUDIO_AVAILABLE:
                            audio_np = robot_controller.get_current_audio_segment(duration=args.audio_duration)
                            if audio_np is not None:
                                logger.debug(f"从真机录制音频，形状: {audio_np.shape}")
                    else:
                        current_image_rgb = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
                        current_qpos = initial_qpos
                    current_image_pil = Image.fromarray(current_image_rgb)

                logger.info(f"--- [步骤 {step_idx+1}/{num_frames}] 正在发送数据进行推理 (chunk_size={args.chunk_size}, audio={'Yes' if audio_np is not None else 'No'}) ---")
                # 调用服务端：请求返回一个动作 chunk（包含音频）
                result = await client.inference(
                    current_image_pil, 
                    current_qpos, 
                    args.task, 
                    chunk_size=args.chunk_size,
                    audio=audio_np  # 传递音频数据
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
                    audio_status = "with audio" if audio_np is not None else "without audio"
                    logger.info(f"接收到动作chunk ({audio_status}), shape={None if action_chunk is None else action_chunk.shape}")
                else:
                    logger.warning("推理失败或未收到有效动作，将使用零动作chunk。")
                    action_chunk = None

                # 退化到零动作或单步
                if action_chunk is None:
                    action_chunk = np.zeros((args.exec_horizon, 8), dtype=float)
                if action_chunk.ndim == 1:
                    action_chunk = action_chunk[0][None, :] if action_chunk.size == 8 else action_chunk[None, :]

                # 实际要执行的步数（不超过chunk长度、exec_horizon与剩余帧数）
                remaining = num_frames - step_idx
                num_steps_to_execute = int(min(args.exec_horizon, action_chunk.shape[0], max(1, remaining)))

                # 执行 chunk 内的动作
                for i in range(num_steps_to_execute):
                    predicted_action = action_chunk[i]

                    if args.mode == 'direct':
                        if use_real_robot:
                            success = robot_controller.execute_action(predicted_action)
                            if not success:
                                logger.warning("动作执行失败")
                            else:
                                logger.info(f"动作已发送，等待 {args.execution_time} 秒...")
                                time.sleep(args.execution_time)
                        else:
                            execute_action_on_robot_simulation(predicted_action, args.execution_time)

                        # q 键退出
                        char = kblistener.get_char()
                        if char and char.lower() == 'q':
                            logger.info("检测到用户按键 'q'，正在终止...")
                            user_quit = True
                            break

                    elif args.mode == 'interactive':
                        logger.info("正在渲染并生成2x2合成图以供预览...")
                        # 渲染仿真预览
                        sim_rgb = render_frame(robot_id, predicted_action, arm_target_joints, finger_idx, 
                                               view_matrix, proj_matrix, args.width, args.height)
                        sim_pil = Image.fromarray(sim_rgb)
                        try:
                            infer_step = step_idx
                            exec_idx = i
                            info_text = f"Infer Step: {infer_step} | Executing Action: {exec_idx}"
                            sim_pil = _annotate_simulation_frame(sim_pil, info_text)
                        except Exception as e:
                            logger.warning(f"为仿真图添加注释失败: {e}")

                        # 预览：左上=输入帧；右上/右下仅占位
                        inference_pil = current_image_pil.copy()
                        if args.episode:
                            current_sim_step = step_idx + i
                            gt_frame_tensor = images[min(current_sim_step, num_frames - 1)]
                            gt_pil = Image.fromarray(np.transpose(gt_frame_tensor.cpu().numpy().astype(np.uint8), (1, 2, 0)))
                            gt_qpos_for_chunk = proprio[step_idx : min(step_idx + action_chunk.shape[0], num_frames), :8]
                            plot_pil = create_action_plot(
                                predicted_chunk=action_chunk,
                                gt_qpos_chunk=gt_qpos_for_chunk,
                                action_exec_horizon=args.exec_horizon,
                                current_step_in_chunk=i,
                                target_size=(args.width // 2, args.height // 2)
                            )
                        else:
                            gt_pil = inference_pil.copy()  # 预览占位
                            plot_pil = Image.new("RGB", (args.width // 2, args.height // 2), (16, 16, 16))

                        final_frame_pil = combine_frames(
                            inference_img=inference_pil,
                            gt_img=gt_pil if args.episode else gt_pil,
                            sim_img=sim_pil,
                            plot_img=plot_pil,
                            size=(args.width, args.height)
                        )
                        final_frame_np = np.array(final_frame_pil)
                        display_or_save_frame(final_frame_np, global_frame_idx, args.out_dir, args.no_display, display_available)

                        # 交互确认（空回车视为确认）
                        while True:
                            user_input_raw = input(">>> 是否执行这个动作? (回车/空 表示确认, y/n/q): ")
                            user_input = user_input_raw.strip().lower()
                            if user_input in ['', 'y', 'yes']:
                                # 执行动作
                                if use_real_robot:
                                    success = robot_controller.execute_action(predicted_action)
                                    if not success:
                                        logger.warning("动作执行失败")
                                    else:
                                        logger.info(f"动作已发送，等待 {args.execution_time} 秒...")
                                        time.sleep(args.execution_time)
                                        # 执行后抓取实时图与 qpos，并保存最终帧（仅非 episode）
                                        if not args.episode:
                                            try:
                                                exec_rgb = robot_controller.get_camera_image()
                                            except Exception:
                                                exec_rgb = np.array(inference_pil)
                                            try:
                                                exec_qpos = robot_controller.get_robot_state()[:8]
                                            except Exception:
                                                exec_qpos = predicted_action
                                            executed_qpos_history.append(exec_qpos)
                                            exec_pil = Image.fromarray(exec_rgb)

                                            plot_pil = _create_realtime_action_qpos_plot(
                                                predicted_chunk=action_chunk,
                                                qpos_history=np.asarray(executed_qpos_history, dtype=float),
                                                target_size=(args.width // 2, args.height // 2)
                                            )

                                            # 复用 sim_pil，左上保持推理输入帧
                                            final_after_exec = combine_frames(
                                                inference_img=inference_pil,
                                                gt_img=exec_pil,
                                                sim_img=sim_pil,
                                                plot_img=plot_pil,
                                                size=(args.width, args.height)
                                            )
                                            frame_path = os.path.join(args.out_dir, f"frame_{global_frame_idx:06d}.png")
                                            final_after_exec.save(frame_path)
                                else:
                                    execute_action_on_robot_simulation(predicted_action, args.execution_time)
                                    if not args.episode:
                                        exec_rgb = np.array(inference_pil)
                                        exec_qpos = predicted_action
                                        executed_qpos_history.append(exec_qpos)
                                        exec_pil = Image.fromarray(exec_rgb)
                                        plot_pil = _create_realtime_action_qpos_plot(
                                            predicted_chunk=action_chunk,
                                            qpos_history=np.asarray(executed_qpos_history, dtype=float),
                                            target_size=(args.width // 2, args.height // 2)
                                        )
                                        final_after_exec = combine_frames(
                                            inference_img=inference_pil,
                                            gt_img=exec_pil,
                                            sim_img=sim_pil,
                                            plot_img=plot_pil,
                                            size=(args.width, args.height)
                                        )
                                        frame_path = os.path.join(args.out_dir, f"frame_{global_frame_idx:06d}.png")
                                        final_after_exec.save(frame_path)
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

                        # 执行后生成了最终帧才递增
                        global_frame_idx += 1

                    else:  # render 模式
                        # 先执行动作（真机/模拟），再抓图与记录 qpos
                        if use_real_robot:
                            success = robot_controller.execute_action(predicted_action)
                            if not success:
                                logger.warning("动作执行失败")
                            logger.info(f"动作已发送，等待 {args.execution_time} 秒...")
                            time.sleep(args.execution_time)
                            # 执行完成，抓实时图与 qpos（用于右上与历史）
                            if not args.episode:
                                try:
                                    exec_rgb = robot_controller.get_camera_image()
                                except Exception:
                                    exec_rgb = np.array(current_image_pil)
                                try:
                                    exec_qpos = robot_controller.get_robot_state()[:8]
                                except Exception:
                                    exec_qpos = predicted_action
                                executed_qpos_history.append(exec_qpos)
                                exec_pil = Image.fromarray(exec_rgb)
                        else:
                            execute_action_on_robot_simulation(predicted_action, args.execution_time)
                            if not args.episode:
                                exec_rgb = np.array(current_image_pil)
                                exec_qpos = predicted_action
                                executed_qpos_history.append(exec_qpos)
                                exec_pil = Image.fromarray(exec_rgb)

                        # 渲染仿真图并叠字
                        sim_rgb = render_frame(robot_id, predicted_action, arm_target_joints, finger_idx, 
                                               view_matrix, proj_matrix, args.width, args.height)
                        sim_pil = Image.fromarray(sim_rgb)
                        try:
                            infer_step = step_idx
                            exec_idx = i
                            info_text = f"Infer Step: {infer_step} | Executed Action: {exec_idx}"
                            sim_pil = _annotate_simulation_frame(sim_pil, info_text)
                        except Exception as e:
                            logger.warning(f"为仿真图添加注释失败: {e}")

                        # 生成2x2合成图并保存：左上=输入帧；右上=执行时刻实时图；右下=历史曲线
                        inference_pil = current_image_pil.copy()
                        if args.episode:
                            # ...existing code (episode 情况维持原逻辑，有 GT 与专用曲线)...
                            gt_frame_tensor = images[min(step_idx + i, num_frames - 1)]
                            gt_pil = Image.fromarray(np.transpose(gt_frame_tensor.cpu().numpy().astype(np.uint8), (1, 2, 0)))
                            gt_qpos_for_chunk = proprio[step_idx : min(step_idx + action_chunk.shape[0], num_frames), :8]
                            plot_pil = create_action_plot(
                                predicted_chunk=action_chunk,
                                gt_qpos_chunk=gt_qpos_for_chunk,
                                action_exec_horizon=args.exec_horizon,
                                current_step_in_chunk=i,
                                target_size=(args.width // 2, args.height // 2)
                            )
                            final_frame_pil = combine_frames(
                                inference_img=inference_pil,
                                gt_img=gt_pil,
                                sim_img=sim_pil,
                                plot_img=plot_pil,
                                size=(args.width, args.height)
                            )
                        else:
                            plot_pil = _create_realtime_action_qpos_plot(
                                predicted_chunk=action_chunk,
                                qpos_history=np.asarray(executed_qpos_history, dtype=float),
                                target_size=(args.width // 2, args.height // 2)
                            )
                            final_frame_pil = combine_frames(
                                inference_img=inference_pil,
                                gt_img=exec_pil,
                                sim_img=sim_pil,
                                plot_img=plot_pil,
                                size=(args.width, args.height)
                            )

                        frame_filename = f"frame_{global_frame_idx:06d}.png"
                        frame_path = os.path.join(args.out_dir, frame_filename)
                        final_frame_pil.save(frame_path)

                        # 仅在完成最终帧后递增索引
                        global_frame_idx += 1

                    # 在 render/direct 模式支持按 q 退出
                    if args.mode in ['render', 'direct'] and not user_quit:
                        char = kblistener.get_char()
                        if char and char.lower() == 'q':
                            logger.info("检测到用户按键 'q'，正在终止...")
                            user_quit = True
                            break

                # 推进主索引
                step_idx += num_steps_to_execute

                frame_end_time = time.time()
                logger.info(f"步骤推进到 {step_idx}/{num_frames}，耗时: {frame_end_time - frame_start_time:.2f}s\n")

            # --- 结束 chunk 执行循环 ---

        except Exception as e:
            logger.error(f"在主循环中发生未预期的错误: {e}", exc_info=True)
        finally:
            logger.info("处理完成，正在清理资源...")
            
            # 停止音频录制
            if use_real_robot and AUDIO_AVAILABLE:
                robot_controller.stop_audio_recording()
            
            if pybullet_client and p.isConnected():
                p.disconnect()
            if CV2_AVAILABLE and not args.no_display and display_available:
                cv2.destroyAllWindows()
            await client.close()

            # ### MODIFICATION: 根据退出方式和数据源显示不同信息 ###
            if user_quit:
                logger.info("程序已由用户手动终止。")
            elif args.episode:
                logger.info(f"H5文件中的所有 {num_frames} 帧已处理完毕。")
            else:
                logger.info(f"达到最大步数 ({args.max_steps})，程序结束。")
            
            stats = client.get_statistics()
            if stats:
                logger.info(f"推理统计信息: {stats}")
                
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