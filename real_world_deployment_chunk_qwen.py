#!/usr/bin/env python3
"""
优化后的推理脚本 (O) - optimized_deployment.py
基于原始脚本优化，专门用于云端服务器推理
MODIFIED: Executes a specified number of actions from each predicted chunk.
MODIFIED: Renders a 2x2 grid showing inference/GT/sim frames and a qpos/action plot.
MODIFIED: 使用 Qwen2_5Omni 模型替代 OpenVLA
MODIFIED: 添加简单版本的 history 支持（无 latent_action_model）
MODIFIED: 添加音频支持
MODIFIED: 添加音频波形叠加功能
MODIFIED: 优化音频保存逻辑，使用soundfile库
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"  # 设置使用的GPU设备
import time
import torch
import torch.nn as nn
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pickle
import functools
import logging
from typing import Optional
import cv2
import h5py
import pybullet as p
import pybullet_data
import subprocess

# MODIFIED: 使用 Qwen2_5 相关导入
from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

from prismatic.vla.datasets.real_world_dataset import denormalize_action

import torchvision

from prismatic.models.policy.transformer_utils import MAPBlock

from prismatic.models.backbones.llm.prompting import PurePromptBuilder

# -- NEW IMPORTS FOR PLOTTING AND IMAGE MANIPULATION --
import io
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for server-side rendering
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator  # NEW: 控制刻度数量
from io import BytesIO  # NEW: 用于音频波形叠加
# MODIFIED: 使用soundfile替代scipy.io.wavfile进行音频保存
import soundfile as sf
# -- END NEW IMPORTS --

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 设置设备和常量
DEVICE = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
np.set_printoptions(formatter={"float": lambda x: "{0:0.3f}".format(x)})

# NEW: 音频波形叠加函数（从 real_world_dataset.py 复制）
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
        clip_index: clip索引，用于调试文件命名
        image_index: 图像索引，用于调试文件命名
    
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
        debug_path = os.path.join(debug_dir, f"frame_clip.png")
        result_image.save(debug_path)
    
    return result_image

class ModelLoader:
    """模型加载器，单例模式"""
    _instance = None
    _model_cache = {}
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def get_vla(self, pretrained_checkpoint: str):
        """获取VLA模型（Qwen2_5），支持缓存"""
        if pretrained_checkpoint in self._model_cache:
            return self._model_cache[pretrained_checkpoint]
        
        print(f"加载Qwen2_5模型: {pretrained_checkpoint}")
        
        # MODIFIED: 使用 Qwen2_5 模型和处理器
        processor = Qwen2_5OmniProcessor.from_pretrained(pretrained_checkpoint, trust_remote_code=True)
        vla = Qwen2_5OmniForConditionalGeneration.from_pretrained(
            pretrained_checkpoint,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
        vla.disable_talker()
        
        # 缓存模型
        self._model_cache[pretrained_checkpoint] = (vla, processor)
        print("Qwen2_5模型加载完成")
        
        return vla, processor

# 全局模型加载器实例
model_loader = ModelLoader()

class OptimizedActionDecoder(nn.Module):
    """优化的动作解码器 - 与训练脚本保持一致"""
    def __init__(self, window_size=8, hidden_dim=512):
        super().__init__()
        self.window_size = window_size
        # MODIFIED: 使用 3584 作为 vis_dim 以匹配 Qwen2_5 的输出维度
        self.attn_pool = MAPBlock(n_latents=1, vis_dim=3584, embed_dim=hidden_dim, n_heads=max(1, hidden_dim // 64))
        self.proprio_proj = nn.Sequential(nn.Linear(8, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
        self.proj = nn.Sequential(nn.Linear(hidden_dim * 2, window_size * 8))

        # 时间集成缓冲区
        self.temporal_size = window_size
        self.temporal_mask = torch.flip(torch.triu(torch.ones(self.temporal_size, self.temporal_size, dtype=torch.bool)), dims=[1]).numpy()
        self.action_buffer = np.zeros((self.temporal_size, self.temporal_size, 8))
        self.action_buffer_mask = np.zeros((self.temporal_size, self.temporal_size), dtype=np.bool_)
        balancing_factor = 0.1
        self.temporal_weights = np.array([np.exp(-1 * balancing_factor * i) for i in range(self.temporal_size)])[:, None]

        # 预热状态
        self.is_warmed_up = False
        self.warmup_counter = 0

    def forward(self, visual_embed, proprio):
        """前向传播，支持批处理优化"""
        with torch.cuda.amp.autocast(enabled=False):
            proprio = self.proprio_proj(proprio)
            pooled_visual = self.attn_pool(visual_embed)
            action = self.proj(torch.cat([pooled_visual, proprio], dim=-1))
        return action

    def reset(self):
        """重置缓冲区"""
        self.action_buffer.fill(0)
        self.action_buffer_mask.fill(False)
        self.is_warmed_up = False
        self.warmup_counter = 0

    def mix_action(self, action):
        """混合动作预测，包含预热逻辑"""
        pred_action = np.array(action.tolist())
        
        # 移位缓冲区
        self.action_buffer[1:, :, :] = self.action_buffer[:-1, :, :]
        self.action_buffer_mask[1:, :] = self.action_buffer_mask[:-1, :]
        self.action_buffer[:, :-1, :] = self.action_buffer[:, 1:, :]
        self.action_buffer_mask[:, :-1] = self.action_buffer_mask[:, 1:]
        self.action_buffer_mask = self.action_buffer_mask * self.temporal_mask
        
        # 添加新动作
        self.action_buffer[0] = pred_action
        self.action_buffer_mask[0] = np.array([True] * self.temporal_mask.shape[0], dtype=np.bool_)
        
        # 加权平均
        weighted = self.action_buffer[:, 0, :] * (self.action_buffer_mask[:, 0:1] * self.temporal_weights)
        denom = np.sum(self.action_buffer_mask[:, 0:1] * self.temporal_weights)
        
        if denom == 0:
            action_prediction = np.zeros((8,), dtype=float)
        else:
            action_prediction = np.sum(weighted, axis=0) / denom
            
        # 预热逻辑
        self.warmup_counter += 1
        if self.warmup_counter >= 3:
            self.is_warmed_up = True
        
        action_prediction = np.nan_to_num(action_prediction, nan=0.0, posinf=0.0, neginf=0.0)
        return action_prediction


class OptimizedWrappedModel(nn.Module):
    """优化的包装模型 - 适配 Qwen2_5"""
    def __init__(self, vla, freeze_vla=True, window_size=8):
        super().__init__()
        self.vla = vla
        self.window_size = window_size
        self.action_decoder = OptimizedActionDecoder(window_size=window_size)
        
        if freeze_vla:
            self.vla.requires_grad_(False)
            self.vla.eval()

    def forward(self, batch, train=False):
        """前向传播，优化内存使用"""
        # 对于冻结的VLA使用no_grad
        with torch.no_grad():
            with torch.cuda.amp.autocast():
                # MODIFIED: 使用 Qwen2_5 的 thinker 进行推理
                vla_output = self.vla.thinker(
                    **batch["qwen_inputs"],
                    output_hidden_states=True,
                )
        
        pred_action = self.action_decoder_forward(batch, vla_output)
        return vla_output, pred_action

    def action_decoder_forward(self, batch, slow_output):
        """动作解码器前向传播 - 适配 Qwen2_5 输出"""
        device = slow_output.hidden_states[-1].device
        
        # MODIFIED: Qwen2_5 的隐藏状态直接使用
        visual_embed = slow_output.hidden_states[-1].to(torch.float)
        proprio = batch['proprio'].float()
        
        pred_action = self.action_decoder(visual_embed=visual_embed, proprio=proprio).reshape(-1, self.window_size, 8)
        
        # MODIFICATION: Return the entire action chunk (shape: [window_size, 8])
        return pred_action[0].cpu().numpy()


@functools.lru_cache(maxsize=1000)
def build_prompt_cached(instruction: str, action_tokens: str = "", has_history: bool = False, hist_action_tokens: str = ""):
    """缓存的提示构建函数 - 与训练脚本保持一致"""
    if has_history and hist_action_tokens:
        input_prompt = f"What action should the robot take to {instruction.lower()}? History action {hist_action_tokens}"
    else:
        input_prompt = f"What action should the robot take to {instruction.lower()}?"
    
    return input_prompt


def process_qwen_inputs(image_pil, instruction, processor, device, audio=None, prev_hist_action=None):
    """处理 Qwen2_5 模型的输入，支持音频"""
    # MODIFIED: 更新提示构建逻辑以支持 history
    has_history = prev_hist_action is not None and len(prev_hist_action) > 0
    
    if has_history:
        input_prompt = f"What action should the robot take to {instruction.lower()}? History action {prev_hist_action}"
    else:
        input_prompt = f"What action should the robot take to {instruction.lower()}?"
    
    # MODIFIED: 构建包含音频的 conversation
    content = [
        {"type": "image", "image": image_pil},
    ]
    
    # 添加音频（如果有）
    if audio is not None:
        content.append({"type": "audio", "audio": audio})
    
    content.append({"type": "text", "text": input_prompt})
    
    conversation = [
        {
            "role": "user",
            "content": content,
        },
    ]
    
    text_prompt = processor.apply_chat_template(
        conversation, add_generation_prompt=True, tokenize=False
    )
    
    # MODIFIED: 处理音频输入
    qwen_inputs = processor(
        text=text_prompt,
        images=image_pil,
        audio=audio,
        return_tensors="pt",
        padding=True,
        use_audio_in_video=False
    )
    
    # 移动到设备
    for key in qwen_inputs:
        if isinstance(qwen_inputs[key], torch.Tensor):
            if key == "pixel_values" or key == "input_features":
                qwen_inputs[key] = qwen_inputs[key].to(torch.bfloat16).to(device)
            elif key == "feature_attention_mask":
                qwen_inputs[key] = qwen_inputs[key].to(torch.int32).to(device)
            else:
                qwen_inputs[key] = qwen_inputs[key].to(torch.int64).to(device)

    return qwen_inputs


class OptimizedUniVLAInference:
    """优化的UniVLA推理类 - 使用 Qwen2_5，支持音频和音频叠加"""
    def __init__(
        self,
        saved_model_path: str = "real_world_log/20251018_125734/20251022_212904_step_100000",
        decoder_path: str = "real_world_log/20251018_125734/20251022_212904_step_100000/action_decoder-100000.pt",
        stats_path: str = "white_bottle_cls_filtered/stats/dataset_stats.pkl",
        unnorm_key: Optional[str] = None,
        action_chunk_size: int = 8,
        warmup_steps: int = 3,
        use_history: bool = True,  # NEW: 控制是否使用 history
        enable_audio_overlay: bool = False,  # NEW: 控制是否启用音频叠加
        audio_overlay_config: dict = None  # NEW: 音频叠加配置
    ) -> None:
        os.environ["TOKENIZERS_PARALLELISM"] = "false"

        # 加载模型
        vla, self.processor = model_loader.get_vla(saved_model_path)
        vla.eval().to(DEVICE)

        # 创建包装模型
        self.wrapped_model = OptimizedWrappedModel(vla=vla, freeze_vla=True, window_size=action_chunk_size)

        # 加载动作解码器权重
        self._load_decoder_weights(decoder_path)

        self.wrapped_model.eval().to(DEVICE)

        # 加载归一化统计数据
        self._load_norm_stats(stats_path)

        self.unnorm_key = unnorm_key
        self.task_description = None
        self.prev_hist_action = ""  # NEW: 初始化历史动作
        self.use_history = use_history  # NEW: 保存 history 开关
        self.warmup_steps = warmup_steps
        self.step_count = 0

        # NEW: 音频叠加配置
        self.enable_audio_overlay = enable_audio_overlay
        self.audio_overlay_config = audio_overlay_config or {
            'overlay_width': 80,
            'overlay_height': 40,
            'sample_rate': 16000,
            # 'debug_dir': None
        }

        # 预处理器
        self.color_aug = torchvision.transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05)

        # 性能统计
        self.inference_times = []
        self.last_inference_time = 0

        print(f"OptimizedUniVLAInference初始化完成（Qwen2_5 with simple history and audio overlay: {enable_audio_overlay}）")

    def _load_decoder_weights(self, decoder_path):
        """加载解码器权重"""
        if not os.path.exists(decoder_path):
            print(f"解码器权重文件不存在: {decoder_path}")
            return

        try:
            ckpt = torch.load(decoder_path, map_location="cpu")
            if isinstance(ckpt, dict) and "state_dict" in ckpt:
                self.wrapped_model.action_decoder.load_state_dict(ckpt["state_dict"])
            else:
                self.wrapped_model.action_decoder.load_state_dict(ckpt, strict=False)
            print("成功加载动作解码器权重")
        except Exception as e:
            logger.error(f"加载解码器权重失败: {e}")

    def _load_norm_stats(self, stats_path):
        """加载归一化统计数据"""
        if os.path.exists(stats_path):
            try:
                with open(stats_path, 'rb') as f:
                    self.norm_stats = pickle.load(f)
                print("成功加载归一化统计数据")
            except Exception as e:
                logger.error(f"加载归一化统计数据失败: {e}")
                self.norm_stats = None
        else:
            print(f"归一化统计文件不存在: {stats_path}")
            self.norm_stats = None

    def reset(self, task_description: str) -> None:
        """重置推理状态"""
        self.task_description = task_description
        self.wrapped_model.action_decoder.reset()
        self.prev_hist_action = ""  # MODIFIED: 重置历史动作
        self.step_count = 0
        print(f"重置推理状态，任务: {task_description}")

    def warmup(self):
        """预热模型"""
        print("开始模型预热...")
        dummy_image = Image.new('RGB', (224, 224), color=(128, 128, 128))
        dummy_proprio = torch.zeros((1, 8), device=DEVICE)
        # MODIFIED: 添加 dummy 音频
        dummy_audio = np.zeros((160000,), dtype=np.float32)  # 假设采样率为16kHz，1秒音频
        
        # 执行几次预热推理
        for i in range(self.warmup_steps):
            try:
                _ = self.step(dummy_image, "warmup task", dummy_proprio, audio=dummy_audio)
            except Exception as e:
                print(f"预热步骤 {i+1} 失败: {e}")
        
        print("模型预热完成")

    def step(self, image: Image.Image, task_description: Optional[str] = None, proprio=None, audio=None, *args, **kwargs) -> np.ndarray:
        """执行单步推理 - 使用 Qwen2_5，支持音频和音频叠加"""
        start_time = time.time()

        # 更新任务描述
        if task_description is not None and task_description != self.task_description:
            self.reset(task_description)

        # 归一化关节状态
        if proprio is not None and self.norm_stats is not None:
            proprio = self._normalize_proprio(proprio)

        try:
            with torch.no_grad():
                # 图像预处理（包含可选的音频叠加）
                image_processed = self._preprocess_image(image, audio)
                
                # MODIFIED: 使用 Qwen2_5 的输入处理，传入历史动作和音频
                hist_action_to_use = self.prev_hist_action if self.use_history else None
                qwen_inputs = process_qwen_inputs(
                    image_processed,  # NEW: 使用可能叠加了音频的图像
                    self.task_description, 
                    self.processor, 
                    DEVICE,
                    audio=audio,  # MODIFIED: 添加音频参数
                    prev_hist_action=hist_action_to_use
                )
                
                # 准备批次数据
                batch = {
                    'qwen_inputs': qwen_inputs,
                    'proprio': proprio.to(DEVICE) if proprio is not None else torch.zeros((1, 8), device=DEVICE),
                }
                
                # 执行推理
                vla_output, pred_action_chunk = self.wrapped_model(batch, train=False)

                # 反归一化动作
                if self.norm_stats is not None:
                    pred_action_chunk = denormalize_action(pred_action_chunk, self.norm_stats)

                # MODIFIED: 更新历史动作（简单版本：直接使用动作值）
                if self.use_history:
                    self._update_history_simple(pred_action_chunk)

                self.step_count += 1

        except Exception as e:
            logger.error(f"推理步骤失败: {e}")
            import traceback
            traceback.print_exc()
            pred_action_chunk = np.zeros((self.wrapped_model.window_size, 8), dtype=np.float32)

        # 记录推理时间
        inference_time = time.time() - start_time
        self.last_inference_time = inference_time
        self.inference_times.append(inference_time)
        
        # 保持推理时间列表大小
        if len(self.inference_times) > 100:
            self.inference_times.pop(0)

        return pred_action_chunk

    def _normalize_proprio(self, proprio):
        """归一化关节状态"""
        proprio_mean = torch.tensor(self.norm_stats["qpos_mean"]).to(proprio.device)
        proprio_std = torch.tensor(self.norm_stats["qpos_std"]).to(proprio.device)
        proprio_std = torch.where(proprio_std == 0, torch.ones_like(proprio_std), proprio_std)
        return (proprio - proprio_mean) / proprio_std

    def _preprocess_image(self, image, audio=None):
        """预处理图像 - 支持音频叠加"""
        if not isinstance(image, Image.Image):
            if isinstance(image, np.ndarray):
                image = Image.fromarray(image)
            else:
                raise ValueError("不支持的图像格式")
        
        # 应用颜色增强（仅在非预热时）
        if self.task_description != "warmup task":
            image = self.color_aug(image)
        
        # NEW: 可选的音频叠加
        if self.enable_audio_overlay and audio is not None:
            try:
                image = overlay_audio_waveform(
                    image_pil=image,
                    audio_data=audio,
                    overlay_width=self.audio_overlay_config['overlay_width'],
                    overlay_height=self.audio_overlay_config['overlay_height'],
                    sample_rate=self.audio_overlay_config['sample_rate'],
                    # debug_dir=self.audio_overlay_config.get('debug_dir'),
                )
                print(f"Applied audio overlay to image at step {self.step_count}")
            except Exception as e:
                print(f"音频叠加失败: {e}")
        
        return image

    def _prepare_batch(self, pixel_values, proprio):
        """准备批次数据"""
        batch = {
            'pixel_values': pixel_values.unsqueeze(0).to(torch.bfloat16).to(DEVICE),
            'proprio': proprio.to(DEVICE) if proprio is not None else torch.zeros((1, 8), device=DEVICE),
            'instructions': [self.task_description],
        }
        
        input_ids, attention_mask = process_batch_efficiently(batch, self.processor, self.prev_hist_action)
        batch["input_ids"] = input_ids.to(DEVICE)
        batch["attention_mask"] = attention_mask.to(DEVICE)
        
        return batch

    def _update_history_simple(self, pred_action_chunk):
        """
        更新历史动作（简单版本，无 latent_action_model）
        将预测的动作块转换为简单的字符串表示
        """
        try:
            # 取第一个动作作为历史
            first_action = pred_action_chunk[0]
            
            # 将动作值量化为离散 token（简化版本）
            # 这里使用简单的分桶策略，将每个动作分量映射到 0-31 的范围
            action_tokens = []
            for val in first_action:
                # 假设动作已经归一化到 [-1, 1] 范围
                # 映射到 [0, 31]
                token_idx = int(np.clip((val + 1.0) * 15.5, 0, 31))
                action_tokens.append(f'<ACT_{token_idx}>')
            
            self.prev_hist_action = ''.join(action_tokens)
            
            print(f"Updated history: {self.prev_hist_action}")
        except Exception as e:
            print(f"更新历史动作失败: {e}")
            self.prev_hist_action = ""

    def get_performance_stats(self):
        """获取性能统计"""
        if not self.inference_times:
            return {}
        
        return {
            'avg_inference_time': np.mean(self.inference_times),
            'min_inference_time': np.min(self.inference_times),
            'max_inference_time': np.max(self.inference_times),
            'std_inference_time': np.std(self.inference_times),
            'last_inference_time': self.last_inference_time,
            'total_steps': self.step_count,
            'sample_count': len(self.inference_times)
        }

# --- NEW HELPER FUNCTIONS FOR PLOTTING AND STITCHING ---

def create_action_plot(predicted_chunk, gt_qpos_chunk, action_exec_horizon, current_step_in_chunk, target_size=None, dpi=220):
    """Creates a plot comparing predicted actions and ground truth qpos, returns as PIL Image.
    target_size: optional (width, height) in pixels to render the figure directly at target quadrant resolution.
    """
    # 根据目标尺寸确定 figsize 和 dpi，直接生成目标分辨率，避免后续缩放带来的模糊
    if target_size is not None:
        fig_w_px, fig_h_px = target_size
        dpi_val = dpi
        figsize = (fig_w_px / dpi_val, fig_h_px / dpi_val)
    else:
        dpi_val = dpi
        figsize = (8, 10)

    # 关闭 constrained_layout，使用手动边距，避免尺寸被动态调整
    fig, axes = plt.subplots(4, 2, figsize=figsize, dpi=dpi_val, constrained_layout=False)
    axes = axes.flatten()
    num_steps = len(gt_qpos_chunk)
    x_axis = np.arange(num_steps)

    # 局部导入以避免修改全局 imports
    from matplotlib.ticker import FixedLocator

    # 统一样式，减小元素占用，避免重叠
    for i in range(8):
        ax = axes[i]
        # 仅画线，去掉标记点；减小线宽
        ax.plot(x_axis, gt_qpos_chunk[:, i], label='Ground Truth qpos', color='dodgerblue', linewidth=0.5, linestyle='--')
        ax.plot(x_axis, predicted_chunk[:num_steps, i], label='Predicted Action', color='crimson', linewidth=0.7)
        # 绿色表示当前步
        ax.axvline(x=current_step_in_chunk, color='green', linestyle='-', linewidth=0.7, label='Current Step' if i==0 else None)
        # 橙色表示动作执行终点（只在第一个子图带 label，避免图例重复）
        if 0 <= action_exec_horizon <= num_steps:
            ax.axvline(x=action_exec_horizon, color='orange', linestyle='-', linewidth=0.6, label='Exec Horizon' if i==0 else None)

        # 更小的标题与刻度字号；标题向下移动一点（pad）
        ax.set_title(f"Joint {i+1}", fontsize=3, pad=0.7)

        # 刻度字号小且刻度线非常短；减小刻度与标签之间的距离（pad）
        ax.tick_params(axis='both', labelsize=3, length=1.5, width=0.2, pad=1)

        # 横坐标刻度显示偶数（双数）
        even_ticks = np.arange(0, num_steps, 2)
        # 如果只剩一个刻度也要保证显示
        if even_ticks.size == 0:
            even_ticks = np.array([0])
        ax.xaxis.set_major_locator(FixedLocator(even_ticks))

        # 纵坐标仍限制刻度数量，避免挤压
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune='both'))

        # 轻量网格
        ax.grid(True, linestyle=':', linewidth=0.5, alpha=0.5)

    # 全局图例放到最下面（为图例预留底部空间）
    handles, labels = axes[0].get_legend_handles_labels()
    # 增加底部留白以避免图例被裁剪并使图例不遮挡子图
    # 修改：减小左右间隙并增大纵向间距，让子图横向显得更宽、纵向间距稍大
    fig.subplots_adjust(left=0.06, right=0.995, top=0.93, bottom=0.11, wspace=0.16, hspace=0.59)
    # 将图例放在画布最底部中央，一行显示
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, -0.01), ncol=4, frameon=False, prop={'size':4})
    fig.suptitle('Actions vs. Ground Truth Qpos', fontsize=4, y=0.98)

    buf = io.BytesIO()
    # 不使用 bbox_inches='tight' 保持图像像素尺寸稳定
    plt.savefig(buf, format='png', dpi=dpi_val, facecolor='white')
    plt.close(fig)
    buf.seek(0)
    plot_img = Image.open(buf)
    return plot_img

def _draw_title_top_right(pil_img, text, font_path="/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_size=20, margin=8, pad=6):
    """在图像右上角叠加标题，半透明背景，不遮挡左上角内容。"""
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
    """保持纵横比缩放并铺底，避免拉伸。"""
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
    """Stitches four PIL images into a 2x2 grid with titles on top-right of each.
    The bottom-right plot is aspect-preserving (no stretching)."""
    grid_w, grid_h = size
    q_w, q_h = grid_w // 2, grid_h // 2

    # Resize 3帧到象限尺寸（允许拉伸），右下图表保持等比不拉伸
    resample_filter = Image.Resampling.LANCZOS if hasattr(Image, 'Resampling') else Image.LANCZOS
    inf_img_resized = inference_img.resize((q_w, q_h), resample_filter)
    gt_img_resized = gt_img.resize((q_w, q_h), resample_filter)
    sim_img_resized = sim_img.resize((q_w, q_h), resample_filter)

    # 图表保持等比缩放并填充，避免拉伸
    plot_img_resized = _resize_keep_aspect_with_padding(plot_img, (q_w, q_h), background=(255, 255, 255))

    # 在各子图右上角叠加英文标题；左下角(仿真帧)标题仍在右上角，不会挡住左上角 step 文本
    inf_img_annot = _draw_title_top_right(inf_img_resized, "Inference")
    gt_img_annot = _draw_title_top_right(gt_img_resized, "Ground Truth")
    sim_img_annot = _draw_title_top_right(sim_img_resized, "Simulation")
    plot_img_annot = _draw_title_top_right(plot_img_resized, "Action/Qpos Plot")

    # 合成 2x2
    combined_image = Image.new('RGB', (grid_w, grid_h))
    combined_image.paste(inf_img_annot, (0, 0))
    combined_image.paste(gt_img_annot, (q_w, 0))
    combined_image.paste(sim_img_annot, (0, q_h))
    combined_image.paste(plot_img_annot, (q_w, q_h))

    return combined_image
# --- END NEW HELPER FUNCTIONS ---


if __name__ == "__main__":
    episode_path = "white_bottle_full_filtered/white_bottle_episode_20_20251012_145451.h5"
    urdf_path = "urdf/ridgeback_dual_panda2_nomobile.urdf"
    out_dir = "inference_renders"
    width, height = 1280, 720
    fps = 5

    # MODIFICATION: Specify how many actions to execute from each predicted chunk.
    ACTION_EXEC_HORIZON = 8

    # NEW: 创建音频输出目录
    audio_out_dir = os.path.join(out_dir, "inference_audio")
    os.makedirs(audio_out_dir, exist_ok=True)

    # NEW: 配置音频叠加
    audio_overlay_config = {
        'overlay_width': 80,
        'overlay_height': 40,
        'sample_rate': 16000,
        # 'debug_dir': os.path.join(out_dir, "audio_overlay_debug")
    }

    # NEW: 创建推理实例，启用音频叠加
    inference = OptimizedUniVLAInference(
        enable_audio_overlay=False,  # NEW: 启用音频叠加
        audio_overlay_config=audio_overlay_config  # NEW: 音频叠加配置
    )
    inference.warmup()

    print(f"Loading episode data from {episode_path}")
    with h5py.File(episode_path, 'r') as f:
        rgb_sizes = f["rgb_sizes"][:]
        rgb_data = f["rgb_data"][:]
        proprio = np.array(f["proprio"])
        
        # MODIFIED: 加载音频数据（如果存在）
        audio_data = None
        if "audio" in f:
            audio_data = f["audio"][...]
            print(f"Loaded audio data with shape: {audio_data.shape}")
        else:
            print("No audio data found in episode file")
        
        decoded_images = []
        rgb_ptr = 0
        for sz in rgb_sizes:
            rgb_bytes = rgb_data[rgb_ptr:rgb_ptr+sz].tobytes()
            rgb_ptr += sz
            rgb_img = cv2.imdecode(np.frombuffer(rgb_bytes, np.uint8), cv2.IMREAD_COLOR)
            decoded_images.append(rgb_img)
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
        task_instruction = "Pick up the bottle and place it in the designated boxes according to the sound."

    os.makedirs(out_dir, exist_ok=True)

    client = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.resetSimulation()
    p.setGravity(0, 0, -9.8)
    p.loadURDF("plane.urdf")
    robot_id = p.loadURDF(urdf_path, useFixedBase=True, flags=p.URDF_USE_INERTIA_FROM_FILE)

    num_joints = p.getNumJoints(robot_id)
    name_to_index = {}
    for i in range(num_joints):
        info = p.getJointInfo(robot_id, i)
        jname = info[1].decode('utf-8') if isinstance(info[1], (bytes, bytearray)) else str(info[1])
        name_to_index[jname] = i

    joint_names = ['left_arm_joint1', 'left_arm_joint2', 'left_arm_joint3', 'left_arm_joint4', 'left_arm_joint5', 'left_arm_joint6', 'left_arm_joint7']
    arm_target_joints = [name_to_index[name] for name in joint_names if name in name_to_index]
    finger_idx = name_to_index.get("left_arm_finger_joint1", None)

    view_eye = [1.5, 0.0, 1.0]
    view_target = [0.0, 0.0, 1.2]
    view_up = [0.0, 0.0, 1.0]
    view_matrix = p.computeViewMatrix(view_eye, view_target, view_up)
    proj_matrix = p.computeProjectionMatrixFOV(fov=60.0, aspect=float(width)/height, nearVal=0.01, farVal=100.0)
    
    # MODIFICATION: Rework the main loop to handle chunked action execution and composite rendering.
    predicted_actions = []
    step_idx = 0
    while step_idx < len(images):
        # Get the current state (image and proprio) for inference
        image_tensor = images[step_idx].to(DEVICE)
        image_pil = Image.fromarray(np.transpose(image_tensor.cpu().numpy().astype(np.uint8), (1, 2, 0)))
        proprio_tensor = torch.from_numpy(proprio[step_idx][:8]).to(DEVICE).float()
        if proprio_tensor.dim() == 1:
            proprio_tensor = proprio_tensor.unsqueeze(0)

        # MODIFIED: 准备音频数据（如果有）并使用优化的保存方法
        audio_np = None
        if audio_data is not None and step_idx < len(audio_data):
            audio_np = audio_data[step_idx]
            
            # MODIFIED: 使用优化的音频保存方法，只保存wav格式
            try:
                # MODIFIED: 使用soundfile保存wav文件，更稳健的音频处理
                audio_wav_path = os.path.join(audio_out_dir, f"audio_frame_{step_idx:04d}.wav")
                
                # 确保音频数据格式正确
                audio_to_save = audio_np.copy()
                
                # 检查数据类型并标准化到float32
                if audio_to_save.dtype != np.float32:
                    if audio_to_save.dtype in [np.int16, np.int32]:
                        # 整数类型，需要归一化到[-1, 1]
                        if audio_to_save.dtype == np.int16:
                            audio_to_save = audio_to_save.astype(np.float32) / 32767.0
                        elif audio_to_save.dtype == np.int32:
                            audio_to_save = audio_to_save.astype(np.float32) / 2147483647.0
                    else:
                        # 其他类型直接转换
                        audio_to_save = audio_to_save.astype(np.float32)
                
                # 确保数值范围在[-1, 1]内
                if np.max(np.abs(audio_to_save)) > 1.0:
                    audio_to_save = audio_to_save / np.max(np.abs(audio_to_save))
                
                # 处理多维音频数据
                if audio_to_save.ndim > 1:
                    # 如果是多通道，选择第一个通道或平均
                    if audio_to_save.shape[0] < audio_to_save.shape[1]:
                        # (channels, samples) format
                        audio_to_save = audio_to_save[0] if audio_to_save.shape[0] == 1 else np.mean(audio_to_save, axis=0)
                    else:
                        # (samples, channels) format
                        audio_to_save = audio_to_save[:, 0] if audio_to_save.shape[1] == 1 else np.mean(audio_to_save, axis=1)
                
                # 确保是1D数组
                audio_to_save = audio_to_save.flatten()
                
                # 使用soundfile保存，它比scipy.io.wavfile更稳健
                sf.write(audio_wav_path, audio_to_save, 16000, subtype='PCM_16')
                
                print(f"Successfully saved audio for frame {step_idx}: "
                           f"shape={audio_to_save.shape}, dtype={audio_to_save.dtype}, "
                           f"range=[{np.min(audio_to_save):.3f}, {np.max(audio_to_save):.3f}]")
                           
            except Exception as e:
                logger.error(f"Failed to save audio for frame {step_idx}: {e}")
                import traceback
                traceback.print_exc()

        # Perform one inference step to get a chunk of future actions
        print(f"\n--- Running inference for step {step_idx} ---")
        inference_idx = step_idx
        # MODIFIED: 传递音频数据，图像会在内部叠加音频波形（如果启用）
        predicted_action_chunk = inference.step(
            image_pil, 
            task_instruction, 
            proprio_tensor, 
            audio=audio_np
        )
        
        # This is the single frame used for the inference of the entire following chunk
        # NEW: 如果启用了音频叠加，创建叠加后的推理帧用于显示
        if inference.enable_audio_overlay and audio_np is not None:
            inference_frame_pil = overlay_audio_waveform(
                image_pil=image_pil.copy(),
                audio_data=audio_np,
                **audio_overlay_config
            )
        else:
            inference_frame_pil = image_pil.copy()

        # Execute the first `ACTION_EXEC_HORIZON` actions from the chunk
        print(f"--- Executing next {ACTION_EXEC_HORIZON} actions from chunk ---")
        
        # Determine how many steps to actually run in this chunk to avoid going out of bounds
        num_steps_to_execute = min(ACTION_EXEC_HORIZON, len(images) - step_idx)

        # Get the ground truth qpos for the entire chunk to be plotted
        gt_qpos_for_chunk = proprio[step_idx : step_idx + predicted_action_chunk.shape[0], :8]

        for i in range(num_steps_to_execute):
            current_sim_step = step_idx + i
            action_to_execute = predicted_action_chunk[i]
            predicted_actions.append(action_to_execute)

            # Apply action to the simulated robot
            for jid, val in zip(arm_target_joints, action_to_execute[:7]):
                p.resetJointState(robot_id, jid, float(val))

            if finger_idx is not None and len(action_to_execute) >= 8:
                grip_cmd = float(action_to_execute[7])
                if grip_cmd > 0.2:
                    p.resetJointState(robot_id, finger_idx, 0.0) # Open
                elif grip_cmd < -0.2:
                    p.resetJointState(robot_id, finger_idx, 0.05) # Close

            # Step simulation and render
            for _ in range(10): # step simulation for smoother movement
                p.stepSimulation()

            img = p.getCameraImage(width=width, height=height, viewMatrix=view_matrix, projectionMatrix=proj_matrix, renderer=p.ER_TINY_RENDERER)
            rgba = np.reshape(np.array(img[2], dtype=np.uint8), (height, width, 4))
            rgb = rgba[:, :, :3]
            sim_frame_pil = Image.fromarray(rgb)
            
            # Draw annotations on the simulation frame
            try:
                if sim_frame_pil.mode != "RGBA":
                    sim_frame_pil = sim_frame_pil.convert("RGBA")
                try:
                    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
                except Exception:
                    font = ImageFont.load_default()
                
                info_text = f"Infer Step: {inference_idx} | Executing Action: {i}"
                overlay = Image.new("RGBA", sim_frame_pil.size, (0, 0, 0, 0))
                draw_overlay = ImageDraw.Draw(overlay)
                bbox = draw_overlay.textbbox((0, 0), info_text, font=font)
                tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
                rect = (5, 5, 5 + tw + 10, 5 + th + 10)
                draw_overlay.rectangle(rect, fill=(0, 0, 0, 180))
                draw_overlay.text((10, 10), info_text, font=font, fill=(255, 255, 255, 255))
                sim_frame_pil = Image.alpha_composite(sim_frame_pil, overlay).convert("RGB")
            except Exception as e:
                print(f"Warning: Failed to draw text on image: {e}")
                sim_frame_pil = sim_frame_pil.convert("RGB")
            
            # --- MODIFICATION: Create and save the 2x2 composite frame ---
            
            # 1. Get the ground truth frame for the current sim step
            gt_frame_tensor = images[current_sim_step]
            gt_frame_pil = Image.fromarray(np.transpose(gt_frame_tensor.cpu().numpy().astype(np.uint8), (1, 2, 0)))

            # 2. Create the plot image
            plot_pil = create_action_plot(
                predicted_chunk=predicted_action_chunk,
                gt_qpos_chunk=gt_qpos_for_chunk,
                action_exec_horizon=ACTION_EXEC_HORIZON,
                current_step_in_chunk=i,
                target_size=(width // 2, height // 2)  # 按象限分辨率直接渲染，提高清晰度并避免拉伸
            )

            # 3. Combine all four frames into a single image
            final_frame = combine_frames(
                inference_img=inference_frame_pil,
                gt_img=gt_frame_pil,
                sim_img=sim_frame_pil,
                plot_img=plot_pil,
                size=(width, height)
            )

            # 4. Save the combined frame
            frame_path = os.path.join(out_dir, f"frame_{current_sim_step:04d}.png")
            print(f"Saving frame {frame_path}")
            final_frame.save(frame_path)
            
        # Move the index to the next state that requires inference
        step_idx += num_steps_to_execute

    p.disconnect()

    predicted_actions_array = np.array(predicted_actions)
    np.save(os.path.join(out_dir, "predicted_actions.npy"), predicted_actions_array)

    mp4_path = os.path.join(out_dir, "inference_episode.mp4")
    ffmpeg_cmd = ["ffmpeg", "-y", "-framerate", str(fps), "-i", os.path.join(out_dir, "frame_%04d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p", mp4_path]
    try:
        subprocess.run(ffmpeg_cmd, check=True)
        print(f"Video saved to: {mp4_path}")
    except FileNotFoundError:
        print("Warning: ffmpeg not found. Install ffmpeg to create MP4 video. Frames are saved in PNG format in:", out_dir)
    except subprocess.CalledProcessError as e:
        print(f"Error creating video: {e}. Frames are saved in PNG format in: {out_dir}")

    print("\nInference and rendering completed!")
    print(f"Audio files saved to: {audio_out_dir}")
    # if inference.enable_audio_overlay:
    #     print(f"Audio overlay debug images saved to: {audio_overlay_config['debug_dir']}")