import numpy as np
import torch
import os
import glob
import h5py
from torch.utils.data import DataLoader
import torch.nn.functional as F
from torchvision import transforms
import fnmatch
import subprocess
import pickle
import re
from datetime import datetime
import cv2
import logging
from PIL import Image
from einops import rearrange, repeat
from transformers import CLIPTextModel, CLIPTokenizer
import torchvision
import random
from dataclasses import dataclass
from typing import Callable, Dict, Sequence, Tuple, Any
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import matplotlib.pyplot as plt
from io import BytesIO

from pathlib import Path
from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

logger = logging.getLogger(__name__)
# Example
language_tasks = [
    'Put the screwdriver in the cabinet and close the cabinet',
]

def overlay_audio_waveform(image_pil, audio_data, overlay_width=80, overlay_height=40, 
                          sample_rate=16000, debug_dir=None, clip_index=None, image_index=None):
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
    if debug_dir is not None and clip_index is not None and image_index is not None:
        os.makedirs(debug_dir, exist_ok=True)
        debug_path = os.path.join(debug_dir, f"frame_clip{clip_index}_img{image_index}.png")
        result_image.save(debug_path)
    
    return result_image

class HDF5Dataset(torch.utils.data.Dataset):
    
    def __init__(self, episode_ids, 
                dataset_dir, 
                camera_names, 
                norm_stats, 
                window_size = 16,
                min_window_size = 16,
                max_window_size = 16,
                processor = None,
                other_config=(),
                enable_downsampling=False,
                original_fps=15,
                target_fps=15,
                frame_sampling_weights=None,
                enable_audio_overlay=False) -> None:
        
        super(HDF5Dataset).__init__()
        self.episode_ids = episode_ids
        self.dataset_dir = dataset_dir
        self.camera_names = camera_names
        self.norm_stats = norm_stats
        self.is_sim = None
        self.other_config = other_config
        self.chunk_size = window_size
        self.window_size = window_size
        self.min_window_size = min_window_size
        self.max_window_size = max_window_size
        self.resize_img = torchvision.transforms.Resize((224, 224))
        self.image_transform_lam = torchvision.transforms.ToTensor()
        self.processor = processor
        
        # 下采样参数
        self.enable_downsampling = enable_downsampling
        self.original_fps = original_fps
        self.target_fps = target_fps
        self.downsample_factor = int(original_fps / target_fps) if enable_downsampling else 1
        
        # 音频可视化叠加开关
        self.enable_audio_overlay = enable_audio_overlay
        
        # 帧采样权重配置 - 默认配置：前30%权重30%，中间30%权重30%，后40%权重40%
        if frame_sampling_weights is None:
            frame_sampling_weights = [
                {"range": (0.0, 0.3), "weight": 0.3},
                {"range": (0.3, 0.6), "weight": 0.3},
                {"range": (0.6, 1.0), "weight": 0.4}
            ]
        self.frame_sampling_weights = frame_sampling_weights
        self._validate_sampling_weights()
        
        print(f"Downsampling: {'Enabled' if enable_downsampling else 'Disabled'}")
        if enable_downsampling:
            print(f"Original FPS: {original_fps}, Target FPS: {target_fps}, Downsample factor: {self.downsample_factor}")
        print(f"Frame sampling weights: {self.frame_sampling_weights}")
        print(f"Audio overlay: {'Enabled' if enable_audio_overlay else 'Disabled'}")
        
        self.image_dict, self.qpos, self.action, self.tasks_embedding, self.episode_len, self.audio = self.load_all_episodes(dataset_dir)
        self.color_aug = torchvision.transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05)

    def _validate_sampling_weights(self):
        """验证采样权重配置的有效性"""
        if not self.frame_sampling_weights:
            raise ValueError("frame_sampling_weights cannot be empty")
        
        # 检查权重总和是否为1.0
        total_weight = sum(config["weight"] for config in self.frame_sampling_weights)
        if not np.isclose(total_weight, 1.0, atol=1e-6):
            raise ValueError(f"Sampling weights must sum to 1.0, got {total_weight}")
        
        # 检查范围是否覆盖[0.0, 1.0]且无重叠
        ranges = [config["range"] for config in self.frame_sampling_weights]
        ranges.sort(key=lambda x: x[0])
        
        if ranges[0][0] != 0.0 or ranges[-1][1] != 1.0:
            raise ValueError("Sampling ranges must cover the full range [0.0, 1.0]")
        
        for i in range(len(ranges) - 1):
            if ranges[i][1] != ranges[i + 1][0]:
                raise ValueError(f"Sampling ranges must be continuous, gap found between {ranges[i]} and {ranges[i+1]}")

    def _sample_frame_by_weight(self, episode_length):
        """根据权重配置采样帧索引"""
        # 随机选择一个权重区间
        weights = [config["weight"] for config in self.frame_sampling_weights]
        chosen_idx = np.random.choice(len(self.frame_sampling_weights), p=weights)
        chosen_config = self.frame_sampling_weights[chosen_idx]
        
        # 在选中的区间内均匀采样
        start_ratio, end_ratio = chosen_config["range"]
        start_frame = int(episode_length * start_ratio)
        end_frame = int(episode_length * end_ratio)
        end_frame = max(start_frame + 1, min(end_frame, episode_length))
        
        return np.random.randint(start_frame, end_frame)

    def __len__(self):
        return len(self.action)

    def load_all_episodes(self, dataset_paths):
        image_dict = dict()
        for cam_name in self.camera_names:
            image_dict[cam_name] = []
        audios = []
        qpos = []
        actions = []
        instructions = []
        episode_len = []
        for dataset_path in dataset_paths:
            print(f"processing {dataset_path}")

            with h5py.File(dataset_path, 'r') as root:
                # 获取 RGB 数据
                rgb_sizes = root["rgb_sizes"][:]
                rgb_data = root["rgb_data"][:]

                assert 'audio' in root
                audio = root['audio'][...]
                audios.append(audio)

                # 获取 qpos 数据
                qpos_data = np.array(root["proprio"])
                
                # 应用下采样
                if self.enable_downsampling and self.downsample_factor > 1:
                    qpos_data = qpos_data[::self.downsample_factor]
                    rgb_sizes = rgb_sizes[::self.downsample_factor]
                    print(f"Downsampled from {len(root['proprio'])} to {len(qpos_data)} frames")
                
                episode_length = qpos_data.shape[0]
                episode_len.append(episode_length)
                
                # 1. 修改 action 为 qpos 的下一帧
                # action 是 qpos 的下一帧，最后一帧的 action 与 qpos 相同
                action_data = np.zeros_like(qpos_data)
                action_data[:-1] = qpos_data[1:]  # 前 n-1 帧的 action 是下一帧的 qpos
                action_data[-1] = qpos_data[-1]   # 最后一帧的 action 与 qpos 相同
                
                qpos.append(qpos_data)
                actions.append(action_data)
                
                file_name = dataset_path.split('/')[-1]
                
                # TODO: We store file names as task instructions, please adjust accordingly
                # task_instruction = file_name.split('+')[0].replace('_', ' ')
                task_instruction = root['task_instruction'][()].decode('utf-8')
                instructions.append(task_instruction)
                
                # 2. 修改图像处理方式
                # 解码 RGB 图像
                rgb_ptr = 0
                decoded_images = []
                rgb_data_full = root["rgb_data"][:]
                
                # 根据下采样后的rgb_sizes解码图像
                for i in range(len(rgb_sizes)):
                    if self.enable_downsampling and self.downsample_factor > 1:
                        # 计算原始索引
                        original_idx = i * self.downsample_factor
                        # 计算对应的rgb_data起始位置
                        rgb_start = sum(root["rgb_sizes"][:original_idx])
                        rgb_size = root["rgb_sizes"][original_idx]
                        rgb_bytes = rgb_data_full[rgb_start:rgb_start+rgb_size].tobytes()
                    else:
                        rgb_bytes = rgb_data[rgb_ptr:rgb_ptr+rgb_sizes[i]].tobytes()
                        rgb_ptr += rgb_sizes[i]
                    
                    rgb_img = cv2.imdecode(np.frombuffer(rgb_bytes, np.uint8), cv2.IMREAD_COLOR)
                    decoded_images.append(rgb_img)
                
                # 处理每个相机的图像
                for cam_name in image_dict.keys():
                    image_one_cam = []
                    for i_img in range(len(decoded_images)):
                        raw_image = decoded_images[i_img]  # 已经是解码后的图像
                        # 转换颜色空间 (BGR -> RGB)
                        raw_image = cv2.cvtColor(raw_image, cv2.COLOR_BGR2RGB)
                        # 转换为 tensor 并调整尺寸
                        image_tensor = torch.from_numpy(raw_image).float()
                        resized_image = F.interpolate(image_tensor.permute(2, 0, 1).unsqueeze(0), 
                                                    size=(224, 224), mode='bilinear', align_corners=False)
                        image_one_cam.append(resized_image[0])
                    image_dict[cam_name].append(torch.stack(image_one_cam, dim=0))

        qpos = [torch.tensor(i, dtype=torch.float32) for i in qpos]
        actions = [torch.tensor(i, dtype=torch.float32) for i in actions]
        
        # 初始化每个episode的起始帧索引
        self.image_index = []
        for i, ep_len in enumerate(episode_len):
            start_frame = int(ep_len * self.frame_sampling_weights[0]["range"][0])
            self.image_index.append(start_frame)
        
        return image_dict, qpos, actions, instructions, episode_len, audios


    def __getitem__(self, clip_index):

        extra_frame_num = random.randint(0, 1)
        window_size = self.window_size + extra_frame_num
        
        episode_len = self.episode_len[clip_index]

        # 使用权重采样
        image_index = self._sample_frame_by_weight(episode_len)
        
        actions_chunking = torch.zeros((self.chunk_size, self.action[clip_index].shape[-1]))
        is_not_padding = torch.zeros((self.chunk_size,))
        
        actions_chunking[:min(episode_len-image_index, self.chunk_size)] = self.action[clip_index][image_index:image_index+min(episode_len-image_index, self.chunk_size)]
        
        # 如果action不足,用最后一帧的action填充
        valid_action_len = min(episode_len-image_index, self.chunk_size)
        if valid_action_len < self.chunk_size:
            last_action = self.action[clip_index][-1]
            actions_chunking[valid_action_len:] = last_action
        
        qpos_chunking = self.qpos[clip_index][image_index]

        audio_chunking = self.audio[clip_index][image_index]

        cam_name = "cam_high_rgb"
        # 获取实际可用的图像帧数
        available_frames = min(window_size, episode_len - image_index)
        image_chunking = self.image_dict[cam_name][clip_index][image_index:image_index + available_frames]
        
        image_vla = Image.fromarray(np.transpose(image_chunking[min(extra_frame_num, len(image_chunking)-1)].cpu().numpy().astype(np.uint8), (1, 2, 0)))
        image_vla = self.color_aug(image_vla)
        
        # goal_image使用最后一帧
        goal_image = Image.fromarray(np.transpose(image_chunking[-1].cpu().numpy().astype(np.uint8), (1, 2, 0)))
        
        initial_pixel_values = self.image_transform_lam(self.resize_img(image_vla))
        target_pixel_values = self.image_transform_lam(self.resize_img(goal_image))
        
        initial_pixel_values_hist, target_pixel_values_hist = None, None
        if extra_frame_num > 0 and len(image_chunking) > 1:
            hist_frame_prev = Image.fromarray(np.transpose(image_chunking[0].cpu().numpy().astype(np.uint8), (1, 2, 0)))
            idx_goal = min(self.min_window_size - 1, image_chunking.shape[0] - 1)
            hist_frame_goal = Image.fromarray(np.transpose(image_chunking[idx_goal].cpu().numpy().astype(np.uint8), (1, 2, 0)))
            initial_pixel_values_hist = self.image_transform_lam(self.resize_img(hist_frame_prev))
            target_pixel_values_hist = self.image_transform_lam(self.resize_img(hist_frame_goal))
        
        is_not_padding[:min(episode_len-image_index, self.chunk_size)] = 1
        
        # normalize actions and change dtype to float
        qpos_tensor = qpos_chunking.float()
        action_tensor = actions_chunking.float()
        action_tensor = (action_tensor - self.norm_stats["action_mean"]) / self.norm_stats["action_std"]
        qpos_tensor = (qpos_tensor - self.norm_stats["qpos_mean"]) / self.norm_stats["qpos_std"]
        action_tensor = action_tensor.float()
        qpos_tensor = qpos_tensor.float()
        
        task_embed = self.tasks_embedding[clip_index]

        dataset_name = 'agilex'

        # 根据enable_audio_overlay参数决定是否叠加音频波形
        if self.enable_audio_overlay:
            raw_image_vla = overlay_audio_waveform(
                image_pil=image_vla,
                audio_data=audio_chunking,
                overlay_width=80,
                overlay_height=40,
                sample_rate=16000,
                debug_dir=None,  # 不保存调试图像
                clip_index=clip_index,
                image_index=image_index
            )
        else:
            raw_image_vla = image_vla

        return dict(raw_image_vla=raw_image_vla, initial_pixel_values=initial_pixel_values, target_pixel_values=target_pixel_values, 
                    initial_pixel_values_hist=initial_pixel_values_hist, target_pixel_values_hist=target_pixel_values_hist,
                    dataset_name=dataset_name, actions=action_tensor, lang=task_embed, proprio=qpos_tensor, audio=audio_chunking)


# 顺序读取所有batch
class HDF5Dataset_allbatch(torch.utils.data.Dataset):
    
    def __init__(self, episode_ids, 
                dataset_dir, 
                camera_names, 
                norm_stats, 
                window_size = 16,
                min_window_size = 16,
                max_window_size = 16,
                processor = None,
                other_config=(),
                enable_downsampling=False,
                original_fps=15,
                target_fps=15,
                frame_sampling_weights=None,
                enable_audio_overlay=False) -> None:
        
        super(HDF5Dataset_allbatch).__init__()
        self.episode_ids = episode_ids
        self.dataset_dir = dataset_dir
        self.camera_names = camera_names
        self.norm_stats = norm_stats
        self.is_sim = None
        self.other_config = other_config
        self.chunk_size = window_size
        self.window_size = window_size
        self.min_window_size = min_window_size
        self.max_window_size = max_window_size
        self.resize_img = torchvision.transforms.Resize((224, 224))
        self.image_transform_lam = torchvision.transforms.ToTensor()
        self.processor = processor
        
        # 下采样参数
        self.enable_downsampling = enable_downsampling
        self.original_fps = original_fps
        self.target_fps = target_fps
        self.downsample_factor = int(original_fps / target_fps) if enable_downsampling else 1
        
        # 音频可视化叠加开关
        self.enable_audio_overlay = enable_audio_overlay
        
        # 帧采样权重配置 - 默认配置：前30%权重30%，中间30%权重30%，后40%权重40%
        if frame_sampling_weights is None:
            frame_sampling_weights = [
                {"range": (0.0, 0.3), "weight": 0.3},
                {"range": (0.3, 0.6), "weight": 0.3},
                {"range": (0.6, 1.0), "weight": 0.4}
            ]
        self.frame_sampling_weights = frame_sampling_weights
        
        print(f"Downsampling: {'Enabled' if enable_downsampling else 'Disabled'}")
        if enable_downsampling:
            print(f"Original FPS: {original_fps}, Target FPS: {target_fps}, Downsample factor: {self.downsample_factor}")
        print(f"AllBatch mode: Sequential frame sampling")
        print(f"Frame sampling range: {self.frame_sampling_weights[0]['range'][0]*100:.1f}% - {self.frame_sampling_weights[-1]['range'][1]*100:.1f}%")
        print(f"Audio overlay: {'Enabled' if enable_audio_overlay else 'Disabled'}")
        
        self.image_dict, self.qpos, self.action, self.tasks_embedding, self.episode_len, self.audio = self.load_all_episodes(dataset_dir)
        self.color_aug = torchvision.transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05)

    def __len__(self):
        return len(self.action)

    def load_all_episodes(self, dataset_paths):
        image_dict = dict()
        for cam_name in self.camera_names:
            image_dict[cam_name] = []
        audios = []
        qpos = []
        actions = []
        instructions = []
        episode_len = []
        for dataset_path in dataset_paths:
            print(f"processing {dataset_path}")

            with h5py.File(dataset_path, 'r') as root:
                # 获取 RGB 数据
                rgb_sizes = root["rgb_sizes"][:]
                rgb_data = root["rgb_data"][:]

                assert 'audio' in root
                audio = root['audio'][...]
                audios.append(audio)

                # 获取 qpos 数据
                qpos_data = np.array(root["proprio"])
                
                # 应用下采样
                if self.enable_downsampling and self.downsample_factor > 1:
                    qpos_data = qpos_data[::self.downsample_factor]
                    rgb_sizes = rgb_sizes[::self.downsample_factor]
                    print(f"Downsampled from {len(root['proprio'])} to {len(qpos_data)} frames")
                
                episode_length = qpos_data.shape[0]
                episode_len.append(episode_length)
                
                # 1. 修改 action 为 qpos 的下一帧
                # action 是 qpos 的下一帧，最后一帧的 action 与 qpos 相同
                action_data = np.zeros_like(qpos_data)
                action_data[:-1] = qpos_data[1:]  # 前 n-1 帧的 action 是下一帧的 qpos
                action_data[-1] = qpos_data[-1]   # 最后一帧的 action 与 qpos 相同
                
                qpos.append(qpos_data)
                actions.append(action_data)
                
                file_name = dataset_path.split('/')[-1]
                
                # TODO: We store file names as task instructions, please adjust accordingly
                # task_instruction = file_name.split('+')[0].replace('_', ' ')
                task_instruction = root['task_instruction'][()].decode('utf-8')
                instructions.append(task_instruction)
                
                # 2. 修改图像处理方式
                # 解码 RGB 图像
                rgb_ptr = 0
                decoded_images = []
                rgb_data_full = root["rgb_data"][:]
                
                # 根据下采样后的rgb_sizes解码图像
                for i in range(len(rgb_sizes)):
                    if self.enable_downsampling and self.downsample_factor > 1:
                        # 计算原始索引
                        original_idx = i * self.downsample_factor
                        # 计算对应的rgb_data起始位置
                        rgb_start = sum(root["rgb_sizes"][:original_idx])
                        rgb_size = root["rgb_sizes"][original_idx]
                        rgb_bytes = rgb_data_full[rgb_start:rgb_start+rgb_size].tobytes()
                    else:
                        rgb_bytes = rgb_data[rgb_ptr:rgb_ptr+rgb_sizes[i]].tobytes()
                        rgb_ptr += rgb_sizes[i]
                    
                    rgb_img = cv2.imdecode(np.frombuffer(rgb_bytes, np.uint8), cv2.IMREAD_COLOR)
                    decoded_images.append(rgb_img)
                
                # 处理每个相机的图像
                for cam_name in image_dict.keys():
                    image_one_cam = []
                    for i_img in range(len(decoded_images)):
                        raw_image = decoded_images[i_img]  # 已经是解码后的图像
                        # 转换颜色空间 (BGR -> RGB)
                        raw_image = cv2.cvtColor(raw_image, cv2.COLOR_BGR2RGB)
                        # 转换为 tensor 并调整尺寸
                        image_tensor = torch.from_numpy(raw_image).float()
                        resized_image = F.interpolate(image_tensor.permute(2, 0, 1).unsqueeze(0), 
                                                    size=(224, 224), mode='bilinear', align_corners=False)
                        image_one_cam.append(resized_image[0])
                    image_dict[cam_name].append(torch.stack(image_one_cam, dim=0))

        qpos = [torch.tensor(i, dtype=torch.float32) for i in qpos]
        actions = [torch.tensor(i, dtype=torch.float32) for i in actions]
        
        # 初始化每个episode的起始帧索引
        self.image_index = []
        for i, ep_len in enumerate(episode_len):
            start_frame = int(ep_len * self.frame_sampling_weights[0]["range"][0])
            self.image_index.append(start_frame)
        
        return image_dict, qpos, actions, instructions, episode_len, audios


    def __getitem__(self, clip_index):

        extra_frame_num = random.randint(0, 1)
        window_size = self.window_size + extra_frame_num
        
        episode_len = self.episode_len[clip_index]

        # 使用权重采样
        image_index = self._sample_frame_by_weight(episode_len)
        
        actions_chunking = torch.zeros((self.chunk_size, self.action[clip_index].shape[-1]))
        is_not_padding = torch.zeros((self.chunk_size,))
        
        actions_chunking[:min(episode_len-image_index, self.chunk_size)] = self.action[clip_index][image_index:image_index+min(episode_len-image_index, self.chunk_size)]
        
        # 如果action不足,用最后一帧的action填充
        valid_action_len = min(episode_len-image_index, self.chunk_size)
        if valid_action_len < self.chunk_size:
            last_action = self.action[clip_index][-1]
            actions_chunking[valid_action_len:] = last_action
        
        qpos_chunking = self.qpos[clip_index][image_index]

        audio_chunking = self.audio[clip_index][image_index]

        cam_name = "cam_high_rgb"
        # 获取实际可用的图像帧数
        available_frames = min(window_size, episode_len - image_index)
        image_chunking = self.image_dict[cam_name][clip_index][image_index:image_index + available_frames]
        
        image_vla = Image.fromarray(np.transpose(image_chunking[min(extra_frame_num, len(image_chunking)-1)].cpu().numpy().astype(np.uint8), (1, 2, 0)))
        image_vla = self.color_aug(image_vla)
        
        # goal_image使用最后一帧
        goal_image = Image.fromarray(np.transpose(image_chunking[-1].cpu().numpy().astype(np.uint8), (1, 2, 0)))
        
        initial_pixel_values = self.image_transform_lam(self.resize_img(image_vla))
        target_pixel_values = self.image_transform_lam(self.resize_img(goal_image))
        
        initial_pixel_values_hist, target_pixel_values_hist = None, None
        if extra_frame_num > 0 and len(image_chunking) > 1:
            hist_frame_prev = Image.fromarray(np.transpose(image_chunking[0].cpu().numpy().astype(np.uint8), (1, 2, 0)))
            idx_goal = min(self.min_window_size - 1, image_chunking.shape[0] - 1)
            hist_frame_goal = Image.fromarray(np.transpose(image_chunking[idx_goal].cpu().numpy().astype(np.uint8), (1, 2, 0)))
            initial_pixel_values_hist = self.image_transform_lam(self.resize_img(hist_frame_prev))
            target_pixel_values_hist = self.image_transform_lam(self.resize_img(hist_frame_goal))
        
        is_not_padding[:min(episode_len-image_index, self.chunk_size)] = 1
        
        # normalize actions and change dtype to float
        qpos_tensor = qpos_chunking.float()
        action_tensor = actions_chunking.float()
        action_tensor = (action_tensor - self.norm_stats["action_mean"]) / self.norm_stats["action_std"]
        qpos_tensor = (qpos_tensor - self.norm_stats["qpos_mean"]) / self.norm_stats["qpos_std"]
        action_tensor = action_tensor.float()
        qpos_tensor = qpos_tensor.float()
        
        task_embed = self.tasks_embedding[clip_index]

        dataset_name = 'agilex'

        # 根据enable_audio_overlay参数决定是否叠加音频波形
        if self.enable_audio_overlay:
            raw_image_vla = overlay_audio_waveform(
                image_pil=image_vla,
                audio_data=audio_chunking,
                overlay_width=80,
                overlay_height=40,
                sample_rate=16000,
                debug_dir=None,  # 不保存调试图像
                clip_index=clip_index,
                image_index=image_index
            )
        else:
            raw_image_vla = image_vla

        return dict(raw_image_vla=raw_image_vla, initial_pixel_values=initial_pixel_values, target_pixel_values=target_pixel_values, 
                    initial_pixel_values_hist=initial_pixel_values_hist, target_pixel_values_hist=target_pixel_values_hist,
                    dataset_name=dataset_name, actions=action_tensor, lang=task_embed, proprio=qpos_tensor, audio=audio_chunking)


@dataclass
class PaddedCollatorForActionPrediction:
    model_max_length: int
    pad_token_id: int
    padding_side: str = "right"
    pixel_values_dtype: torch.dtype = torch.float32

    def __call__(self, instances: Sequence[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        
        initial_pixel_values = [instance["initial_pixel_values"] for instance in instances]
        target_pixel_values = [instance["target_pixel_values"] for instance in instances]

        initial_pixel_values_hist, target_pixel_values_hist = [], []
        with_hist = []
        images = []
        for instance in instances:
            if instance["initial_pixel_values_hist"] is not None:
                initial_pixel_values_hist.append(instance["initial_pixel_values_hist"])
                target_pixel_values_hist.append(instance["target_pixel_values_hist"])
                with_hist.append(torch.tensor(True))
            else:
                with_hist.append(torch.tensor(False))
            
            # 收集原始图像
            images.append(instance["raw_image_vla"])

        if "dataset_name" in instances[0]:
            dataset_names = [instance["dataset_name"] for instance in instances]
        else:
            dataset_names = None

        # For low-level policy training
        actions = [instance["actions"] for instance in instances]
        actions = torch.stack(actions, dim=0)

        proprio = [instance["proprio"] for instance in instances]
        proprio = torch.stack(proprio, dim=0)

        audio = [instance["audio"] for instance in instances]

        instructions = [instance["lang"] for instance in instances]

        # Stack all pixel values
        initial_pixel_values = torch.stack(initial_pixel_values)
        target_pixel_values = torch.stack(target_pixel_values)
        initial_pixel_values_hist = torch.stack(initial_pixel_values_hist) if len(initial_pixel_values_hist) > 0 else []
        target_pixel_values_hist = torch.stack(target_pixel_values_hist) if len(target_pixel_values_hist) > 0 else []
        with_hist = torch.stack(with_hist)

        output = dict(
            images=images,
            initial_pixel_values=initial_pixel_values,
            target_pixel_values=target_pixel_values,
            initial_pixel_values_hist=initial_pixel_values_hist,
            target_pixel_values_hist=target_pixel_values_hist,
            instructions=instructions,
            with_hist=with_hist,
            actions=actions,
            proprio=proprio,
            audio=audio,
        )
        if dataset_names is not None:
            output["dataset_names"] = dataset_names
        return output


def load_data_univla(dataset_paths, camera_names, batch_size, processor, window_size,     
        min_window_size, max_window_size, shuffle=True, train=True, other_info=(), cache_path=None,
        enable_downsampling=False, original_fps=15, target_fps=15,
        frame_sampling_weights=None, enable_audio_overlay=False, is_distributed=False):

    num_episodes = len(dataset_paths)
    shuffled_indices = np.random.permutation(num_episodes)
    train_indices = shuffled_indices

    # obtain normalization stats for qpos and action
    if cache_path is not None and os.path.exists(cache_path):
        assert os.path.exists(cache_path), f"Norm stats cache path {cache_path} does not exist!"
        norm_stats = get_norm_stats(dataset_paths, other_info, cache_path=cache_path, force_recompute=False,
                                  enable_downsampling=enable_downsampling, original_fps=original_fps, target_fps=target_fps)
    else:
        data_path = dataset_paths[0].rsplit('/', 1)[0]
        cache_suffix = f"_fps{target_fps}" if enable_downsampling else ""
        norm_stats = get_norm_stats(dataset_paths, other_info, 
                                  cache_path=data_path+f"/norm_stats{cache_suffix}.pkl", force_recompute=False,
                                  enable_downsampling=enable_downsampling, original_fps=original_fps, target_fps=target_fps)

    if train:
        train_dataset = HDF5Dataset(train_indices, dataset_paths, camera_names, norm_stats,
            window_size = window_size,
            min_window_size = min_window_size,
            max_window_size = max_window_size,
            processor = processor,
            enable_downsampling=enable_downsampling,
            original_fps=original_fps,
            target_fps=target_fps,
            frame_sampling_weights=frame_sampling_weights,
            enable_audio_overlay=enable_audio_overlay
        )
    else:
        train_dataset = HDF5Dataset_allbatch(train_indices, dataset_paths, camera_names, norm_stats,
            window_size = window_size,
            min_window_size = min_window_size,
            max_window_size = max_window_size,
            processor = processor,
            enable_downsampling=enable_downsampling,
            original_fps=original_fps,
            target_fps=target_fps,
            frame_sampling_weights=frame_sampling_weights,
            enable_audio_overlay=enable_audio_overlay
        )

    collator = PaddedCollatorForActionPrediction(
        processor.tokenizer.model_max_length, processor.tokenizer.pad_token_id, padding_side="right"
    )

    # 添加分布式采样器支持
    sampler = None
    if is_distributed and train:
        from torch.utils.data.distributed import DistributedSampler
        sampler = DistributedSampler(train_dataset, shuffle=shuffle)
        shuffle = False  # 当使用DistributedSampler时，禁用DataLoader的shuffle

    if train:
        train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle, 
                                    sampler=sampler, pin_memory=True, num_workers=8, 
                                    prefetch_factor=2, collate_fn=collator,)
    else:
        train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False, 
                                    sampler=sampler, pin_memory=True, num_workers=0, collate_fn=collator,)

    return train_dataloader, norm_stats


def find_all_hdf5(dataset_dir, skip_mirrored_data=True):
    hdf5_files = []
    for root, dirs, files in os.walk(dataset_dir):
        # 支持 .hdf5 和 .h5 后缀
        for filename in files:
            if not filename.endswith(('.hdf5', '.h5')):
                continue
            if 'features' in filename:
                continue
            if skip_mirrored_data and 'mirror' in filename:
                continue
            hdf5_files.append(os.path.join(root, filename))
    print(f'Found {len(hdf5_files)} hdf5/h5 files')
    return hdf5_files

def get_norm_stats(dataset_paths, other_config=(), cache_path=None, force_recompute=False,
                  enable_downsampling=False, original_fps=15, target_fps=15):
    """
    计算并返回归一化统计量。可选参数:
      - cache_path: 若提供且文件存在，将从该文件加载缓存（pickle 格式）
      - force_recompute: 为 True 时强制重新计算并覆盖缓存
      - enable_downsampling: 是否启用下采样
      - original_fps: 原始采样频率
      - target_fps: 目标采样频率
    """
    # 尝试从缓存加载
    if cache_path and os.path.exists(cache_path) and not force_recompute:
        with open(cache_path, 'rb') as f:
            stats = pickle.load(f)
        print(f"Loaded norm stats from cache: {cache_path}")
        return stats

    # 计算下采样因子
    downsample_factor = int(original_fps / target_fps) if enable_downsampling else 1
    
    print(f"Computing norm stats with downsampling: {'Enabled' if enable_downsampling else 'Disabled'}")
    if enable_downsampling:
        print(f"Original FPS: {original_fps}, Target FPS: {target_fps}, Downsample factor: {downsample_factor}")

    all_qpos_data = []
    all_action_data = []
    for dataset_path in dataset_paths:
        with h5py.File(dataset_path, 'r') as root:
            qpos = root["proprio"][()]
            if 'qvel' in other_config:
                qvel = root['/observations/qvel'][()]
            
            # 应用下采样
            if enable_downsampling and downsample_factor > 1:
                qpos = qpos[::downsample_factor]
                print(f"Downsampled qpos from {len(root['proprio'])} to {len(qpos)} frames for norm stats")
            
            action = np.zeros_like(qpos)
            action[:-1] = qpos[1:]  # 前 n-1 帧的 action 是下一帧的 qpos
            action[-1] = qpos[-1]   # 最后一帧的 action 与 qpos 相同
        all_qpos_data.append(torch.from_numpy(qpos))
        all_action_data.append(torch.from_numpy(action))

    all_qpos_data = torch.cat(all_qpos_data, dim=0)
    all_action_data = torch.cat(all_action_data, dim=0)

    # normalize action data
    action_mean = all_action_data.mean(dim=0, keepdim=True)
    action_std = all_action_data.std(dim=0, keepdim=True)
    action_std = torch.clip(action_std, 1e-2, np.inf) # clipping

    # normalize qpos data
    qpos_mean = all_qpos_data.mean(dim=0, keepdim=True)
    qpos_std = all_qpos_data.std(dim=0, keepdim=True)
    qpos_std = torch.clip(qpos_std, 1e-2, np.inf) # clipping
    
    # Min-max norm action datra
    action_max = all_action_data.max(dim=0, keepdim=True)[0][0]
    action_min = all_action_data.min(dim=0, keepdim=True)[0][0]

    stats = {
        "action_mean": action_mean.numpy().squeeze(),
        "action_std": action_std.numpy().squeeze(),
        "qpos_mean": qpos_mean.numpy().squeeze(),
        "qpos_std": qpos_std.numpy().squeeze(),
        "example_qpos": qpos,
        "action_max": action_max.numpy() if isinstance(action_max, torch.Tensor) else action_max,
        "action_min": action_min.numpy() if isinstance(action_min, torch.Tensor) else action_min,
        # 添加下采样信息到统计量中
        "downsampling_info": {
            "enable_downsampling": enable_downsampling,
            "original_fps": original_fps,
            "target_fps": target_fps,
            "downsample_factor": downsample_factor
        }
    }

    print(stats)

    # 保存到缓存（如果指定）
    if cache_path:
        with open(cache_path, 'wb') as f:
            pickle.dump(stats, f)
        print(f"Saved norm stats to cache: {cache_path}")

    return stats

def get_key_info(path):
    if '.pkl' not in path:
        path = os.path.join(path, f'key_info.pkl')
    with open(path, 'rb') as f:
        key_info = pickle.load(f)
    return key_info

def get_init_states(path_first_episode):
    if os.path.exists(path_first_episode):
        with h5py.File(path_first_episode, 'r') as root:
            qpos = root["proprio"][0]
            action = root["proprio"][1]  # action is next qpos
    else:
        # dir is info dir
        key_info_path = os.path.join(dir, f'key_info.pkl')
        with open(key_info_path, 'rb') as f:
            key_info = pickle.load(f)
            qpos = key_info['init_info']['init_joint']
            action = key_info['init_info']['init_action']
    return qpos, action

def denormalize_action(action_norm, norm_stats, clip=True):
    """
    将归一化后的 action 还原到原始尺度。
    参数：
      - action_norm: torch.Tensor 或 np.ndarray，形状为 (..., L)，L 为动作维度（支持 (L,), (N,L), (B,N,L) 等）
      - norm_stats: 从 get_norm_stats 返回的字典，需包含 "action_mean" 和 "action_std"，可选 "action_min"/"action_max" 用于截断
      - clip: 是否使用 action_min/action_max 做截断（若存在）
    返回：
      - 与输入类型相同的去归一化结果
    """
    import numpy as _np
    import torch as _torch

    # numpy 输入
    if isinstance(action_norm, _np.ndarray):
        mean = _np.asarray(norm_stats["action_mean"])
        std = _np.asarray(norm_stats["action_std"])
        denorm = action_norm * std + mean
        if clip and "action_min" in norm_stats and "action_max" in norm_stats:
            amin = _np.asarray(norm_stats["action_min"])
            amax = _np.asarray(norm_stats["action_max"])
            denorm = _np.clip(denorm, amin, amax)
        return denorm

    # torch 输入
    if isinstance(action_norm, _torch.Tensor):
        device = action_norm.device
        dtype = action_norm.dtype
        mean = _torch.as_tensor(norm_stats["action_mean"], dtype=dtype, device=device)
        std = _torch.as_tensor(norm_stats["action_std"], dtype=dtype, device=device)
        denorm = action_norm * std + mean  # broadcasting 到最后一维
        if clip and "action_min" in norm_stats and "action_max" in norm_stats:
            amin = _torch.as_tensor(norm_stats["action_min"], dtype=dtype, device=device)
            amax = _torch.as_tensor(norm_stats["action_max"], dtype=dtype, device=device)
            denorm = _torch.clamp(denorm, amin, amax)
        return denorm

    # 其它类型不支持
    raise TypeError("action_norm must be a numpy.ndarray or torch.Tensor")


class FinetuneConfig:
    # data_root_dir: Path = Path('/RL/IRMV_FRANKA_ACT3D/logs/collected_data_0715_all_output')     # Path to Open-X dataset directory
    data_root_dir: Path = Path('white_bottle_empty_filtered_cp/white_bottle_empty_filtered_cp')     # Path to Open-X dataset directory
    camera_names: str = "cam_high_rgb"
    batch_size: int = 4
    window_size: int = 32
    vla_path: str = "real_world_log/20251013_064643/20251013_064643/20251013_082344_step_1500"            # Path to your local UniVLA path


if __name__ == "__main__":
    cfg = FinetuneConfig()

    vla = Qwen2_5OmniForConditionalGeneration.from_pretrained(cfg.vla_path,
                                                              torch_dtype=torch.bfloat16,
                                                              quantization_config=None,
                                                              low_cpu_mem_usage=True,
                                                              trust_remote_code=True
                                                              )
    vla.disable_talker()

    processor = Qwen2_5OmniProcessor.from_pretrained(cfg.vla_path, trust_remote_code=True)

    dataset_paths = find_all_hdf5(cfg.data_root_dir)
    
    # 示例1: 使用自定义权重采样
    frame_sampling_weights = [
        {"range": (0.0, 0.3), "weight": 0.3},
        {"range": (0.3, 0.6), "weight": 0.3},
        {"range": (0.6, 1.0), "weight": 0.4}
    ]
    
    dataloader, stats = load_data_univla(
        dataset_paths, [cfg.camera_names], cfg.batch_size, processor,
        window_size=cfg.window_size, min_window_size=cfg.window_size,
        max_window_size=cfg.window_size,
        frame_sampling_weights=frame_sampling_weights,
        enable_audio_overlay=True  # 启用音频叠加
    )
    
    # 示例2: 使用默认权重配置
    # dataloader, stats = load_data_univla(
    #     dataset_paths, [cfg.camera_names], cfg.batch_size, processor,
    #     window_size=cfg.window_size, min_window_size=cfg.window_size,
    #     max_window_size=cfg.window_size,
    #     enable_audio_overlay=False  # 禁用音频叠加
    # )

    for i, batch in enumerate(dataloader):
        print(i)

        # 打印一帧action和qpos
        action = batch['actions'][0].cpu().detach().numpy()
        qpos = batch['proprio'][0].cpu().detach().numpy()

        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                print(f"{k}: {v.shape}, {v.dtype}")
            else:
                print(f"{k}: {type(v)}")
        if i == 2:
            break