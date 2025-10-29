import numpy as np
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "3"
import torch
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
from pathlib import Path
from prismatic.vla.action_tokenizer import ActionTokenizer
from transformers import AutoProcessor
from dataclasses import dataclass
from typing import Callable, Dict, Sequence, Tuple, Any
from transformers import AutoModelForVision2Seq, AutoProcessor
from transformers import AutoConfig, AutoImageProcessor
from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor

logger = logging.getLogger(__name__)
# Example
language_tasks = [
    'Put the screwdriver in the cabinet and close the cabinet',
]

class HDF5Dataset(torch.utils.data.Dataset):
    
    def __init__(self, episode_ids, 
                dataset_dir, 
                camera_names, 
                norm_stats, 
                window_size = 16,
                min_window_size = 16,
                max_window_size = 16,
                image_transform = None,
                other_config=()) -> None:
        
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
        self.image_transform = image_transform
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
                # task_instruction = "Pick up the bottle and place it on the right."
                # instructions.append(task_instruction)
                task_instruction = root['task_instruction'][()].decode('utf-8')
                instructions.append(task_instruction)
                # 2. 修改图像处理方式
                # 解码 RGB 图像
                rgb_ptr = 0
                decoded_images = []
                for i in range(len(rgb_sizes)):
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
        audios = [torch.tensor(i, dtype=torch.float32) for i in audios]
        return image_dict, qpos, actions, instructions, episode_len, audios


    def __getitem__(self, clip_index):

        extra_frame_num = random.randint(0, 1)
        window_size = self.window_size + extra_frame_num
        
        episode_len = self.episode_len[clip_index]

        image_index = np.random.choice(episode_len - window_size)
        actions_chunking = torch.zeros((self.chunk_size, self.action[clip_index].shape[-1]))
        is_not_padding = torch.zeros((self.chunk_size,))
        
        actions_chunking[:min(episode_len-image_index, self.chunk_size)] = self.action[clip_index][image_index:image_index+min(episode_len-image_index, self.chunk_size)]
        # actions_chunking[:min(episode_len-image_index, self.chunk_size)] = self.action[clip_index, image_index:image_index+min(episode_len-image_index, self.chunk_size)]
        qpos_chunking = self.qpos[clip_index][image_index]

        audio_chunking = self.audio[clip_index][image_index]

        # cam_name = "0"
        cam_name = "cam_high_rgb"
        image_chunking = self.image_dict[cam_name][clip_index][image_index:image_index + window_size]
        image_vla = Image.fromarray(np.transpose(image_chunking[extra_frame_num].cpu().numpy().astype(np.uint8), (1, 2, 0)))
        image_vla = self.color_aug(image_vla)
        goal_image = Image.fromarray(np.transpose(image_chunking[-1].cpu().numpy().astype(np.uint8), (1, 2, 0)))
        pixel_values = self.image_transform(image_vla)
        
        initial_pixel_values = self.image_transform_lam(self.resize_img(image_vla))
        target_pixel_values = self.image_transform_lam(self.resize_img(goal_image))
        
        initial_pixel_values_hist, target_pixel_values_hist = None, None
        if extra_frame_num > 0:
            hist_frame_prev = Image.fromarray(np.transpose(image_chunking[0].cpu().numpy().astype(np.uint8), (1, 2, 0)))
            hist_frame_goal = Image.fromarray(np.transpose(image_chunking[self.min_window_size].cpu().numpy().astype(np.uint8), (1, 2, 0)))
            initial_pixel_values_hist = self.image_transform_lam(self.resize_img(hist_frame_prev))
            target_pixel_values_hist = self.image_transform_lam(self.resize_img(hist_frame_goal))
        
        is_not_padding[:min(episode_len-image_index, self.chunk_size)] = 1
        
        # normalize actions and change dtype to float
        qpos_tensor = qpos_chunking.float()
        action_tensor = actions_chunking.float()
        action_tensor = (action_tensor - self.norm_stats["action_mean"]) / self.norm_stats["action_std"]
        qpos_tensor = (qpos_tensor - self.norm_stats["qpos_mean"]) / self.norm_stats["qpos_std"]
        task_embed = self.tasks_embedding[clip_index]
        audio_tensor = audio_chunking.float()
        
        dataset_name = 'agilex'
        
        return dict(pixel_values=pixel_values, initial_pixel_values=initial_pixel_values, target_pixel_values=target_pixel_values, 
                    initial_pixel_values_hist=initial_pixel_values_hist, target_pixel_values_hist=target_pixel_values_hist,
                    dataset_name=dataset_name, actions=action_tensor, lang=task_embed, proprio=qpos_tensor, audio=audio_tensor)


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
        for instance in instances:
            if instance["initial_pixel_values_hist"] is not None:
                initial_pixel_values_hist.append(instance["initial_pixel_values_hist"])
                target_pixel_values_hist.append(instance["target_pixel_values_hist"])
                with_hist.append(torch.tensor(True))
            else:
                with_hist.append(torch.tensor(False))     



        pixel_values = [instance["pixel_values"] for instance in instances]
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
        audio = torch.stack(audio, dim=0)

        instructions = [instance["lang"] for instance in instances]


        # [Contract] For VLA Training =>> No "Unimodal" Data!
        assert all([pv is not None for pv in pixel_values]), "Invalid VLA Example with `pixel_values = None`!"

        # Stack all `pixel_values` --> depending on type is torch.Tensor or Dict[str, torch.Tensor]
        pixel_values = torch.stack(pixel_values)
        initial_pixel_values = torch.stack(initial_pixel_values)
        target_pixel_values = torch.stack(target_pixel_values)
        initial_pixel_values_hist = torch.stack(initial_pixel_values_hist) if len(initial_pixel_values_hist) > 0 else []
        target_pixel_values_hist = torch.stack(target_pixel_values_hist) if len(target_pixel_values_hist) > 0 else []
        with_hist = torch.stack(with_hist)

        output = dict(
            pixel_values=pixel_values,
            initial_pixel_values=initial_pixel_values,
            target_pixel_values=target_pixel_values,
            initial_pixel_values_hist=initial_pixel_values_hist,
            target_pixel_values_hist=target_pixel_values_hist,
            instructions=instructions,
            with_hist=with_hist,
            actions=actions,
            proprio=proprio,
            audios=audios,
        )
        if dataset_names is not None:
            output["dataset_names"] = dataset_names
        return output


def load_data_univla(dataset_paths, camera_names, batch_size_train, action_tokenizer, processor, window_size,     
        min_window_size, max_window_size, image_transform, other_info=()):

    num_episodes = len(dataset_paths)
    shuffled_indices = np.random.permutation(num_episodes)
    train_indices = shuffled_indices

    # obtain normalization stats for qpos and action
    norm_stats = get_norm_stats(dataset_paths, other_info)

    train_dataset = HDF5Dataset(train_indices, dataset_paths, camera_names, norm_stats,
        window_size = window_size,
        min_window_size = min_window_size,
        max_window_size = max_window_size,
        image_transform = image_transform,
    )

    collator = PaddedCollatorForActionPrediction(
        processor.tokenizer.model_max_length, processor.tokenizer.pad_token_id, padding_side="right"
    )
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size_train, shuffle=True, pin_memory=False, num_workers=8, prefetch_factor=2, collate_fn=collator,)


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

def get_norm_stats(dataset_paths, other_config=()):
    all_qpos_data = []
    all_action_data = []
    for dataset_path in dataset_paths:
        #dataset_path = os.path.join(dataset_dir, f'episode_{episode_idx}.hdf5')
        with h5py.File(dataset_path, 'r') as root:
            qpos = root["proprio"][()]
            if 'qvel' in other_config:
                qvel = root['/observations/qvel'][()]
            action = np.zeros_like(qpos)
            action[:-1] = qpos[1:]  # 前 n-1 帧的 action 是下一帧的 qpos
            action[-1] = qpos[-1]   # 最后一帧的 action 与 qpos 相同
        all_qpos_data.append(torch.from_numpy(qpos))
        all_action_data.append(torch.from_numpy(action))

    all_qpos_data = torch.cat(all_qpos_data, dim=0)
    all_action_data = torch.cat(all_action_data, dim=0)
    # all_action_data = all_action_data

    # normalize action data
    action_mean = all_action_data.mean(dim=0, keepdim=True)
    action_std = all_action_data.std(dim=0, keepdim=True)
    action_std = torch.clip(action_std, 1e-2, np.inf) # clipping

    # normalize qpos data
    qpos_mean = all_qpos_data.mean(dim=0, keepdim=True)
    qpos_std = all_qpos_data.std(dim=0, keepdim=True)
    qpos_std = torch.clip(qpos_std, 1e-2, np.inf) # clipping
    
    # Min-max norm action datra
    action_max = all_action_data.max(dim=0, keepdim=True)[0][0]   # torch.Size([58200, 7])
    action_min = all_action_data.min(dim=0, keepdim=True)[0][0]

    # print(action_max.shape, action_min)


    stats = {"action_mean": action_mean.numpy().squeeze(), "action_std": action_std.numpy().squeeze(),
             "qpos_mean": qpos_mean.numpy().squeeze(), "qpos_std": qpos_std.numpy().squeeze(),
             "example_qpos": qpos, "action_max":action_max, "action_min":action_min}

    print(stats)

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


class FinetuneConfig:
    # data_root_dir: Path = Path('/RL/IRMV_FRANKA_ACT3D/logs/collected_data_0715_all_output')     # Path to Open-X dataset directory
    data_root_dir: Path = Path('example_episode')     # Path to Open-X dataset directory
    camera_names: str = "cam_high_rgb"
    batch_size: int = 4
    window_size: int = 12
    vla_path: str = "qwbu/univla-7b-224-sft-simpler-bridge"            # Path to your local UniVLA path


if __name__ == "__main__":
    cfg = FinetuneConfig()

    AutoConfig.register("openvla", OpenVLAConfig)
    AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor)
    AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
    AutoModelForVision2Seq.register(OpenVLAConfig, OpenVLAForActionPrediction)

    processor = AutoProcessor.from_pretrained(cfg.vla_path, trust_remote_code=True)
    action_tokenizer = ActionTokenizer(processor.tokenizer)

    dataset_paths = find_all_hdf5(cfg.data_root_dir)
    dataloader, stats = load_data_univla(
        dataset_paths, [cfg.camera_names], cfg.batch_size, action_tokenizer, processor,
        window_size=cfg.window_size , min_window_size=cfg.window_size,
        max_window_size=cfg.window_size , image_transform = processor.image_processor.apply_transform)
    
    for i, batch in enumerate(dataloader):
        print(i)

        # 打印一帧action和qpos
        action = batch['actions'][0][0].cpu().detach().numpy()
        qpos = batch['proprio'][0].cpu().detach().numpy()  # [B, T, qpos_dim]

        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                print(f"{k}: {v.shape}, {v.dtype}")
            else:
                print(f"{k}: {type(v)}")
        if i == 2:
            break