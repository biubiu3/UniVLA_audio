import os
os.environ['HTTP_PROXY'] = 'http://192.168.6.0:17899'
os.environ['HTTPS_PROXY'] = 'http://192.168.6.0:17899'
os.environ['ALL_PROXY'] = 'socks5://192.168.6.0:17899'
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import gc
import datetime
import functools

import draccus
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torch.nn.utils.rnn import pad_sequence
import tqdm
import pickle
from ema_pytorch import EMA
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoModelForVision2Seq, AutoProcessor, BitsAndBytesConfig
from transformers import AutoConfig, AutoImageProcessor
from transformers.modeling_outputs import CausalLMOutputWithPast

from PIL import Image
import pybullet as p
import pybullet_data
import subprocess
import numpy as np

import wandb
from prismatic.models.backbones.llm.prompting import PurePromptBuilder, VicunaV15ChatPromptBuilder
from prismatic.vla.action_tokenizer import ActionTokenizer
from prismatic.vla.datasets.rlds.utils.data_utils import save_dataset_statistics
from prismatic.vla.datasets.real_world_dataset import find_all_hdf5, load_data_univla, denormalize_action


from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor

# Sane Defaults
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from prismatic.models.policy.transformer_utils import MAPBlock


class ActionDecoder(torch.nn.Module):
    def __init__(self, window_size = 12, hidden_dim = 512):
        super().__init__()
        self.attn_pool = MAPBlock(n_latents = 1, vis_dim = 4096, embed_dim = hidden_dim, n_heads = hidden_dim // 64)
        self.visual_pool = MAPBlock(n_latents = 1, vis_dim = 4096, embed_dim = hidden_dim, n_heads = hidden_dim // 64)
        self.proprio_proj = nn.Sequential(
                                nn.Linear(8, hidden_dim), 
                                nn.GELU(),
                                nn.Linear(hidden_dim, hidden_dim)
                            )

        self.proj = nn.Sequential(
                                nn.Linear(hidden_dim * 2, window_size * 8),     # 8-Dof Action Space
                                # nn.Tanh(),
                    )
        # default temporal size (number of recent predictions to ensemble)
        self.temporal_size = 12
        self.temporal_mask = torch.flip(torch.triu(torch.ones(self.temporal_size, self.temporal_size, dtype=torch.bool)), dims=[1]).numpy()
        
        self.action_buffer = np.zeros((self.temporal_mask.shape[0], self.temporal_mask.shape[0], 8))
        self.action_buffer_mask = np.zeros((self.temporal_mask.shape[0], self.temporal_mask.shape[0]), dtype=np.bool_)

        # Action chunking with temporal aggregation
        balancing_factor = 0.1
        self.temporal_weights = np.array([np.exp(-1 * balancing_factor * i) for i in range(self.temporal_size)])[:, None]

    def forward(self, latent_action_tokens, visual_embed, proprio):
        # 优化：使用autocast避免混合精度问题
        with torch.cuda.amp.autocast(enabled=False):
            proprio = self.proprio_proj(proprio)
            visual_embed = self.visual_pool(visual_embed)
            pooled_tokens = self.attn_pool(latent_action_tokens, init_embed=visual_embed)
            action = self.proj(torch.cat([pooled_tokens, proprio], dim=-1))
        
        return action

    def reset(self):
        self.action_buffer = np.zeros((self.temporal_mask.shape[0], self.temporal_mask.shape[0], 8))
        self.action_buffer_mask = np.zeros((self.temporal_mask.shape[0], self.temporal_mask.shape[0]), dtype=np.bool_)

    def mix_action(self, action):
        # 混合动作
        # Forward action decoder
        # NOTE: We take the last 8 actions in an action chunk for non-blocking controller to tackle possible mismatch led by model latency
        pred_action = np.array(action.tolist())
        
        # Shift action buffer
        self.action_buffer[1:, :, :] = self.action_buffer[:-1, :, :]
        self.action_buffer_mask[1:, :] = self.action_buffer_mask[:-1, :]
        self.action_buffer[:, :-1, :] = self.action_buffer[:, 1:, :]
        self.action_buffer_mask[:, :-1] = self.action_buffer_mask[:, 1:]
        self.action_buffer_mask = self.action_buffer_mask * self.temporal_mask

        # Add to action buffer
        self.action_buffer[0] = pred_action  
        self.action_buffer_mask[0] = np.array([True] * self.temporal_mask.shape[0], dtype=np.bool_)

        # Ensemble temporally to predict action (with denom safety)
        weighted = self.action_buffer[:, 0, :] * (self.action_buffer_mask[:, 0:1] * self.temporal_weights)
        denom = np.sum(self.action_buffer_mask[:, 0:1] * self.temporal_weights)
        if denom == 0:
            action_prediction = np.zeros((8,), dtype=float)
        else:
            action_prediction = np.sum(weighted, axis=0) / denom
        # sanitize NaNs / Infs just in case
        action_prediction = np.nan_to_num(action_prediction, nan=0.0, posinf=0.0, neginf=0.0)
        return action_prediction

    # def forward_WithTemporal(self, latent_action_tokens, visual_embed, proprio):
    #     # 优化：使用autocast避免混合精度问题
    #     with torch.cuda.amp.autocast(enabled=False):
    #         proprio = self.proprio_proj(proprio)
    #         visual_embed = self.visual_pool(visual_embed)
    #         pooled_tokens = self.attn_pool(latent_action_tokens, init_embed=visual_embed)
    #         action = self.proj(torch.cat([pooled_tokens, proprio], dim=-1))

    #     # 混合动作
    #     # Forward action decoder
    #     # NOTE: We take the last 8 actions in an action chunk for non-blocking controller to tackle possible mismatch led by model latency
    #     pred_action = np.array(action.tolist())
        
    #     # Shift action buffer
    #     self.action_buffer[1:, :, :] = self.action_buffer[:-1, :, :]
    #     self.action_buffer_mask[1:, :] = self.action_buffer_mask[:-1, :]
    #     self.action_buffer[:, :-1, :] = self.action_buffer[:, 1:, :]
    #     self.action_buffer_mask[:, :-1] = self.action_buffer_mask[:, 1:]
    #     self.action_buffer_mask = self.action_buffer_mask * self.temporal_mask

    #     # Add to action buffer
    #     self.action_buffer[0] = pred_action  
    #     self.action_buffer_mask[0] = np.array([True] * self.temporal_mask.shape[0], dtype=np.bool_)

    #     # Ensemble temporally to predict action (with denom safety)
    #     weighted = self.action_buffer[:, 0, :] * (self.action_buffer_mask[:, 0:1] * self.temporal_weights)
    #     denom = np.sum(self.action_buffer_mask[:, 0:1] * self.temporal_weights)
    #     if denom == 0:
    #         action_prediction = np.zeros((8,), dtype=float)
    #     else:
    #         action_prediction = np.sum(weighted, axis=0) / denom
    #     # sanitize NaNs / Infs just in case
    #     action_prediction = np.nan_to_num(action_prediction, nan=0.0, posinf=0.0, neginf=0.0)
    #     return action, action_prediction



class Wrapped_Model(torch.nn.Module):
    def __init__(self, vla, freeze_vla = False, window_size = 12):
        super().__init__()
        self.vla = vla
        self.window_size = window_size
        self.action_decoder = ActionDecoder(window_size=window_size)

        if freeze_vla:
            self.vla.requires_grad_(False)
            # 优化：冻结VLA时设置为eval模式
            self.vla.eval()

    def forward(self, batch, train=True):
        # 优化：根据VLA是否冻结选择不同的前向策略
        if hasattr(self.vla, 'training') and not self.vla.training:
            with torch.no_grad():
                vla_output = self.vla(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    pixel_values=batch["pixel_values"],
                    labels=batch["labels"],
                    output_hidden_states=True,
                )
        else:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                vla_output = self.vla(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    pixel_values=batch["pixel_values"],
                    labels=batch["labels"],
                    output_hidden_states = True,        # Return intermediate tokens of all layers
                )

        loss, loss_one_step, latent_action_tokens, pred_action = self.action_decoder_forward(batch, vla_output, train)

        return vla_output, loss, loss_one_step, latent_action_tokens, pred_action

    def action_decoder_forward(self, batch, slow_output, train=True):
        # 优化：提前获取device，避免重复查询
        device = slow_output.hidden_states[-1].device
        
        # Task and action latents
        visual_embed = slow_output.hidden_states[-1][:, : self.vla.vision_backbone.featurizer.patch_embed.num_patches ].to(torch.float)
        latent_tokens = slow_output.hidden_states[-1][:, self.vla.vision_backbone.featurizer.patch_embed.num_patches : ]
        action_gt = batch["labels"].to(latent_tokens.device)
        mask = action_gt > 32000
 
        # 优化：使用预分配张量避免动态append
        batch_size = latent_tokens.size(0)
        max_action_tokens = mask.sum(dim=1).max().item()
        
        latent_action_tokens = torch.zeros(
            batch_size, max_action_tokens, latent_tokens.size(-1),
            dtype=torch.float, device=device
        )
        
        for idx in range(batch_size):
            valid_tokens = latent_tokens[idx][mask[idx]]
            seq_len = valid_tokens.size(0)
            if seq_len > 0:
                latent_action_tokens[idx, :seq_len] = valid_tokens

        # 优化：只保留实际需要的长度
        actual_max_len = mask.sum(dim=1).max().item()
        latent_action_tokens = latent_action_tokens[:, :actual_max_len]

        proprio = batch['proprio'].float()

        pred_action = self.action_decoder(latent_action_tokens, visual_embed, proprio).reshape(-1, self.window_size, 8)

        if train:
            # 训练模式下处理整个动作序列
            pred_action_mixed = None
        else:
            pred_action_mixed = self.action_decoder.mix_action(pred_action)

        # 优化：使用smooth_l1_loss替代l1_loss，更稳定的训练
        loss = torch.nn.functional.smooth_l1_loss(pred_action, batch['actions'], reduction='none', beta=0.1)
        loss_one_step = loss[:,0].mean()
        loss = loss.mean()

        return loss, loss_one_step, latent_action_tokens, pred_action_mixed


@functools.lru_cache(maxsize=1000)
def build_prompt_cached(instruction: str, action_tokens: str, has_history: bool = False, hist_action_tokens: str = ""):
    """缓存提示构建以避免重复计算"""
    prompt_builder = PurePromptBuilder("openvla")
    
    if has_history:
        input_prompt = f"What action should the robot take to {instruction.lower()}? History action {hist_action_tokens}"
    else:
        input_prompt = f"What action should the robot take to {instruction.lower()}?"
    
    conversation = [
        {"from": "human", "value": input_prompt},
        {"from": "gpt", "value": action_tokens},
    ]
    
    for turn in conversation:
        prompt_builder.add_turn(turn["from"], turn["value"])
    
    return prompt_builder.get_prompt()


def load_action_decoder_checkpoint(action_decoder, checkpoint_path, device):
    """
    加载已训练的 action_decoder 检查点，忽略 shape 不匹配或模型中不存在的键
    """
    try:
        raw = torch.load(checkpoint_path, map_location=device)
        # 兼容保存时包含 'state_dict' 的情况
        ckpt = raw.get("state_dict", raw) if isinstance(raw, dict) else raw

        # 规范化 key（去掉可能的 "module." 前缀）
        normalized_ckpt = {}
        for k, v in ckpt.items():
            nk = k[len("module."):] if k.startswith("module.") else k
            normalized_ckpt[nk] = v

        model_state = action_decoder.state_dict()
        filtered = {}
        skipped = []

        for k, v in normalized_ckpt.items():
            if k in model_state:
                if tuple(model_state[k].shape) == tuple(v.shape):
                    filtered[k] = v
                else:
                    skipped.append((k, tuple(v.shape), tuple(model_state[k].shape)))
            else:
                skipped.append((k, "missing_in_model", None))

        if len(filtered) == 0:
            print(f"No compatible parameters found in checkpoint: {checkpoint_path}")
            return False

        # 只加载兼容的参数
        action_decoder.load_state_dict(filtered, strict=False)
        print(f"Loaded {len(filtered)} parameters into action_decoder from: {checkpoint_path}")

        if skipped:
            print("Skipped parameters (key, ckpt_shape, model_shape):")
            for item in skipped:
                print("  ", item)

        return True
    except Exception as e:
        print(f"Failed to load action_decoder from {checkpoint_path}: {e}")
        return False

def process_batch_efficiently(batch, latent_action_model, processor, device):
    """优化批处理以提高效率"""
    initial_images = batch["initial_pixel_values"].to(device)
    target_images = batch["target_pixel_values"].to(device)
    
    with torch.no_grad():
        video = torch.stack([initial_images, target_images], dim=1)
        latent_action_idx_batch = latent_action_model.vq_encode(video)['indices']
        # print(latent_action_idx_batch.shape)
        if latent_action_idx_batch.shape[0] > 1:
            latent_action_idx_batch = latent_action_idx_batch.squeeze()
        
        # 处理历史数据（如果存在）
        latent_action_idx_history = None
        if len(batch["initial_pixel_values_hist"]) > 1:
            hist_video = torch.stack([
                batch["initial_pixel_values_hist"].to(device),
                batch["target_pixel_values_hist"].to(device)
            ], dim=1)
            latent_action_idx_history = latent_action_model.vq_encode(hist_video)['indices']
            # print(latent_action_idx_history.shape)
            if latent_action_idx_history.shape[0] > 1:
                latent_action_idx_history = latent_action_idx_history.squeeze()

    input_ids_list = []
    labels_list = []
    hist_idx = 0
    
    for idx, latent_action_idx in enumerate(latent_action_idx_batch):
        action_vocab = [f'<ACT_{i.item()}>' for i in latent_action_idx]
        action_tokens = ''.join(action_vocab)
        
        has_history = latent_action_idx_history is not None and batch['with_hist'][idx]
        hist_action_tokens = ""
        
        if has_history:
            hist_vocab = [f'<ACT_{i.item()}>' for i in latent_action_idx_history[hist_idx]]
            hist_action_tokens = ''.join(hist_vocab)
            hist_idx += 1
        
        # 优化：使用缓存的提示构建
        prompt = build_prompt_cached(
            batch['instructions'][idx], 
            action_tokens, 
            has_history, 
            hist_action_tokens
        )
        
        input_ids = processor.tokenizer(prompt, add_special_tokens=True).input_ids
        labels = list(input_ids)
        
        input_ids, labels = torch.tensor(input_ids), torch.tensor(labels)
        labels[: -(len(action_vocab) + 1)] = -100
        
        input_ids_list.append(input_ids)
        labels_list.append(labels)
    
    input_ids = pad_sequence(input_ids_list, batch_first=True, padding_value=processor.tokenizer.pad_token_id)
    labels = pad_sequence(labels_list, batch_first=True, padding_value=-100)
    
    # Truncate (if necessary)
    max_len = processor.tokenizer.model_max_length
    input_ids, labels = input_ids[:, :max_len], labels[:, :max_len]
    
    # Get attention_mask
    attention_mask = input_ids.ne(processor.tokenizer.pad_token_id)
    
    return input_ids, labels, attention_mask


@dataclass
class FinetuneConfig:
    # Directory Paths
    # data_root_dir: Path = Path("/RL/IRMV_FRANKA_ACT3D/logs/collected_data_0715_all_output")     # Path to Open-X dataset directory
    data_root_dir: Path = Path("white_bottle_45_short")     # Path to Open-X dataset directory

    vla_path: str = "qwbu/univla-7b-224-sft-simpler-bridge"            # Path to your local UniVLA path
    lam_path: str = "/RL/UniVLA/qwbu/univla-latent-action-model/lam-stage-2.ckpt"
    # 新增：action_decoder检查点路径
    action_decoder_path: Optional[str] = ""  # 例如: "path/to/action_decoder-10000.pt"
    resume_from_checkpoint: bool = True
    dataset_name: str = "real_world"                                    # Name of fine-tuning dataset (e.g., `droid_wipe`)
    run_root_dir: Path = Path("real_world_log")                               # Path to directory to store logs & checkpoints
    adapter_tmp_dir: Path = Path("adapter-tmp")                     # Temporary directory for LoRA weights before fusing

    # Fine-tuning Parameters
    batch_size: int = 4                                             # Fine-tuning batch size
    max_steps: int = 10000                                          # Max number of fine-tuning steps
    save_steps: int = 2000                                          # Interval for checkpoint saving
    learning_rate: float = 3.5e-4                                   # Fine-tuning learning rate
    # 新增：学习率调度参数
    lr_scheduler_steps: int = 2000
    lr_gamma: float = 2.0/3.0  # 下降1/3，即乘以2/3
    grad_accumulation_steps: int = 12                               # Gradient accumulation steps
    image_aug: bool = False                                         # Whether to train with image augmentations
    shuffle_buffer_size: int = 100_00                               # Dataloader shuffle buffer size (can reduce if OOM)
    save_latest_checkpoint_only: bool = True                        # Whether to save only one checkpoint per run and
                                                                    #   continually overwrite the latest checkpoint
                                                                    #   (If False, saves all checkpoints)
    
    # 新增：性能优化选项
    gradient_checkpointing: bool = False  # 梯度检查点（节省内存但增加计算）
    compile_model: bool = False  # 模型编译（PyTorch 2.0+）
    
    # LAM setting
    codebook_size: int = 16
    lam_model_dim: int = 768
    lam_latent_dim: int = 128
    lam_num_latents: int = 32
    lam_patch_size: int = 14
    lam_enc_blocks: int = 12
    lam_dec_blocks: int = 12
    lam_num_heads: int = 12
    window_size: int = 12


    freeze_vla: bool = False
    # LoRA Arguments
    use_lora: bool = True                                           # Whether to use LoRA fine-tuning
    lora_rank: int = 32                                             # Rank of LoRA weight matrix
    lora_dropout: float = 0.0                                       # Dropout applied to LoRA weights
    use_quantization: bool = False                                  # Whether to 4-bit quantize VLA for LoRA fine-tuning
                                                                    #   => CAUTION: Reduces memory but hurts performance

    render_eval_steps: int = 2500                                     # Interval for rendering evaluation episodes

    # hdf5 data config                                                             
    camera_names: str = "cam_high_rgb"

    # Tracking Parameters
    wandb_project: str = "fientune-real-world"                          # Name of W&B project to log to (use default!)
    wandb_entity: str = "opendrivelab"                              # Name of entity to log under
    run_id_note: Optional[str] = None                               # Extra note for logging, Weights & Biases

    # 新增：渲染评估相关配置
    render_num_steps: int = 300                                    # 每次评估渲染的轨迹数量
    render_output_dir: Path = Path("render_outputs")               # 渲染输出目录
    urdf_path: str = "urdf/ridgeback_dual_panda2_nomobile.urdf"    # URDF文件路径
    joint_names: str = "left_arm_joint1,left_arm_joint2,left_arm_joint3,left_arm_joint4,left_arm_joint5,left_arm_joint6,left_arm_joint7"
    render_width: int = 1280                                       # 渲染图像宽度
    render_height: int = 720                                       # 渲染图像高度
    render_fps: int = 15                                           # 视频帧率

    stats_path: str = None                                         # Path to dataset statistics (computed if None)

def parse_joint_names(s):
    """解析关节名称字符串"""
    if s is None or s.strip() == "":
        return None
    return [x.strip() for x in s.split(",") if x.strip() != ""]

def render_trajectory_to_video(qpos_traj, urdf_path, out_dir, width=1280, height=720, fps=15, joint_names=None):
    """渲染轨迹为视频"""
    os.makedirs(out_dir, exist_ok=True)
    
    # 启动无头模式PyBullet
    client = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    
    try:
        # 设置视角
        view_eye = [1.5, 0.0, 1.0]
        view_target = [0.0, 0.0, 1.2]
        view_up = [0.0, 0.0, 1.0]
        view_matrix = p.computeViewMatrix(view_eye, view_target, view_up)
        proj_matrix = p.computeProjectionMatrixFOV(
            fov=60.0, aspect=float(width)/height, nearVal=0.01, farVal=100.0
        )
        
        robot_id = None
        arm_target_joints = None
        finger_idx = None
        
        # 渲染每一帧
        for step_idx, q in enumerate(qpos_traj):
            # 首次加载机器人
            if step_idx == 0:
                p.resetSimulation()
                p.setGravity(0, 0, -9.8)
                p.loadURDF("plane.urdf")
                robot_id = p.loadURDF(urdf_path, useFixedBase=True, flags=p.URDF_USE_INERTIA_FROM_FILE)
                
                # 建立关节映射
                num_joints = p.getNumJoints(robot_id)
                name_to_index = {}
                movable_joints = []
                for i in range(num_joints):
                    info = p.getJointInfo(robot_id, i)
                    jname = info[1].decode('utf-8') if isinstance(info[1], (bytes, bytearray)) else str(info[1])
                    name_to_index[jname] = i
                    if info[2] != p.JOINT_FIXED:
                        movable_joints.append(i)
                
                arm_n = 7
                if joint_names is not None:
                    arm_target_joints = [name_to_index[name] for name in joint_names if name in name_to_index]
                else:
                    arm_target_joints = movable_joints[-arm_n:] if len(movable_joints) >= arm_n else movable_joints
                
                finger_name = "left_arm_finger_joint1"
                finger_idx = name_to_index.get(finger_name, None)
            
            # 应用关节位置
            if len(q) >= 7:
                for jid, val in zip(arm_target_joints[:7], q[:7]):
                    p.resetJointState(robot_id, jid, float(val))
                
                # 设置夹爪
                if len(q) >= 8 and finger_idx is not None:
                    grip_cmd = float(q[7])
                    if grip_cmd > 0.5:
                        p.resetJointState(robot_id, finger_idx, 0.0)
                    elif grip_cmd < -0.5:
                        p.resetJointState(robot_id, finger_idx, 0.05)
            
            # 仿真步进
            for _ in range(10):
                p.stepSimulation()
            
            # 渲染图像
            img = p.getCameraImage(
                width=width, height=height, 
                viewMatrix=view_matrix, projectionMatrix=proj_matrix,
                renderer=p.ER_TINY_RENDERER
            )
            rgba = np.reshape(np.array(img[2], dtype=np.uint8), (height, width, 4))
            rgb = rgba[:, :, :3]
            im = Image.fromarray(rgb)
            frame_path = os.path.join(out_dir, f"frame_{step_idx:04d}.png")
            im.save(frame_path)
        
        # 生成视频
        ffmpeg_cmd = [
            "ffmpeg", "-y",
            "-framerate", str(fps),
            "-i", os.path.join(out_dir, "frame_%04d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            os.path.join(out_dir, "trajectory.mp4")
        ]
        
        try:
            subprocess.run(ffmpeg_cmd, check=True, capture_output=True)
            return os.path.join(out_dir, "trajectory.mp4")
        except subprocess.CalledProcessError as e:
            print(f"FFmpeg error: {e}")
            return None
        except FileNotFoundError:
            print("FFmpeg not found. Please install ffmpeg.")
            return None
    
    finally:
        p.disconnect()

def create_eval_dataloader(dataset_paths, camera_names, action_tokenizer, processor, window_size, image_transform, cache_path):
    """创建专用于评估的数据加载器"""
    from prismatic.vla.datasets.real_world_dataset import load_data_univla
    
    # 创建评估专用的数据加载器，batch_size=1，不乱序，只加载少量数据
    eval_dataloader, _ = load_data_univla(
        dataset_paths[:1],  # 只使用第一个数据集文件
        camera_names, 
        batch_size=1,  # 单样本批次
        action_tokenizer=action_tokenizer, 
        processor=processor, 
        window_size=window_size,
        min_window_size=window_size,
        max_window_size=window_size,
        image_transform=image_transform,
        cache_path=cache_path,
        shuffle=False,  # 不乱序
        train=False  # 评估模式
    )
    
    return eval_dataloader

def render_evaluation(wrapped_model, latent_action_model, dataloader, processor, device, current_step, cfg=None):
    """评估模型并渲染动作轨迹为视频"""
    print("Starting render evaluation...")

    # reset
    wrapped_model.action_decoder.reset()
    
    # 获取配置
    if cfg is None:
        # 使用默认配置
        render_num_steps = 3
        render_output_dir = Path("render_outputs")
        urdf_path = "urdf/ridgeback_dual_panda2_nomobile.urdf"
        joint_names_str = "left_arm_joint1,left_arm_joint2,left_arm_joint3,left_arm_joint4,left_arm_joint5,left_arm_joint6,left_arm_joint7"
        render_width = 1280
        render_height = 720
        render_fps = 15
    else:
        render_num_steps = cfg.render_num_steps
        render_output_dir = cfg.render_output_dir
        urdf_path = cfg.urdf_path
        joint_names_str = cfg.joint_names
        render_width = cfg.render_width
        render_height = cfg.render_height
        render_fps = cfg.render_fps

        # Load normalization statistics for proprio
    stats_path = cfg.stats_path
    if os.path.exists(stats_path):
        with open(stats_path, 'rb') as f:
            norm_stats = pickle.load(f)
    else:
        print("WARNING: No dataset_stats.pkl found, proprio normalization may not work correctly")
        norm_stats = None

    # 检查URDF文件
    if not os.path.exists(urdf_path):
        print(f"URDF file not found: {urdf_path}, skipping render evaluation")
        return
    
    joint_names = parse_joint_names(joint_names_str)
    
    # 创建渲染输出目录
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    render_dir = render_output_dir / f"eval_{timestamp}"
    os.makedirs(render_dir, exist_ok=True)
    
    wrapped_model.eval()
    generated_steps = []
    
    try:
        with torch.no_grad():
            step_count = 0
            
            while step_count < render_num_steps:

                batch = dataloader.dataset[0]  # 预取一个样本以初始化
                if batch['dataset_name'] == 'done':
                    print("No more evaluation data available.")
                    break
                batch = dataloader.collate_fn([batch])

            # for batch_idx, batch in enumerate(dataloader):
            #     if step_count >= render_num_steps:
            #         break
                
                # 确保批次大小为1
                batch_size = batch['pixel_values'].shape[0] if 'pixel_values' in batch else 1
                if batch_size != 1:
                    print(f"Warning: Expected batch_size=1, got {batch_size}")
                    continue
                
                try:
                    # 处理单个样本（batch_size=1）


                    # 优化：一次性移动所有必要的数据到GPU
                    for key in ['pixel_values', 'actions', 'proprio']:
                        if key in batch:
                            if key == 'pixel_values':
                                batch[key] = batch[key].to(torch.bfloat16).to(device)
                            else:
                                batch[key] = batch[key].to(device)

                    ### [TODO] We construct latent action labels (also history latent actions) on-the-fly
                    ### This is a work-round of potential CUDA conflict of calling models in dataloader
                    
                    # 优化：使用高效的批处理函数
                    input_ids, labels, attention_mask = process_batch_efficiently(
                        batch, latent_action_model, processor, device
                    )
                    
                    batch["input_ids"] = input_ids.to(device)
                    batch["attention_mask"] = attention_mask.to(device)
                    batch["labels"] = labels.to(device)

                    output, act_loss, loss_one_step, latent_action_tokens, pred_actions_np = wrapped_model(batch, train=False)

                    instruction = batch['instructions'][0] if 'instructions' in batch and len(batch['instructions']) > 0 else "complete the task"

                    
                    # # 转换为numpy并添加到轨迹列表
                    # pred_actions_np = pred_actions[0].cpu().numpy()
                    
                    # 获取真实动作
                    if 'actions' in batch and len(batch['actions']) > 0:
                        gt_actions_np = batch['actions'][0][0].cpu().numpy()    # 取第一帧
                    else:
                        gt_actions_np = pred_actions_np  # 如果没有真实动作，使用预测动作
                    
                    # 还原动作
                    if norm_stats is not None:
                        pred_actions_np = denormalize_action(pred_actions_np, norm_stats)
                        gt_actions_np = denormalize_action(gt_actions_np, norm_stats)
                    
                    generated_steps.append({
                        'predicted': pred_actions_np,
                        'ground_truth': gt_actions_np,
                        'instruction': instruction,
                        'step_idx': step_count
                    })
                    
                    step_count += 1
                    print(f"Successfully processed episode {step_count}")
                    
                except Exception as e:
                    print(f"Error processing batch: {e}")
                    import traceback
                    traceback.print_exc()
                    continue
                
                # if step_count >= render_num_steps:
                #     break
        
        # 渲染轨迹为视频
        print(f"Rendering {len(generated_steps)} steps...")
        
        predicted_list = []
        ground_truth_list = []
        for step_idx, step_data in enumerate(generated_steps):
            predicted_list.append(step_data['predicted'])
            ground_truth_list.append(step_data['ground_truth'])
        
        for step_type in ['predicted', 'ground_truth']:
            episode_dir = render_dir / f"step_{current_step:06d}_{step_type}"
            traj = predicted_list if step_type == 'predicted' else ground_truth_list
            video_path = render_trajectory_to_video(
                traj, urdf_path, str(episode_dir),
                width=render_width, height=render_height, fps=render_fps,
                joint_names=joint_names
            )
            if video_path:
                print(f"Saved {step_type} video: {video_path}")


        
    except Exception as e:
        print(f"Error during render evaluation: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        wrapped_model.train()

@draccus.wrap()
def finetune(cfg: FinetuneConfig) -> None:
    print(f"Fine-tuning UniVLA Model `{cfg.vla_path}` on `{cfg.dataset_name}`")

    # 优化：添加时间戳
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    # [Validate] Ensure GPU Available & Set Device
    assert torch.cuda.is_available(), "Fine-tuning assumes at least one GPU is available!"
    device_id = 0
    device = torch.device("cuda:0")

    torch.cuda.set_device(device_id)
    torch.cuda.empty_cache()

    # 优化：启用cuDNN benchmark
    if hasattr(torch.backends.cudnn, 'benchmark'):
        torch.backends.cudnn.benchmark = True

    # Configure Unique Experiment ID & Log Directory
    exp_id = (
        f"{cfg.vla_path.split('/')[-1]}+{cfg.dataset_name}"
        f"+b{cfg.batch_size * cfg.grad_accumulation_steps}"
        f"+lr-{cfg.learning_rate}"
    )
    if cfg.use_lora:
        exp_id += f"+lora-r{cfg.lora_rank}+dropout-{cfg.lora_dropout}"
    if cfg.use_quantization:
        exp_id += "+q-4bit"
    if cfg.run_id_note is not None:
        exp_id += f"--{cfg.run_id_note}"
    if cfg.image_aug:
        exp_id += "--image_aug"

    exp_id += f'=w-LowLevelDecoder-ws-{cfg.window_size}'
    # 优化：添加时间戳到实验ID
    exp_id = f"{timestamp}_{exp_id}"

    # Start =>> Build Directories
    run_dir, adapter_dir = cfg.run_root_dir / exp_id, cfg.adapter_tmp_dir / exp_id
    os.makedirs(run_dir, exist_ok=True)

    # Quantization Config =>> only if LoRA fine-tuning
    quantization_config = None
    if cfg.use_quantization:
        assert cfg.use_lora, "Quantized training only supported for LoRA fine-tuning!"
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4"
        )

    # Register OpenVLA model to HF Auto Classes (not needed if the model is on HF Hub)
    AutoConfig.register("openvla", OpenVLAConfig)
    AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor)
    AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
    AutoModelForVision2Seq.register(OpenVLAConfig, OpenVLAForActionPrediction)

    # Load OpenVLA Processor and Model using HF AutoClasses
    # 创建一个VLA模型
    processor = AutoProcessor.from_pretrained(cfg.vla_path, trust_remote_code=True)
    vla = AutoModelForVision2Seq.from_pretrained(
        cfg.vla_path,
        torch_dtype=torch.bfloat16,
        quantization_config=quantization_config,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )


    # Device Placement
    if cfg.use_quantization:
        vla = prepare_model_for_kbit_training(vla)
    else:
        vla = vla.to(device)

    # 优化：仅在非LoRA训练时启用梯度检查点
    if cfg.gradient_checkpointing and not cfg.use_lora and hasattr(vla, 'gradient_checkpointing_enable'):
        vla.gradient_checkpointing_enable()

    # [LoRA] Wrap Model w/ PEFT `LoraConfig` =>> by default we set `target_modules=all-linear`
    # 包装VLA模型，用于LoRA微调
    if cfg.use_lora:
        lora_config = LoraConfig(
            r=cfg.lora_rank,
            lora_alpha=min(cfg.lora_rank, 16),
            lora_dropout=cfg.lora_dropout,
            target_modules="all-linear",
            init_lora_weights="gaussian",
        )
        vla = get_peft_model(vla, lora_config)
        vla.print_trainable_parameters()

    # Create Action Tokenizer
    # 把VLA和动作tokenizer结合起来，包装成一个新的模型
    action_tokenizer = ActionTokenizer(processor.tokenizer)
    wrapped_model = Wrapped_Model(vla = vla, freeze_vla = cfg.freeze_vla, window_size=cfg.window_size).to(device)
    
    # 新增：加载 action_decoder 检查点（如果指定）
    if cfg.action_decoder_path and cfg.resume_from_checkpoint:
        if os.path.exists(cfg.action_decoder_path):
            success = load_action_decoder_checkpoint(
                wrapped_model.action_decoder, 
                cfg.action_decoder_path, 
                device
            )
            if success:
                print(f"Resumed training from action_decoder checkpoint: {cfg.action_decoder_path}")
            else:
                print("Failed to load checkpoint, starting from scratch")
        else:
            print(f"Checkpoint path does not exist: {cfg.action_decoder_path}")

    # 优化：模型编译（PyTorch 2.0+）
    if cfg.compile_model and hasattr(torch, 'compile'):
        # 检查是否适合编译
        should_compile = True
        
        # 检查GPU兼容性
        if torch.cuda.get_device_capability()[0] < 8:  # 检查计算能力
            print("GPU compute capability < 8.0, skipping compilation for stability")
            should_compile = False
        
        # 检查是否使用了可能冲突的功能
        if cfg.use_lora or cfg.use_quantization:
            print("LoRA or quantization enabled, skipping compilation to avoid conflicts")
            should_compile = False
        
        if should_compile:
            try:
                print("Attempting to compile model...")
                wrapped_model = torch.compile(wrapped_model, mode="reduce-overhead")
                print("Model compilation successful")
            except Exception as e:
                print(f"Model compilation failed: {e}")
                print("Continuing without compilation...")
        else:
            print("Skipping model compilation due to compatibility concerns")
    
    trainable_total_params = sum(p.numel() for p in wrapped_model.parameters() if p.requires_grad)
    print('Total Trainable Params: ', trainable_total_params)
    
    # Create Optimizer =>> note that we default to a simple constant learning rate!
    trainable_params = [param for param in wrapped_model.parameters() if param.requires_grad]
    # 优化：改进优化器参数
    optimizer = AdamW(
        trainable_params, 
        lr=cfg.learning_rate, 
        weight_decay=1e-3,
        eps=1e-6,
        betas=(0.9, 0.95)
    )
    # 优化：使用新的学习率调度参数
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=int(cfg.lr_scheduler_steps), gamma=cfg.lr_gamma)

        
    from latent_action_model.genie.modules.lam import ControllableDINOLatentActionModel

    latent_action_model = ControllableDINOLatentActionModel(
        in_dim=3,
        model_dim=cfg.lam_model_dim,
        latent_dim=cfg.lam_latent_dim,
        num_latents=cfg.codebook_size,
        patch_size=cfg.lam_patch_size,
        enc_blocks=cfg.lam_enc_blocks,
        dec_blocks=cfg.lam_dec_blocks,
        num_heads=cfg.lam_num_heads,
        dropout=0.,
    )

    # 优化：指定map_location避免GPU内存浪费
    lam_ckpt = torch.load(cfg.lam_path, map_location='cpu')['state_dict']
    new_ckpt = {key.replace("lam.", ""): value for key, value in lam_ckpt.items()}

    latent_action_model.load_state_dict(new_ckpt, strict=True)
    latent_action_model = latent_action_model.to(device).eval()
    
    
    dataset_paths = find_all_hdf5(cfg.data_root_dir)
    dataloader, stats = load_data_univla(
        dataset_paths, [cfg.camera_names], cfg.batch_size, action_tokenizer, processor, window_size=cfg.window_size , min_window_size=cfg.window_size,
        max_window_size=cfg.window_size , image_transform = processor.image_processor.apply_transform, cache_path=str(cfg.data_root_dir / 'stats' / 'dataset_stats.pkl'))

    # 创建专用的评估数据加载器
    eval_dataloader = create_eval_dataloader(
        dataset_paths, [cfg.camera_names], action_tokenizer, processor, 
        cfg.window_size, processor.image_processor.apply_transform, cache_path=str(cfg.data_root_dir / 'stats' / 'dataset_stats.pkl')
    )

    # save stats and key information
    stats_dir = os.path.join(cfg.data_root_dir, 'stats')
    if not os.path.isdir(stats_dir):
        os.makedirs(stats_dir)
    print(f'Saving stats into {stats_dir}...')
    stats_path = os.path.join(stats_dir, f'dataset_stats.pkl')
    with open(stats_path, 'wb') as f:
        pickle.dump(stats, f)
    print(f"Dataset stats: {stats}")
    cfg.stats_path = stats_path

    # Initialize Logging =>> W&B
    wandb.init(project=cfg.wandb_project, name=f"ft+{exp_id}", 
            #    mode="offline"
               )

    # Deque to store recent train metrics (used for computing smoothened metrics for gradient accumulation)
    recent_losses = deque(maxlen=cfg.grad_accumulation_steps)
    recent_action_accuracies = deque(maxlen=cfg.grad_accumulation_steps)
    recent_l1_losses = deque(maxlen=cfg.grad_accumulation_steps)

    # Train!
    with tqdm.tqdm(total=cfg.max_steps, leave=False) as progress:
        wrapped_model.train()
        
        # 存储配置到wrapped_model以便在render_evaluation中访问
        wrapped_model.training_config = cfg
        
        optimizer.zero_grad()
        current_step = 0
        while current_step < cfg.max_steps:
            
            # # 渲染评估 - 使用专用的评估数据加载器
            # if current_step % cfg.render_eval_steps == 0:
            #     render_evaluation(wrapped_model, latent_action_model, eval_dataloader, processor, device, current_step, cfg)

            for batch_idx, batch in enumerate(dataloader):

                # 优化：一次性移动所有必要的数据到GPU
                for key in ['pixel_values', 'actions', 'proprio']:
                    if key in batch:
                        if key == 'pixel_values':
                            batch[key] = batch[key].to(torch.bfloat16).to(device)
                        else:
                            batch[key] = batch[key].to(device)

                ### [TODO] We construct latent action labels (also history latent actions) on-the-fly
                ### This is a work-round of potential CUDA conflict of calling models in dataloader
                
                # 优化：使用高效的批处理函数
                input_ids, labels, attention_mask = process_batch_efficiently(
                    batch, latent_action_model, processor, device
                )
                
                batch["input_ids"] = input_ids.to(device)
                batch["attention_mask"] = attention_mask.to(device)
                batch["labels"] = labels.to(device)

                output, act_loss, loss_one_step, latent_action_tokens, pred_action = wrapped_model(batch)

                loss = act_loss if cfg.freeze_vla else act_loss + output.loss
                # Normalize loss to account for gradient accumulation
                normalized_loss = loss / cfg.grad_accumulation_steps

                torch.nn.utils.clip_grad_norm_(wrapped_model.parameters(), max_norm=0.3)
                # Backward pass
                normalized_loss.backward()

                # Compute Accuracy and L1 Loss for Logging
                with torch.no_grad():
                    action_logits = output.logits[:, wrapped_model.vla.vision_backbone.featurizer.patch_embed.num_patches : -1]
                    action_preds = action_logits.argmax(dim=2)
                    action_gt = batch["labels"][:, 1:].to(action_preds.device)
                    mask = action_gt > 32000

                    # Compute Accuracy
                    correct_preds = (action_preds == action_gt) & mask
                    action_accuracy = correct_preds.sum().float() / mask.sum().float()


                # Store recent train metrics
                recent_losses.append(loss.item())
                recent_action_accuracies.append(action_accuracy.item())

                # Compute smoothened train metrics
                smoothened_loss = sum(recent_losses) / len(recent_losses)
                smoothened_action_accuracy = sum(recent_action_accuracies) / len(recent_action_accuracies)

                # Push Metrics to W&B (every gradient accumulation step)
                wandb.log(
                    {
                        "train_loss": smoothened_loss,
                        "action_accuracy": smoothened_action_accuracy,
                        "action_loss": act_loss.item(),
                        "action_loss_1step": loss_one_step.item(),
                        "lr": optimizer.state_dict()['param_groups'][0]['lr'],
                        "vla_loss": output.loss.item() if not cfg.freeze_vla else 0.0,
                    },
                    step=current_step,
                )

                # Optimizer Step - 只在梯度累积完成后执行
                if (batch_idx + 1) % cfg.grad_accumulation_steps == 0:
                    optimizer.step()
                    optimizer.zero_grad()
                    scheduler.step()
                    current_step += 1  # 真实训练步数递增
                    progress.update()

                    # 优化：定期清理内存
                    if current_step % 100 == 0:
                        gc.collect()
                        torch.cuda.empty_cache()

                    # 修复：保存检查点 - 只在完整的训练步骤后检查
                    if current_step > 0 and current_step % cfg.save_steps == 0:
                        print(f"Saving Model Checkpoint for Step {current_step}")

                        # If LoRA, we first save adapter weights, then merge into full model; otherwise, default save!
                        save_dir = adapter_dir if cfg.use_lora else run_dir
                        # 优化：添加时间戳到保存路径
                        checkpoint_timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                        save_dir = str(save_dir) + f"/{checkpoint_timestamp}_step_{current_step}"

                        # Save Processor & Weights
                        if not cfg.freeze_vla:
                            processor_save_dir = str(run_dir) + f"/{checkpoint_timestamp}_step_{current_step}"
                            processor.save_pretrained(processor_save_dir)
                            wrapped_model.vla.save_pretrained(save_dir)

                        dir_path = str(run_dir) + f"/{checkpoint_timestamp}_step_{current_step}"
                        if not os.path.exists(dir_path):
                            os.makedirs(dir_path)
                        # Save low-level policy
                        torch.save(wrapped_model.action_decoder.state_dict(), dir_path + f'/action_decoder-{current_step}.pt')

                        # Merge LoRA weights into model backbone for faster inference
                        if cfg.use_lora:
                            base_vla = AutoModelForVision2Seq.from_pretrained(
                                cfg.vla_path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True
                            )
                            merged_vla = PeftModel.from_pretrained(base_vla, save_dir)
                            merged_vla = merged_vla.merge_and_unload()
                            if cfg.save_latest_checkpoint_only:
                                # Overwrite latest checkpoint
                                merged_vla.save_pretrained(dir_path)
                                print(f"Saved Model Checkpoint for Step {current_step} at: {dir_path}")
                            else:
                                # Prepare to save checkpoint in new directory
                                checkpoint_dir = Path(dir_path + f"--{current_step}_chkpt")
                                os.makedirs(checkpoint_dir, exist_ok=True)

                                # Save processor and model weights to new directory
                                processor.save_pretrained(checkpoint_dir)
                                merged_vla.save_pretrained(checkpoint_dir)

                                print(f"Saved Model Checkpoint for Step {current_step} at: {checkpoint_dir}")

                    # Stop training when max_steps is reached
                    if current_step >= cfg.max_steps:
                        print(f"Max step {cfg.max_steps} reached! Stopping training...")
                        wandb.finish()
                        return  # 直接返回，退出所有循环

            description = f"Step {current_step} | action_loss: {act_loss.item():.4f} | acc: {smoothened_action_accuracy:.4f}"
            progress.set_description(description)

if __name__ == "__main__":
    finetune()
