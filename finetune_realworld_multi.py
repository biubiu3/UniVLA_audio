import os
# MODIFICATION START: Set environment for DDP
# Note: Use a free port for MASTER_PORT. torchrun will handle setting RANK, WORLD_SIZE, and LOCAL_RANK.
os.environ["MASTER_ADDR"] = "localhost"
os.environ["MASTER_PORT"] = os.environ.get("MASTER_PORT", "29500") # Default port if not set
os.environ['OMP_NUM_THREADS'] = '1'
# Set NCCL variables for performance and debugging, similar to train_qwen.py
os.environ['NCCL_TIMEOUT'] = '3600'
os.environ['NCCL_DEBUG'] = 'INFO'
os.environ['NCCL_IB_DISABLE'] = '1' # If you are not using InfiniBand
# MODIFICATION END

os.environ['HTTP_PROXY'] = 'http://192.168.6.0:17899'
os.environ['HTTPS_PROXY'] = 'http://192.168.6.0:17899'
os.environ['ALL_PROXY'] = 'socks5://192.168.6.0:17899'
# os.environ["CUDA_VISIBLE_DEVICES"] = "1" # This should not be set when using torchrun

# MODIFICATION START: Import DDP utilities
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
# MODIFICATION END

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import gc
import datetime
import functools
import time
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
from prismatic.vla.datasets.real_world_dataset_multi import find_all_hdf5, load_data_univla, denormalize_action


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
        # MODIFICATION START: Access underlying VLA model when wrapped with DDP
        vla_model = self.vla.module if isinstance(self.vla, DDP) else self.vla
        visual_embed = slow_output.hidden_states[-1][:, : vla_model.vision_backbone.featurizer.patch_embed.num_patches ].to(torch.float)
        latent_tokens = slow_output.hidden_states[-1][:, vla_model.vision_backbone.featurizer.patch_embed.num_patches : ]
        # MODIFICATION END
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

# 新增：预处理缓存类
class BatchCache:
    def __init__(self, max_size=100):
        self.cache = {}
        self.max_size = max_size
        
    def get_key(self, batch):
        # 生成批次的唯一标识
        return hash(tuple(batch['instructions']))
    
    def get(self, key):
        return self.cache.get(key)
    
    def set(self, key, value):
        if len(self.cache) >= self.max_size:
            # 移除最旧的条目
            oldest_key = next(iter(self.cache))
            del self.cache[oldest_key]
        self.cache[key] = value

# 全局缓存实例
batch_cache = BatchCache()

def process_batch_efficiently(batch, latent_action_model, processor, device):
    """优化批处理以提高效率"""
    # 检查缓存
    cache_key = batch_cache.get_key(batch)
    cached_result = batch_cache.get(cache_key)
    
    if cached_result is not None:
        input_ids, labels, attention_mask = cached_result
        return input_ids.to(device), labels.to(device), attention_mask.to(device)
    
    # 优化：预分配张量以减少内存分配
    batch_size = batch["initial_pixel_values"].shape[0]
    
    # 修复：确保数据类型匹配 - 使用float32而不是bfloat16
    initial_images = batch["initial_pixel_values"].to(device).float()
    target_images = batch["target_pixel_values"].to(device).float()

    # 优化：使用torch.no_grad()和更高效的内存管理
    with torch.no_grad():
        video = torch.stack([initial_images, target_images], dim=1)
        
        # 使用更小的批次处理大数据，避免OOM
        chunk_size = min(4, batch_size)  # 进一步减小批次大小以避免内存问题
        latent_action_idx_batch = []
        
        for i in range(0, batch_size, chunk_size):
            end_idx = min(i + chunk_size, batch_size)
            video_chunk = video[i:end_idx]
            
            try:
                latent_chunk = latent_action_model.vq_encode(video_chunk)['indices']
                if latent_chunk.dim() > 2:
                    latent_chunk = latent_chunk.squeeze()
                latent_action_idx_batch.append(latent_chunk)
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    # 进一步减小批次大小
                    print(f"OOM in latent encoding, processing individually...")
                    for j in range(video_chunk.shape[0]):
                        single_video = video_chunk[j:j+1]
                        single_latent = latent_action_model.vq_encode(single_video)['indices']
                        if single_latent.dim() > 2:
                            single_latent = single_latent.squeeze()
                        latent_action_idx_batch.append(single_latent.unsqueeze(0))
                else:
                    print(f"Error in latent encoding: {e}")
                    raise e
        
        if len(latent_action_idx_batch) > 1:
            latent_action_idx_batch = torch.cat(latent_action_idx_batch, dim=0)
        else:
            latent_action_idx_batch = latent_action_idx_batch[0]

        # 处理历史数据（如果存在）
        latent_action_idx_history = None
        if len(batch["initial_pixel_values_hist"]) > 1:
            hist_initial = batch["initial_pixel_values_hist"].to(device).float()
            hist_target = batch["target_pixel_values_hist"].to(device).float()
            
            hist_video = torch.stack([hist_initial, hist_target], dim=1)
            
            # 同样使用分块处理
            latent_action_idx_history_list = []
            for i in range(0, hist_video.shape[0], chunk_size):
                end_idx = min(i + chunk_size, hist_video.shape[0])
                hist_chunk = hist_video[i:end_idx]
                
                try:
                    hist_latent = latent_action_model.vq_encode(hist_chunk)['indices']
                    if hist_latent.dim() > 2:
                        hist_latent = hist_latent.squeeze()
                    latent_action_idx_history_list.append(hist_latent)
                except RuntimeError as e:
                    if "out of memory" in str(e).lower():
                        print(f"OOM in history latent encoding, processing individually...")
                        for j in range(hist_chunk.shape[0]):
                            single_hist = hist_chunk[j:j+1]
                            single_hist_latent = latent_action_model.vq_encode(single_hist)['indices']
                            if single_hist_latent.dim() > 2:
                                single_hist_latent = single_hist_latent.squeeze()
                            latent_action_idx_history_list.append(single_hist_latent.unsqueeze(0))
                    else:
                        print(f"Error in history latent encoding: {e}")
                        raise e
            
            if len(latent_action_idx_history_list) > 1:
                latent_action_idx_history = torch.cat(latent_action_idx_history_list, dim=0)
            else:
                latent_action_idx_history = latent_action_idx_history_list[0]

    # 优化：并行处理tokenization
    hist_idx = 0

    # 预计算所有action tokens
    action_tokens_list = []
    hist_tokens_list = []
    
    # 确保 latent_action_idx_batch 是2D的
    if latent_action_idx_batch.dim() == 1:
        latent_action_idx_batch = latent_action_idx_batch.unsqueeze(0)
    
    for idx in range(batch_size):
        if idx < latent_action_idx_batch.shape[0]:
            latent_action_idx = latent_action_idx_batch[idx]
            action_vocab = [f'<ACT_{i.item()}>' for i in latent_action_idx]
            action_tokens = ''.join(action_vocab)
            action_tokens_list.append(action_tokens)
        else:
            # 处理批次大小不匹配的情况
            action_tokens_list.append('<ACT_0>' * 32)  # 默认tokens
        
        has_history = latent_action_idx_history is not None and batch['with_hist'][idx]
        hist_action_tokens = ""
        
        if has_history and hist_idx < latent_action_idx_history.shape[0]:
            hist_vocab = [f'<ACT_{i.item()}>' for i in latent_action_idx_history[hist_idx]]
            hist_action_tokens = ''.join(hist_vocab)
            hist_idx += 1
        
        hist_tokens_list.append(hist_action_tokens)

    # 批量构建prompts
    prompts = []
    for idx in range(batch_size):
        prompt = build_prompt_cached(
            batch['instructions'][idx],
            action_tokens_list[idx],
            latent_action_idx_history is not None and batch['with_hist'][idx],
            hist_tokens_list[idx]
        )
        prompts.append(prompt)

    # 批量tokenization（更高效）
    try:
        tokenized = processor.tokenizer(prompts, add_special_tokens=True, padding=True, truncation=True, 
                                      max_length=processor.tokenizer.model_max_length, return_tensors="pt")
        
        input_ids = tokenized.input_ids
        attention_mask = tokenized.attention_mask
        
        # 构建labels
        labels = input_ids.clone()
        for idx in range(batch_size):
            if idx < len(action_tokens_list):
                action_vocab_len = len(action_tokens_list[idx]) // 7  # 估算action token数量
                if action_vocab_len > 0:
                    labels[idx, :-(action_vocab_len + 1)] = -100
    except Exception as e:
        print(f"Error in tokenization: {e}")
        # 创建默认的空结果
        max_len = processor.tokenizer.model_max_length
        input_ids = torch.zeros((batch_size, max_len), dtype=torch.long)
        attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)
        labels = torch.full((batch_size, max_len), -100, dtype=torch.long)

    # 缓存结果
    batch_cache.set(cache_key, (input_ids.cpu(), labels.cpu(), attention_mask.cpu()))

    return input_ids, labels, attention_mask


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


@dataclass
class FinetuneConfig:
    # Directory Paths
    # data_root_dir: Path = Path("/RL/IRMV_FRANKA_ACT3D/logs/collected_data_0715_all_output")     # Path to Open-X dataset directory
    data_root_dir: Path = Path("white_bottle_45_short")     # Path to Open-X dataset directory

    vla_path: str = "real_world_log/20250928_124106_univla-7b-224-sft-simpler-bridge+real_world+b48+lr-0.00035+lora-r32+dropout-0.0=w-LowLevelDecoder-ws-12/20250929_015715_step_8000"            # Path to your local UniVLA path
    lam_path: str = "/RL/UniVLA/qwbu/univla-latent-action-model/lam-stage-2.ckpt"
    # 新增：action_decoder检查点路径
    action_decoder_path: Optional[str] = "real_world_log/20250928_124106_univla-7b-224-sft-simpler-bridge+real_world+b48+lr-0.00035+lora-r32+dropout-0.0=w-LowLevelDecoder-ws-12/20250929_015715_step_8000/action_decoder-8000.pt"  # 例如: "path/to/action_decoder-10000.pt"
    resume_from_checkpoint: bool = True
    dataset_name: str = "real_world"                                    # Name of fine-tuning dataset (e.g., `droid_wipe`)
    run_root_dir: Path = Path("real_world_log")                               # Path to directory to store logs & checkpoints
    adapter_tmp_dir: Path = Path("adapter-tmp")                     # Temporary directory for LoRA weights before fusing

    # Fine-tuning Parameters
    batch_size: int = 8                                             # Fine-tuning batch size per GPU
    max_steps: int = 10000                                          # Max number of fine-tuning steps
    save_steps: int = 2000                                          # Interval for checkpoint saving
    learning_rate: float = 3.5e-4                                   # Fine-tuning learning rate
    # 新增：学习率调度参数
    lr_scheduler_steps: int = 2000
    lr_gamma: float = 2.0/3.0  # 下降1/3，即乘以2/3
    grad_accumulation_steps: int = 4                               # Gradient accumulation steps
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
        train=False,  # 评估模式
        is_distributed=False # Eval is not distributed
    )

    return eval_dataloader

def render_evaluation(wrapped_model, latent_action_model, dataloader, processor, device, current_step, cfg=None):
    """评估模型并渲染动作轨迹为视频"""
    print("Starting render evaluation...")

    # reset
    # MODIFICATION START: Access model via .module when using DDP
    model_to_eval = wrapped_model.module if isinstance(wrapped_model, DDP) else wrapped_model
    model_to_eval.action_decoder.reset()
    # MODIFICATION END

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
    # MODIFICATION START: Initialize DDP and prevent re-initialization
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    # MODIFICATION END
    
    local_rank = int(os.environ["LOCAL_RANK"])
    device_id = local_rank
    torch.cuda.set_device(device_id)

    is_main_process = local_rank == 0
    world_size = dist.get_world_size()

    if is_main_process:
        print(f"Starting DDP with world size: {world_size}")
    # MODIFICATION END

    if is_main_process:
        print(f"Fine-tuning UniVLA Model `{cfg.vla_path}` on `{cfg.dataset_name}`")

    # [Validate] Ensure GPU Available
    assert torch.cuda.is_available(), "Fine-tuning assumes at least one GPU is available!"

    # 优化：启用cuDNN benchmark
    if hasattr(torch.backends.cudnn, 'benchmark'):
        torch.backends.cudnn.benchmark = True

    # Configure Unique Experiment ID & Log Directory
    # MODIFICATION START: Calculate global batch size for logging
    global_batch_size = cfg.batch_size * cfg.grad_accumulation_steps * world_size
    # MODIFICATION END

    exp_id = (
        f"{cfg.vla_path.split('/')[-1]}+{cfg.dataset_name}"
        f"+b{global_batch_size}"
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

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_id = f"{timestamp}_{exp_id}"

    # Start =>> Build Directories (only on main process)
    if is_main_process:
        run_dir = cfg.run_root_dir / exp_id
        os.makedirs(run_dir, exist_ok=True)
    else:
        run_dir = None # Other processes don't need these paths directly for writing


    # Quantization Config =>> only if LoRA fine-tuning
    quantization_config = None
    if cfg.use_quantization:
        assert cfg.use_lora, "Quantized training only supported for LoRA fine-tuning!"
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4"
        )

    # Register OpenVLA model to HF Auto Classes
    AutoConfig.register("openvla", OpenVLAConfig)
    AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor)
    AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
    AutoModelForVision2Seq.register(OpenVLAConfig, OpenVLAForActionPrediction)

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
        # Note: Model is placed on device later inside the DDP wrapper
        pass

    if cfg.gradient_checkpointing and not cfg.use_lora and hasattr(vla, 'gradient_checkpointing_enable'):
        vla.gradient_checkpointing_enable()

    if cfg.use_lora:
        lora_config = LoraConfig(
            r=cfg.lora_rank,
            lora_alpha=min(cfg.lora_rank, 16),
            lora_dropout=cfg.lora_dropout,
            target_modules="all-linear",
            init_lora_weights="gaussian",
        )
        vla = get_peft_model(vla, lora_config)
        if is_main_process:
            vla.print_trainable_parameters()

    # Create Action Tokenizer
    action_tokenizer = ActionTokenizer(processor.tokenizer)
    # MODIFICATION START: Move model to device before wrapping with DDP
    wrapped_model = Wrapped_Model(vla=vla, freeze_vla=cfg.freeze_vla, window_size=cfg.window_size).to(device_id)
    # MODIFICATION END

    if cfg.action_decoder_path and cfg.resume_from_checkpoint:
        if os.path.exists(cfg.action_decoder_path):
            success = load_action_decoder_checkpoint(
                wrapped_model.action_decoder,
                cfg.action_decoder_path,
                f"cuda:{device_id}"
            )
            if success and is_main_process:
                print(f"Resumed training from action_decoder checkpoint: {cfg.action_decoder_path}")
            elif is_main_process:
                print("Failed to load checkpoint, starting from scratch")
        elif is_main_process:
            print(f"Checkpoint path does not exist: {cfg.action_decoder_path}")

    # MODIFICATION START: Wrap model with DDP
    # find_unused_parameters=True might be needed if not all parts of the model are used in the forward pass.
    wrapped_model = DDP(wrapped_model, device_ids=[device_id], find_unused_parameters=True)
    # MODIFICATION END

    if cfg.compile_model and hasattr(torch, 'compile'):
        if is_main_process: print("Attempting to compile the model...")
        wrapped_model = torch.compile(wrapped_model)

    if is_main_process:
        trainable_total_params = sum(p.numel() for p in wrapped_model.parameters() if p.requires_grad)
        print('Total Trainable Params: ', trainable_total_params)

    trainable_params = [param for param in wrapped_model.parameters() if param.requires_grad]
    optimizer = AdamW(
        trainable_params,
        lr=cfg.learning_rate,
        weight_decay=1e-3,
        eps=1e-6,
        betas=(0.9, 0.95)
    )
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
    lam_ckpt = torch.load(cfg.lam_path, map_location='cpu')['state_dict']
    new_ckpt = {key.replace("lam.", ""): value for key, value in lam_ckpt.items()}
    latent_action_model.load_state_dict(new_ckpt, strict=True)
    
    # 修复：保持latent_action_model为float32类型，避免类型不匹配
    latent_action_model = latent_action_model.to(device_id).eval()
    
    # 输出模型数据类型信息以便调试
    if is_main_process:
        print(f"VLA model dtype: {next(vla.parameters()).dtype}")
        print(f"Latent action model dtype: {next(latent_action_model.parameters()).dtype}")

    dataset_paths = find_all_hdf5(cfg.data_root_dir)
    # MODIFICATION START: Pass is_distributed=True to setup DistributedSampler
    dataloader, stats = load_data_univla(
        dataset_paths, [cfg.camera_names], cfg.batch_size, action_tokenizer, processor,
        window_size=cfg.window_size, min_window_size=cfg.window_size,
        max_window_size=cfg.window_size, image_transform = processor.image_processor.apply_transform,
        cache_path=str(cfg.data_root_dir / 'stats' / 'dataset_stats.pkl'),
        is_distributed=True
    )
    # MODIFICATION END

    # MODIFICATION START: Create eval dataloader only on main process to avoid redundant work
    # eval_dataloader = None
    # if is_main_process:
    #     eval_dataloader = create_eval_dataloader(
    #         dataset_paths, [cfg.camera_names], action_tokenizer, processor,
    #         cfg.window_size, processor.image_processor.apply_transform, cache_path=str(cfg.data_root_dir / 'stats' / 'dataset_stats.pkl')
    #     )
    # MODIFICATION END

    # save stats and key information (only on main process)
    if is_main_process:
        stats_dir = os.path.join(cfg.data_root_dir, 'stats')
        if not os.path.isdir(stats_dir):
            os.makedirs(stats_dir)
        print(f'Saving stats into {stats_dir}...')
        stats_path = os.path.join(stats_dir, f'dataset_stats.pkl')
        with open(stats_path, 'wb') as f:
            pickle.dump(stats, f)
        print(f"Dataset stats: {stats}")
    cfg.stats_path = str(cfg.data_root_dir / 'stats' / 'dataset_stats.pkl')


    # MODIFICATION START: Initialize W&B only on main process
    if is_main_process:
        wandb.init(project=cfg.wandb_project, name=f"ft+{exp_id}")
    # MODIFICATION END

    recent_losses = deque(maxlen=cfg.grad_accumulation_steps)
    recent_action_accuracies = deque(maxlen=cfg.grad_accumulation_steps)
    recent_l1_losses = deque(maxlen=cfg.grad_accumulation_steps)

    # Train!
    # MODIFICATION START: 改进进度条显示，显示实际样本数而不是step数
    total_samples = cfg.max_steps * cfg.batch_size * cfg.grad_accumulation_steps * world_size
    samples_per_step = cfg.batch_size * cfg.grad_accumulation_steps * world_size
    
    if is_main_process:
        print(f"Training config:")
        print(f"  - Total steps: {cfg.max_steps}")
        print(f"  - Batch size per GPU: {cfg.batch_size}")
        print(f"  - Grad accumulation steps: {cfg.grad_accumulation_steps}")
        print(f"  - World size: {world_size}")
        print(f"  - Effective batch size: {samples_per_step}")
        print(f"  - Total samples to process: {total_samples}")

    progress_bar = tqdm.tqdm(total=cfg.max_steps, leave=False, disable=not is_main_process)
    wrapped_model.train()

    if is_main_process:
        wrapped_model.module.training_config = cfg

    optimizer.zero_grad()
    current_step = 0
    done = False
    
    # 优化：添加性能监控
    step_times = deque(maxlen=50)  # 记录最近50个step的时间
    start_time = time.time()
    
    while not done:
        # MODIFICATION START: Set epoch for the sampler to ensure proper shuffling
        # This is important for reproducibility and proper shuffling in distributed training
        if hasattr(dataloader.sampler, 'set_epoch'):
            dataloader.sampler.set_epoch(current_step)
        # MODIFICATION END

        for batch_idx, batch in enumerate(dataloader):
            if current_step >= cfg.max_steps:
                done = True
                break

            step_start_time = time.time()
            
            # 优化：异步数据移动
            with torch.cuda.stream(torch.cuda.Stream()):
                for key in ['pixel_values', 'actions', 'proprio']:
                    if key in batch:
                        if key == 'pixel_values':
                            batch[key] = batch[key].to(torch.bfloat16).to(device_id, non_blocking=True)
                        else:
                            batch[key] = batch[key].to(device_id, non_blocking=True)
                
                # 确保latent action model需要的数据类型正确 - 使用float32
                for key in ['initial_pixel_values', 'target_pixel_values', 'initial_pixel_values_hist', 'target_pixel_values_hist']:
                    if key in batch and batch[key] is not None and len(batch[key]) > 0:
                        batch[key] = batch[key].float().to(device_id, non_blocking=True)
            
            torch.cuda.synchronize()

            # 优化：缓存input_ids处理结果
            try:
                input_ids, labels, attention_mask = process_batch_efficiently(
                    batch, latent_action_model, processor, device_id
                )
            except RuntimeError as e:
                if "out of memory" in str(e):
                    print(f"OOM in batch processing, skipping batch")
                    torch.cuda.empty_cache()
                    continue
                else:
                    raise e

            batch["input_ids"] = input_ids.to(device_id, non_blocking=True)
            batch["attention_mask"] = attention_mask.to(device_id, non_blocking=True)
            batch["labels"] = labels.to(device_id, non_blocking=True)

            try:
                output, act_loss, loss_one_step, latent_action_tokens, pred_action = wrapped_model(batch)
            except RuntimeError as e:
                if "out of memory" in str(e):
                    print(f"OOM in forward pass, skipping batch")
                    torch.cuda.empty_cache()
                    continue
                else:
                    raise e

            loss = act_loss if cfg.freeze_vla else act_loss + output.loss
            normalized_loss = loss / cfg.grad_accumulation_steps

            # 修复：不使用GradScaler，因为它不支持BFloat16
            # 直接使用标准的反向传播和梯度裁剪
            torch.nn.utils.clip_grad_norm_(wrapped_model.parameters(), max_norm=0.3)
            normalized_loss.backward()
            
            if (batch_idx + 1) % cfg.grad_accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad()
                scheduler.step()

            with torch.no_grad():
                # MODIFICATION START: Access logits via .module
                action_logits = output.logits[:, wrapped_model.module.vla.vision_backbone.featurizer.patch_embed.num_patches : -1]
                # MODIFICATION END
                action_preds = action_logits.argmax(dim=2)
                action_gt = batch["labels"][:, 1:].to(action_preds.device)
                mask = action_gt > 32000
                correct_preds = (action_preds == action_gt) & mask
                action_accuracy = correct_preds.sum().float() / mask.sum().float()

            recent_losses.append(loss.item())
            recent_action_accuracies.append(action_accuracy.item())

            if (batch_idx + 1) % cfg.grad_accumulation_steps == 0:
                step_end_time = time.time()
                step_time = step_end_time - step_start_time
                step_times.append(step_time)
                
                # MODIFICATION START: 改进的进度显示和性能监控
                if is_main_process:
                    smoothened_loss = sum(recent_losses) / len(recent_losses)
                    smoothened_action_accuracy = sum(recent_action_accuracies) / len(recent_action_accuracies)
                    
                    # 计算性能指标
                    avg_step_time = sum(step_times) / len(step_times) if step_times else 0
                    samples_per_sec = samples_per_step / avg_step_time if avg_step_time > 0 else 0
                    eta_seconds = (cfg.max_steps - current_step) * avg_step_time if avg_step_time > 0 else 0
                    eta_str = str(datetime.timedelta(seconds=int(eta_seconds)))

                    wandb.log(
                        {
                            "train_loss": smoothened_loss,
                            "action_accuracy": smoothened_action_accuracy,
                            "action_loss": act_loss.item(),
                            "action_loss_1step": loss_one_step.item(),
                            "lr": optimizer.state_dict()['param_groups'][0]['lr'],
                            "vla_loss": output.loss.item() if not cfg.freeze_vla else 0.0,
                            "step_time": step_time,
                            "samples_per_sec": samples_per_sec,
                            "gpu_memory_used": torch.cuda.max_memory_allocated() / 1e9,  # GB
                        },
                        step=current_step,
                    )
                    
                    description = (f"Step {current_step}/{cfg.max_steps} | "
                                 f"Loss: {act_loss.item():.4f} | "
                                 f"Acc: {smoothened_action_accuracy:.4f} | "
                                 f"Speed: {samples_per_sec:.1f} samples/s | "
                                 f"ETA: {eta_str}")
                    progress_bar.set_description(description)
                # MODIFICATION END

                current_step += 1
                progress_bar.update(1)
                step_start_time = time.time()  # 重置计时器

                # 优化：更频繁的内存清理
                if current_step % 50 == 0:
                    gc.collect()
                    torch.cuda.empty_cache()

                # MODIFICATION START: Checkpointing only on the main process
                if is_main_process and current_step > 0 and current_step % cfg.save_steps == 0:
                    print(f"Saving Model Checkpoint for Step {current_step}")
                    model_to_save = wrapped_model.module
                    checkpoint_timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                    checkpoint_dir = Path(run_dir) / f"{checkpoint_timestamp}_step_{current_step}"
                    checkpoint_dir.mkdir(parents=True, exist_ok=True)
                    if not cfg.freeze_vla:
                        processor.save_pretrained(checkpoint_dir)
                        model_to_save.vla.save_pretrained(checkpoint_dir)
                    torch.save(model_to_save.action_decoder.state_dict(), checkpoint_dir / f"action_decoder-{current_step}.pt")
                    if cfg.use_lora:
                        base_vla = AutoModelForVision2Seq.from_pretrained(
                            cfg.vla_path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True
                        )
                        merged_vla = PeftModel.from_pretrained(base_vla, checkpoint_dir).merge_and_unload()
                        merged_path = checkpoint_dir
                        merged_path.mkdir(exist_ok=True)
                        merged_vla.save_pretrained(merged_path)
                # MODIFICATION END

    if is_main_process:
        progress_bar.close()
        print(f"Max step {cfg.max_steps} reached! Stopping training...")
        if wandb.run:
            wandb.finish()

    # MODIFICATION START: Cleanup DDP
    dist.destroy_process_group()
    # MODIFICATION END

if __name__ == "__main__":
    finetune()