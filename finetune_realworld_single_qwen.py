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
import time

import draccus
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torch.nn.utils.rnn import pad_sequence
import tqdm
import pickle
import shutil
from ema_pytorch import EMA
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training, TaskType
from torch.optim import AdamW
from torch.utils.data import DataLoader

from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

import numpy as np

import wandb
from prismatic.vla.datasets.real_world_dataset import find_all_hdf5, load_data_univla

os.environ["TOKENIZERS_PARALLELISM"] = "false"

from prismatic.models.policy.transformer_utils import MAPBlock


@functools.lru_cache(maxsize=1000)
def build_prompt_cached(instruction: str, action_tokens: str, has_history: bool = False, hist_action_tokens: str = ""):
    """缓存提示构建以避免重复计算"""
    if has_history:
        return f"What action should the robot take to {instruction.lower()}? History action {hist_action_tokens}", action_tokens
    else:
        return f"What action should the robot take to {instruction.lower()}?", action_tokens


class ActionDecoder(torch.nn.Module):
    def __init__(self, window_size=38, hidden_dim=512):
        super().__init__()
        self.attn_pool = MAPBlock(n_latents=1, vis_dim=3584, embed_dim=hidden_dim, n_heads=hidden_dim // 64)
        self.proprio_proj = nn.Sequential(
            nn.Linear(8, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, window_size * 8),
        )
        
        # Temporal aggregation
        self.temporal_size = 38
        self.temporal_mask = torch.flip(torch.triu(torch.ones(self.temporal_size, self.temporal_size, dtype=torch.bool)), dims=[1]).numpy()
        self.action_buffer = np.zeros((self.temporal_mask.shape[0], self.temporal_mask.shape[0], 8))
        self.action_buffer_mask = np.zeros((self.temporal_mask.shape[0], self.temporal_mask.shape[0]), dtype=np.bool_)
        balancing_factor = 0.1
        self.temporal_weights = np.array([np.exp(-1 * balancing_factor * i) for i in range(self.temporal_size)])[:, None]

    def forward(self, visual_embed, proprio):
        with torch.cuda.amp.autocast(enabled=False):
            proprio = self.proprio_proj(proprio)
            pooled_tokens = self.attn_pool(visual_embed)
            action = self.proj(torch.cat([pooled_tokens, proprio], dim=-1))
        return action

    def reset(self):
        self.action_buffer = np.zeros((self.temporal_mask.shape[0], self.temporal_mask.shape[0], 8))
        self.action_buffer_mask = np.zeros((self.temporal_mask.shape[0], self.temporal_mask.shape[0]), dtype=np.bool_)

    def mix_action(self, action):
        pred_action = np.array(action.tolist())
        self.action_buffer[1:, :, :] = self.action_buffer[:-1, :, :]
        self.action_buffer_mask[1:, :] = self.action_buffer_mask[:-1, :]
        self.action_buffer[:, :-1, :] = self.action_buffer[:, 1:, :]
        self.action_buffer_mask[:, :-1] = self.action_buffer_mask[:, 1:]
        self.action_buffer_mask = self.action_buffer_mask * self.temporal_mask
        self.action_buffer[0] = pred_action
        self.action_buffer_mask[0] = np.array([True] * self.temporal_mask.shape[0], dtype=np.bool_)
        
        weighted = self.action_buffer[:, 0, :] * (self.action_buffer_mask[:, 0:1] * self.temporal_weights)
        denom = np.sum(self.action_buffer_mask[:, 0:1] * self.temporal_weights)
        if denom == 0:
            action_prediction = np.zeros((8,), dtype=float)
        else:
            action_prediction = np.sum(weighted, axis=0) / denom
        action_prediction = np.nan_to_num(action_prediction, nan=0.0, posinf=0.0, neginf=0.0)
        return action_prediction


class Wrapped_Model(torch.nn.Module):
    def __init__(self, vla, freeze_vla=False, window_size=38):
        super().__init__()
        self.vla = vla
        self.window_size = window_size
        self.action_decoder = ActionDecoder(window_size=window_size)

        if freeze_vla:
            self.vla.requires_grad_(False)
            self.vla.eval()

    def forward(self, batch, train=True):
        if hasattr(self.vla, 'training') and not self.vla.training:
            with torch.no_grad():
                vla_output = self.vla.thinker(**batch["qwen_inputs"], output_hidden_states=True)
        else:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                vla_output = self.vla.thinker(**batch["qwen_inputs"], output_hidden_states=True)

        loss, loss_one_step, pred_action = self.action_decoder_forward(batch, vla_output, train)
        return vla_output, loss, loss_one_step, pred_action

    def action_decoder_forward(self, batch, slow_output, train=True):
        device = slow_output.hidden_states[-1].device
        visual_embed = slow_output.hidden_states[-1].to(torch.float)
        proprio = batch['proprio'].float()

        pred_action = self.action_decoder(visual_embed=visual_embed, proprio=proprio).reshape(-1, self.window_size, 8)

        # 直接返回pred_action chunk，不使用mix_action
        pred_action_output = pred_action.clone()  # 用于输出的action chunk

        loss = torch.nn.functional.smooth_l1_loss(pred_action, batch['actions'], reduction='none', beta=0.1)
        loss_one_step = loss[:, 0].mean()
        loss = loss.mean()

        return loss, loss_one_step, pred_action_output


class BatchCache:
    def __init__(self, max_size=100):
        self.cache = {}
        self.max_size = max_size
        
    def get_key(self, batch):
        return hash(tuple(batch['instructions']))
    
    def get(self, key):
        return self.cache.get(key)
    
    def set(self, key, value):
        if len(self.cache) >= self.max_size:
            oldest_key = next(iter(self.cache))
            del self.cache[oldest_key]
        self.cache[key] = value


batch_cache = BatchCache()


def process_batch_efficiently(batch, latent_action_model, processor, device):
    cache_key = batch_cache.get_key(batch)
    cached_result = batch_cache.get(cache_key)
    
    if cached_result is not None:
        qwen_inputs_list = [item.to(device) for item in cached_result]
        return qwen_inputs_list
    
    batch_size = batch["initial_pixel_values"].shape[0]
    initial_images = batch["initial_pixel_values"].to(device).float()
    target_images = batch["target_pixel_values"].to(device).float()

    with torch.no_grad():
        video = torch.stack([initial_images, target_images], dim=1)
        
        chunk_size = min(4, batch_size)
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
                    print(f"OOM in latent encoding, processing individually...")
                    for j in range(video_chunk.shape[0]):
                        single_video = video_chunk[j:j+1]
                        single_latent = latent_action_model.vq_encode(single_video)['indices']
                        if single_latent.dim() > 2:
                            single_latent = single_latent.squeeze()
                        latent_action_idx_batch.append(single_latent.unsqueeze(0))
                else:
                    raise e
        
        if len(latent_action_idx_batch) > 1:
            latent_action_idx_batch = torch.cat(latent_action_idx_batch, dim=0)
        else:
            latent_action_idx_batch = latent_action_idx_batch[0]

        latent_action_idx_history = None
        if len(batch["initial_pixel_values_hist"]) > 1:
            hist_initial = batch["initial_pixel_values_hist"].to(device).float()
            hist_target = batch["target_pixel_values_hist"].to(device).float()
            hist_video = torch.stack([hist_initial, hist_target], dim=1)
            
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
                        raise e
            
            if len(latent_action_idx_history_list) > 1:
                latent_action_idx_history = torch.cat(latent_action_idx_history_list, dim=0)
            else:
                latent_action_idx_history = latent_action_idx_history_list[0]

    hist_idx = 0
    qwen_inputs_list = []
    
    if latent_action_idx_batch.dim() == 1:
        latent_action_idx_batch = latent_action_idx_batch.unsqueeze(0)
    
    for idx in range(batch_size):
        if idx < latent_action_idx_batch.shape[0]:
            latent_action_idx = latent_action_idx_batch[idx]
            action_vocab = [f'<ACT_{i.item()}>' for i in latent_action_idx]
            action_tokens = ''.join(action_vocab)
        else:
            action_tokens = '<ACT_0>' * 32
        
        has_history = latent_action_idx_history is not None and batch['with_hist'][idx]
        hist_action_tokens = ""
        
        if has_history and hist_idx < latent_action_idx_history.shape[0]:
            hist_vocab = [f'<ACT_{i.item()}>' for i in latent_action_idx_history[hist_idx]]
            hist_action_tokens = ''.join(hist_vocab)
            hist_idx += 1
        
        input_prompt, action_tokens_final = build_prompt_cached(
            batch['instructions'][idx], 
            action_tokens, 
            has_history, 
            hist_action_tokens
        )
        
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": batch['images'][idx]},
                    {"type": "audio", "audio": batch['audio'][idx]},
                    {"type": "text", "text": input_prompt},
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": action_tokens_final}]
            }
        ]

        text_prompt = processor.apply_chat_template(
            conversation, add_generation_prompt=False, tokenize=False
        )

        qwen_inputs = processor(
            text=text_prompt,
            images=batch['images'][idx],
            audio=batch['audio'][idx],
            return_tensors="pt", 
            padding=True, 
            use_audio_in_video=False
        )
        qwen_inputs = qwen_inputs.to(device)

        labels = qwen_inputs.input_ids.clone()
        labels[:, :-(len(action_vocab) + 2)] = -100
        qwen_inputs['labels'] = labels
        qwen_inputs_list.append(qwen_inputs)

    batch_cache.set(cache_key, qwen_inputs_list)
    return qwen_inputs_list


def merge_qwen_inputs_batch(qwen_inputs_list, processor, device):
    """
    合并多个qwen_inputs字典成一个批次的输入字典
    """
    batch_qwen_inputs = {}

    all_keys = set()
    for qwen_input in qwen_inputs_list:
        all_keys.update(qwen_input.keys())

    for key in all_keys:
        if key in qwen_inputs_list[0]:
            tensors = []
            for qwen_input in qwen_inputs_list:
                if key in qwen_input:
                    tensor = qwen_input[key]
                    if tensor.dim() == 1:
                        tensor = tensor.unsqueeze(0)
                    tensors.append(tensor)

            if tensors:
                if key == "pixel_values":
                    batch_qwen_inputs[key] = torch.cat(tensors, dim=0)
                elif key in ["input_ids", "attention_mask"]:
                    max_len = max(t.size(-1) for t in tensors)
                    padded_tensors = []
                    for tensor in tensors:
                        if tensor.size(-1) < max_len:
                            pad_len = max_len - tensor.size(-1)
                            pad_value = processor.tokenizer.pad_token_id if key == "input_ids" else 0
                            pad_shape = list(tensor.shape)
                            pad_shape[-1] = pad_len
                            padding = torch.full(pad_shape, pad_value, dtype=tensor.dtype, device=tensor.device)
                            tensor = torch.cat([tensor, padding], dim=-1)
                        padded_tensors.append(tensor)
                    batch_qwen_inputs[key] = torch.cat(padded_tensors, dim=0)
                elif key == "labels":
                    max_len = max(t.size(-1) for t in tensors)
                    padded_tensors = []
                    for tensor in tensors:
                        if tensor.size(-1) < max_len:
                            pad_len = max_len - tensor.size(-1)
                            pad_shape = list(tensor.shape)
                            pad_shape[-1] = pad_len
                            padding = torch.full(pad_shape, -100, dtype=tensor.dtype, device=tensor.device)
                            tensor = torch.cat([tensor, padding], dim=-1)
                        padded_tensors.append(tensor)
                    batch_qwen_inputs[key] = torch.cat(padded_tensors, dim=0)
                elif key == "image_grid_thw":
                    batch_qwen_inputs[key] = torch.cat(tensors, dim=0)
                else:
                    try:
                        batch_qwen_inputs[key] = torch.cat(tensors, dim=0)
                    except:
                        batch_qwen_inputs[key] = tensors[0]

    for key in batch_qwen_inputs:
        if isinstance(batch_qwen_inputs[key], torch.Tensor):
            if key == "pixel_values" or key == "input_features":
                batch_qwen_inputs[key] = batch_qwen_inputs[key].to(torch.bfloat16).to(device)
            elif key == "feature_attention_mask":
                batch_qwen_inputs[key] = batch_qwen_inputs[key].to(torch.int32).to(device)
            else:
                batch_qwen_inputs[key] = batch_qwen_inputs[key].to(torch.int64).to(device)

    return batch_qwen_inputs


def load_action_decoder_checkpoint(action_decoder, checkpoint_path, device):
    """
    加载 action_decoder 检查点
    
    Args:
        action_decoder: ActionDecoder 模型实例
        checkpoint_path: 检查点文件路径
        device: 目标设备
    
    Returns:
        bool: 加载是否成功
    """
    try:
        raw = torch.load(checkpoint_path, map_location=device)
        ckpt = raw.get("state_dict", raw) if isinstance(raw, dict) else raw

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
    data_root_dir: Path = Path("white_bottle_cls_filtered_cp")
    vla_path: str = "Qwen2.5-Omni/Qwen/Qwen2.5-Omni-7B_action"
    lam_path: str = "qwbu/univla-latent-action-model/lam-stage-2.ckpt"
    action_decoder_path: Optional[str] = ""
    resume_from_checkpoint: bool = True
    dataset_name: str = "real_world"
    run_root_dir: Path = Path("real_world_log")
    adapter_tmp_dir: Path = Path("adapter-tmp")

    # Fine-tuning Parameters
    batch_size: int = 2
    max_steps: int = 10000
    save_steps: int = 1
    learning_rate: float = 3.5e-4
    lr_scheduler_steps: int = 2000
    lr_gamma: float = 2.0/3.0
    grad_accumulation_steps: int = 1
    image_aug: bool = False
    shuffle_buffer_size: int = 100_00
    save_latest_checkpoint_only: bool = True
    
    # 新增：性能优化选项
    gradient_checkpointing: bool = False
    compile_model: bool = False
    
    # LAM setting
    codebook_size: int = 16
    lam_model_dim: int = 768
    lam_latent_dim: int = 128
    lam_num_latents: int = 32
    lam_patch_size: int = 14
    lam_enc_blocks: int = 12
    lam_dec_blocks: int = 12
    lam_num_heads: int = 12
    window_size: int = 38

    freeze_vla: bool = False
    # LoRA Arguments
    use_lora: bool = True
    lora_rank: int = 32
    lora_dropout: float = 0.0
    use_quantization: bool = False

    # hdf5 data config
    camera_names: str = "cam_high_rgb"

    # Tracking Parameters
    wandb_project: str = "fientune-real-world"
    wandb_entity: str = "opendrivelab"
    run_id_note: Optional[str] = None
    stats_path: str = None


def extend_qwen_model():
    """为 Qwen2_5OmniForConditionalGeneration 添加缺失的方法"""
    
    def get_input_embeddings(self):
        return self.thinker.model.embed_tokens
    
    def set_input_embeddings(self, value):
        self.thinker.model.embed_tokens = value

    Qwen2_5OmniForConditionalGeneration.get_input_embeddings = get_input_embeddings
    Qwen2_5OmniForConditionalGeneration.set_input_embeddings = set_input_embeddings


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
    
    # 用于wandb的完整名称
    full_exp_id = f"{timestamp}_{exp_id}"
    # Start =>> Build Directories
    # 修改：run_dir仅使用时间戳
    run_dir = cfg.run_root_dir / timestamp
    adapter_dir = cfg.adapter_tmp_dir / full_exp_id  # adapter使用完整ID
    os.makedirs(run_dir, exist_ok=True)

    # 复制训练脚本到run_dir
    script_path = __file__
    if os.path.exists(script_path):
        try:
            shutil.copy(script_path, run_dir / "finetune_realworld_single_qwen.py")
            print(f"Copied training script to: {run_dir / 'finetune_realworld_single_qwen.py'}")
        except Exception as e:
            print(f"Failed to copy training script: {e}")
    
    # 定义触发保存的文件路径
    save_trigger_file = Path("save_ckpt.txt")
    print(f"Manual checkpoint save can be triggered by creating: {save_trigger_file.absolute()}")

    # Quantization Config =>> only if LoRA fine-tuning
    quantization_config = None
    if cfg.use_quantization:
        assert cfg.use_lora, "Quantized training only supported for LoRA fine-tuning!"
        from transformers import BitsAndBytesConfig
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4"
        )

    # ========================
    vla = Qwen2_5OmniForConditionalGeneration.from_pretrained(cfg.vla_path,
                                                              torch_dtype=torch.bfloat16,
                                                              quantization_config=quantization_config,
                                                              low_cpu_mem_usage=True,
                                                              trust_remote_code=True
                                                              )
    vla.disable_talker()

    extend_qwen_model()

    processor = Qwen2_5OmniProcessor.from_pretrained(cfg.vla_path, trust_remote_code=True)

    # Device Placement
    if cfg.use_quantization:
        vla = prepare_model_for_kbit_training(vla)
    else:
        vla = vla.to(device)

    # 优化：仅在非LoRA训练时启用梯度检查点
    if cfg.gradient_checkpointing and not cfg.use_lora and hasattr(vla, 'gradient_checkpointing_enable'):
        vla.gradient_checkpointing_enable()

    # [LoRA] Wrap Model w/ PEFT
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
    # action_tokenizer = ActionTokenizer(processor.tokenizer)
    wrapped_model = Wrapped_Model(vla = vla, freeze_vla = cfg.freeze_vla, window_size=cfg.window_size).to(device)

    # 打印模型结构
    print("\n" + "="*100)
    print("MODEL ARCHITECTURE")
    print("="*100)
    print(wrapped_model)
    print("\n" + "="*100)

    # 保存到文件
    model_structure_file = run_dir / "model_structure.txt"
    with open(model_structure_file, 'w') as f:
        f.write(str(wrapped_model))
    print(f"Model structure saved to: {model_structure_file}\n")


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
        should_compile = True
        
        if torch.cuda.get_device_capability()[0] < 8:
            print("GPU compute capability < 8.0, skipping compilation for stability")
            should_compile = False
        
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
    
    trainable_total_params = sum(p.numel() for p in wrapped_model.parameters() if p.requires_grad)
    print('Total Trainable Params: ', trainable_total_params)
    
    # Create Optimizer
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

    print(f"VLA model dtype: {next(vla.parameters()).dtype}")
    print(f"Latent action model dtype: {next(latent_action_model.parameters()).dtype}")

    dataset_paths = find_all_hdf5(cfg.data_root_dir)
    frame_sampling_weights = [
        {"range": (0.0, 0.3), "weight": 0.3},
        {"range": (0.3, 0.7), "weight": 0.3},
        {"range": (0.7, 1.0), "weight": 0.4}
    ]
    dataloader, stats = load_data_univla(
        dataset_paths, [cfg.camera_names], cfg.batch_size, processor,
        window_size=cfg.window_size, min_window_size=cfg.window_size,
        max_window_size=cfg.window_size, 
        cache_path=str(cfg.data_root_dir / 'stats' / 'dataset_stats.pkl'),
        frame_sampling_weights=frame_sampling_weights,
        enable_audio_overlay=False,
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
    cfg.stats_path = str(cfg.data_root_dir / 'stats' / 'dataset_stats.pkl')

    # Initialize Logging =>> W&B
    wandb.init(project=cfg.wandb_project, name=f"ft+{full_exp_id}",
               mode="offline" 
               )

    # Deque to store recent train metrics
    recent_losses = deque(maxlen=cfg.grad_accumulation_steps)
    recent_action_accuracies = deque(maxlen=cfg.grad_accumulation_steps)

    total_samples = cfg.max_steps * cfg.batch_size * cfg.grad_accumulation_steps
    samples_per_step = cfg.batch_size * cfg.grad_accumulation_steps
    
    print(f"Training config:")
    print(f"  - Total steps: {cfg.max_steps}")
    print(f"  - Batch size per GPU: {cfg.batch_size}")
    print(f"  - Grad accumulation steps: {cfg.grad_accumulation_steps}")
    print(f"  - Effective batch size: {samples_per_step}")
    print(f"  - Total samples to process: {total_samples}")

    with tqdm.tqdm(total=cfg.max_steps, leave=False) as progress:
        wrapped_model.train()
        wrapped_model.training_config = cfg
        optimizer.zero_grad()
        current_step = 0
        
        step_times = deque(maxlen=50)
        start_time = time.time()
        
        while current_step < cfg.max_steps:
            for batch_idx, batch in enumerate(dataloader):

                step_start_time = time.time()
                
                with torch.cuda.stream(torch.cuda.Stream()):
                    for key in ['actions', 'proprio']:
                        if key in batch:
                            batch[key] = batch[key].to(device, non_blocking=True)
                    
                    for key in ['initial_pixel_values', 'target_pixel_values', 'initial_pixel_values_hist', 'target_pixel_values_hist']:
                        if key in batch and batch[key] is not None and len(batch[key]) > 0:
                            batch[key] = batch[key].float().to(device, non_blocking=True)
                
                torch.cuda.synchronize()

                try:
                    qwen_inputs_list = process_batch_efficiently(
                        batch, latent_action_model, processor, device
                    )
                    
                    batch_qwen_inputs = merge_qwen_inputs_batch(
                        qwen_inputs_list, processor, device
                    )
                except RuntimeError as e:
                    if "out of memory" in str(e):
                        print(f"OOM in batch processing, skipping batch")
                        torch.cuda.empty_cache()
                        continue
                    else:
                        raise e

                batch["qwen_inputs"] = batch_qwen_inputs

                try:
                    output, act_loss, loss_one_step, pred_action = wrapped_model(batch)
                except RuntimeError as e:
                    if "out of memory" in str(e):
                        print(f"OOM in forward pass, skipping batch")
                        torch.cuda.empty_cache()
                        continue
                    else:
                        raise e

                loss = act_loss if cfg.freeze_vla else act_loss + output.loss
                normalized_loss = loss / cfg.grad_accumulation_steps

                torch.nn.utils.clip_grad_norm_(wrapped_model.parameters(), max_norm=0.3)
                normalized_loss.backward()

                with torch.no_grad():
                    # 修改准确率计算方式，使用预测和真值的action chunk进行比较
                    
                    # 获取预测的action chunk和真值action chunk
                    pred_action_chunk = pred_action  # shape: [batch_size, window_size, 8]
                    gt_action_chunk = batch['actions']  # shape: [batch_size, window_size, 8]
                    
                    # 计算每个动作维度的平均绝对误差
                    action_mae = torch.abs(pred_action_chunk - gt_action_chunk).mean(dim=-1)  # [batch_size, window_size]
                    
                    # 设置准确率阈值（可以根据需要调整）
                    accuracy_threshold = 0.05  # 在归一化空间中的阈值
                    
                    # 计算准确率：MAE小于阈值的比例
                    action_accuracy = (action_mae < accuracy_threshold).float().mean()
                    
                    # 也可以计算第一步的准确率（更关注即时动作）
                    first_step_accuracy = (action_mae[:, 0] < accuracy_threshold).float().mean()

                recent_losses.append(loss.item())
                recent_action_accuracies.append(action_accuracy.item())

                if (batch_idx + 1) % cfg.grad_accumulation_steps == 0:
                    optimizer.step()
                    optimizer.zero_grad()
                    scheduler.step()
                    current_step += 1
                    
                    step_end_time = time.time()
                    step_time = step_end_time - step_start_time
                    step_times.append(step_time)
                    
                    smoothened_loss = sum(recent_losses) / len(recent_losses)
                    smoothened_action_accuracy = sum(recent_action_accuracies) / len(recent_action_accuracies)
                    
                    avg_step_time = sum(step_times) / len(step_times) if step_times else 0
                    samples_per_sec = samples_per_step / avg_step_time if avg_step_time > 0 else 0
                    eta_seconds = (cfg.max_steps - current_step) * avg_step_time if avg_step_time > 0 else 0
                    eta_str = str(datetime.timedelta(seconds=int(eta_seconds)))

                    wandb.log(
                        {
                            "train_loss": smoothened_loss,
                            "action_accuracy": smoothened_action_accuracy,
                            "first_step_accuracy": first_step_accuracy.item(),
                            "action_loss": act_loss.item(),
                            "action_loss_1step": loss_one_step.item(),
                            "lr": optimizer.state_dict()['param_groups'][0]['lr'],
                            "vla_loss": output.loss.item() if not cfg.freeze_vla else 0.0,
                            "step_time": step_time,
                            "samples_per_sec": samples_per_sec,
                            "gpu_memory_used": torch.cuda.max_memory_allocated() / 1e9,
                        },
                        step=current_step,
                    )
                    
                    description = (f"Step {current_step}/{cfg.max_steps} | "
                                 f"Loss: {act_loss.item():.4f} | "
                                 f"Acc: {smoothened_action_accuracy:.4f} | "
                                 f"Speed: {samples_per_sec:.1f} samples/s | "
                                 f"ETA: {eta_str}")
                    progress.set_description(description)

                    progress.update()

                    if current_step % 50 == 0:
                        gc.collect()
                        torch.cuda.empty_cache()

                    # 检查是否需要手动触发保存
                    manual_save_triggered = False
                    if save_trigger_file.exists():
                        print(f"\n[Manual Save] Detected {save_trigger_file}, triggering checkpoint save at step {current_step}...")
                        manual_save_triggered = True
                        try:
                            save_trigger_file.unlink()  # 删除触发文件
                            print(f"[Manual Save] Removed trigger file: {save_trigger_file}")
                        except Exception as e:
                            print(f"[Manual Save] Failed to remove trigger file: {e}")

                    # 定期保存或手动触发保存
                    if current_step > 0 and (current_step % cfg.save_steps == 0 or manual_save_triggered):
                        save_reason = "Manual Trigger" if manual_save_triggered else "Regular Interval"
                        print(f"Saving Model Checkpoint for Step {current_step} ({save_reason})")

                        checkpoint_timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                        # checkpoint文件夹使用: 时间戳_step_步数
                        checkpoint_dir = Path(run_dir) / f"{checkpoint_timestamp}_step_{current_step}"
                        checkpoint_dir.mkdir(parents=True, exist_ok=True)
                        
                        if cfg.use_lora:
                            # 先保存 LoRA adapter (使用完整exp_id以便区分不同训练)
                            adapter_save_dir = str(cfg.adapter_tmp_dir / full_exp_id) + f"/{checkpoint_timestamp}_step_{current_step}"
                            wrapped_model.vla.save_pretrained(adapter_save_dir)
                            
                            print("Loading base model for merging...")
                            base_vla = Qwen2_5OmniForConditionalGeneration.from_pretrained(
                                cfg.vla_path,
                                torch_dtype=torch.bfloat16,
                                low_cpu_mem_usage=True,
                                trust_remote_code=True
                            )
                            base_vla.disable_talker()

                            print("Merging LoRA weights...")
                            peft_model = PeftModel.from_pretrained(base_vla, adapter_save_dir)
                            merged_vla = peft_model.merge_and_unload()
                            
                            # 彻底清理 PEFT 相关属性
                            print("Cleaning PEFT attributes...")
                            peft_attrs = [
                                'peft_config', '_hf_peft_config_loaded', 'peft_type',
                                'modules_to_save', 'base_model', 'active_adapter',
                                'active_adapters', '_is_peft_model'
                            ]
                            for attr in peft_attrs:
                                if hasattr(merged_vla, attr):
                                    try:
                                        delattr(merged_vla, attr)
                                        print(f"  Removed attribute: {attr}")
                                    except Exception as e:
                                        print(f"  Failed to remove {attr}: {e}")
                            
                            # 检查 config 中的 PEFT 相关配置
                            if hasattr(merged_vla, 'config'):
                                config_peft_attrs = ['peft_type', 'auto_mapping']
                                for attr in config_peft_attrs:
                                    if hasattr(merged_vla.config, attr):
                                        try:
                                            delattr(merged_vla.config, attr)
                                            print(f"  Removed config attribute: {attr}")
                                        except Exception as e:
                                            print(f"  Failed to remove config {attr}: {e}")
                            
                            checkpoint_dir = Path(run_dir) / f"{checkpoint_timestamp}_step_{current_step}"
                            checkpoint_dir.mkdir(parents=True, exist_ok=True)
                            
                            # 尝试直接保存
                            try:
                                print("Attempting to save merged model...")
                                processor.save_pretrained(checkpoint_dir)
                                merged_vla.save_pretrained(
                                    checkpoint_dir, 
                                    safe_serialization=True,
                                    max_shard_size="5GB"
                                )
                                print("Successfully saved merged model directly")
                                save_success = True
                            except Exception as e:
                                print(f"Direct save failed: {e}")
                                print("Trying alternative method: saving via state_dict...")
                                save_success = False
                            
                            # 如果直接保存失败,使用方法2
                            if not save_success:
                                try:
                                    # 重新加载干净的基础模型
                                    clean_vla = Qwen2_5OmniForConditionalGeneration.from_pretrained(
                                        cfg.vla_path,
                                        torch_dtype=torch.bfloat16,
                                        low_cpu_mem_usage=True,
                                        trust_remote_code=True
                                    )
                                    clean_vla.disable_talker()
                                    
                                    # 加载合并后的权重
                                    print("Loading merged state dict into clean model...")
                                    clean_vla.load_state_dict(merged_vla.state_dict(), strict=True)
                                    
                                    # 保存干净的模型
                                    processor.save_pretrained(checkpoint_dir)
                                    clean_vla.save_pretrained(
                                        checkpoint_dir,
                                        safe_serialization=True,
                                        max_shard_size="5GB"
                                    )
                                    
                                    del clean_vla
                                    print("Successfully saved using state_dict method")
                                except Exception as e2:
                                    print(f"Alternative save method also failed: {e2}")
                                    raise
                            
                            # 保存 action_decoder
                            torch.save(wrapped_model.action_decoder.state_dict(), 
                                     checkpoint_dir / f"action_decoder-{current_step}.pt")
                            
                            # 清理临时变量
                            del base_vla, peft_model, merged_vla
                            gc.collect()
                            torch.cuda.empty_cache()
                            
                            # 如果只保留最新检查点,删除 adapter 临 临时目录
                            if cfg.save_latest_checkpoint_only:
                                try:
                                    shutil.rmtree(adapter_save_dir)
                                    print(f"Removed adapter dir: {adapter_save_dir}")
                                except Exception as e:
                                    print(f"Failed to remove adapter dir {adapter_save_dir}: {e}")
                        else:
                            # 非 LoRA 模式直接保存
                            checkpoint_dir = Path(run_dir) / f"{checkpoint_timestamp}_step_{current_step}"
                            checkpoint_dir.mkdir(parents=True, exist_ok=True)
                            
                            processor.save_pretrained(checkpoint_dir)
                            wrapped_model.vla.save_pretrained(checkpoint_dir, safe_serialization=True)
                            torch.save(wrapped_model.action_decoder.state_dict(), 
                                     checkpoint_dir / f"action_decoder-{current_step}.pt")

                        # 复制 spk_dict.pt（如果存在）
                        spk_dict_path = "Qwen2.5-Omni/Qwen/Qwen2.5-Omni-7B_action/spk_dict.pt"
                        try:
                            if os.path.exists(spk_dict_path):
                                shutil.copy(spk_dict_path, os.path.join(checkpoint_dir, "spk_dict.pt"))
                                print(f"Copied spk_dict.pt to checkpoint: {checkpoint_dir}")
                            else:
                                print(f"spk_dict.pt not found at {spk_dict_path}, skipping copy.")
                        except Exception as e:
                            print(f"Failed to copy spk_dict.pt: {e}")
                        
                        print(f"Saved Model Checkpoint for Step {current_step} at: {checkpoint_dir}")

                    # Stop training when max_steps is reached
                    if current_step >= cfg.max_steps:
                        print(f"Max step {cfg.max_steps} reached! Stopping training...")
                        wandb.finish()
                        return

                step_start_time = time.time()


if __name__ == "__main__":
    finetune()
