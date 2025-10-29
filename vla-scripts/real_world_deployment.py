from typing import Optional, Sequence
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import time
import json
import torch
print(f"Available GPUs: {torch.cuda.device_count()}")
for i in range(torch.cuda.device_count()):
    print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
import torch.nn as nn
import cv2
import numpy as np
from PIL import Image

from transformers import AutoConfig, AutoImageProcessor, AutoModelForVision2Seq, AutoProcessor
from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor

from torchvision import transforms

# Initialize important constants and pretty-printing mode in NumPy.
ACTION_DIM = 16
DATE = time.strftime("%Y_%m_%d")
DATE_TIME = time.strftime("%Y_%m_%d-%H_%M_%S")
DEVICE = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
np.set_printoptions(formatter={"float": lambda x: "{0:0.3f}".format(x)})

# Initialize UniVLA model
def get_vla(pretrained_checkpoint: str):
    """Loads and returns a VLA model from checkpoint."""
    # Load VLA checkpoint.
    print("[*] Instantiating Pretrained VLA model")
    print("[*] Loading in BF16 with Flash-Attention Enabled")

    AutoConfig.register("openvla", OpenVLAConfig)
    AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor)
    AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
    AutoModelForVision2Seq.register(OpenVLAConfig, OpenVLAForActionPrediction)

    vla = AutoModelForVision2Seq.from_pretrained(
        pretrained_checkpoint,
        attn_implementation="flash_attention_2",
        torch_dtype=torch.bfloat16,
        load_in_8bit=False,
        load_in_4bit=False,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )

    # Load dataset stats used during finetuning (for action un-normalization).
    dataset_statistics_path = os.path.join(pretrained_checkpoint, "dataset_statistics.json")
    if os.path.isfile(dataset_statistics_path):
        with open(dataset_statistics_path, "r") as f:
            norm_stats = json.load(f)
        vla.norm_stats = norm_stats
    else:
        print(
            "WARNING: No local dataset_statistics.json file found for current checkpoint.\n"
            "You can ignore this if you are loading the base VLA (i.e. not fine-tuned) checkpoint."
            "Otherwise, you may run into errors when trying to call `predict_action()` due to an absent `unnorm_key`."
        )

    return vla


def get_processor(pretrained_checkpoint: str):
    """Get VLA model's Hugging Face processor."""
    processor = AutoProcessor.from_pretrained(pretrained_checkpoint, trust_remote_code=True)
    return processor

from prismatic.models.policy.transformer_utils import MAPBlock


class ActionDecoderHead(torch.nn.Module):
    def __init__(self, window_size = 5):
        super().__init__()
        self.attn_pool = MAPBlock(n_latents = 1, vis_dim = 4096, embed_dim = 512, n_heads = 8)
        self.visual_pool = MAPBlock(n_latents = 1, vis_dim = 4096, embed_dim = 512, n_heads = 8)

        self.proprio_proj = nn.Sequential(
                                nn.Linear(16, 512), 
                                nn.GELU(),
                                nn.Linear(512, 512)
                            )

        self.proj = nn.Sequential(
                                nn.Linear(1024, 16 * window_size),
                                # nn.Tanh(),
                    )

    def forward(self, latent_action_tokens, visual_embed, proprio=None):

        latent_action_tokens = latent_action_tokens[:, -4:]

        proprio = self.proprio_proj(proprio)
        visual_embed = self.visual_pool(visual_embed)
        action = self.proj(torch.cat([self.attn_pool(latent_action_tokens, init_embed=visual_embed), proprio], dim=-1))
        
        return action


class ActionDecoder(nn.Module):
    def __init__(self, window_size: int = 5, temporal_size: int = 8):
        super().__init__()
        self.net = ActionDecoderHead(window_size=window_size)
        self.window_size = window_size
        self.temporal_size = temporal_size

        # temporal_mask: upper triangular flipped so older predictions are masked appropriately
        self.temporal_mask = torch.flip(torch.triu(torch.ones(self.temporal_size, self.temporal_size, dtype=torch.bool)), dims=[1]).numpy()

        # buffers for temporal ensembling
        self.action_buffer = np.zeros((self.temporal_size, self.temporal_size, ACTION_DIM))
        self.action_buffer_mask = np.zeros((self.temporal_size, self.temporal_size), dtype=np.bool_)

        # Action chunking with temporal aggregation
        balancing_factor = 0.1
        self.temporal_weights = np.array([np.exp(-1 * balancing_factor * i) for i in range(self.temporal_size)])[:, None]

    def reset(self):
        self.action_buffer.fill(0)
        self.action_buffer_mask.fill(False)

    def forward(self, latent_actions, visual_embed, proprio=None):
        # Forward action decoder
        # NOTE: We take the last part of latent_actions in the head; head itself slices further
        pred_action = self.net(latent_actions.to(torch.float), visual_embed.to(torch.float), proprio)
        pred_action = pred_action.reshape(-1, self.window_size, ACTION_DIM)[:, self.window_size - self.temporal_size:]
        pred_action = np.array(pred_action.tolist())

        # Shift action buffer (temporal dimension)
        self.action_buffer[1:, :, :] = self.action_buffer[:-1, :, :]
        self.action_buffer_mask[1:, :] = self.action_buffer_mask[:-1, :]
        self.action_buffer[:, :-1, :] = self.action_buffer[:, 1:, :]
        self.action_buffer_mask[:, :-1] = self.action_buffer_mask[:, 1:]
        self.action_buffer_mask = self.action_buffer_mask * self.temporal_mask

        # Add new predictions to buffer
        self.action_buffer[0] = pred_action
        self.action_buffer_mask[0] = np.array([True] * self.temporal_mask.shape[0], dtype=np.bool_)

        # Ensemble temporally to predict action
        weighted = self.action_buffer[:, 0, :] * (self.action_buffer_mask[:, 0:1] * self.temporal_weights)
        denom = np.sum(self.action_buffer_mask[:, 0:1] * self.temporal_weights)
        if denom == 0:
            action_prediction = np.zeros((ACTION_DIM,))
        else:
            action_prediction = np.sum(weighted, axis=0) / denom

        return action_prediction


class UniVLAInference:
    def __init__(
        self,
        saved_model_path: str = "checkpoint/univla-7b",
        decoder_path: str = "checkpoint/univla-7b/action_decoder.pt",
        unnorm_key: Optional[str] = None,
        horizon: int = 1,
        pred_action_horizon: int = 8,
        exec_horizon: int = 1,
        image_size: list[int] = [224, 224],
        action_scale: float = 1.0,
    ) -> None:
        os.environ["TOKENIZERS_PARALLELISM"] = "false"

        # Load model
        self.vla = get_vla(saved_model_path).cuda()
        self.processor = get_processor(saved_model_path)

        # Load action decoder
        self.action_decoder = ActionDecoder(window_size = pred_action_horizon)
        # load with map_location to CPU first to avoid device mismatches
        ckpt = torch.load(decoder_path, map_location="cpu")
        try:
            self.action_decoder.net.load_state_dict(ckpt)
        except Exception:
            # try loading state dict under a nested key (common pattern)
            if isinstance(ckpt, dict) and "state_dict" in ckpt:
                self.action_decoder.net.load_state_dict(ckpt["state_dict"])
            else:
                # last resort: try strict=False
                self.action_decoder.net.load_state_dict(ckpt, strict=False)
        self.action_decoder.eval().cuda()


        self.image_size = image_size
        self.action_scale = action_scale
        self.horizon = horizon
        self.pred_action_horizon = pred_action_horizon
        self.exec_horizon = exec_horizon

        self.sticky_action_is_on = False
        self.gripper_action_repeat = 0
        self.sticky_gripper_action = 0.0
        self.previous_gripper_action = None
        self.unnorm_key = unnorm_key

        self.task = None
        self.task_description = None
        self.num_image_history = 0

        self.prev_hist_action = ['']

    def reset(self, task_description: str) -> None:
        self.task_description = task_description
        self.num_image_history = 0

        self.sticky_action_is_on = False
        self.gripper_action_repeat = 0
        self.sticky_gripper_action = 0.0
        self.previous_gripper_action = None

        self.action_decoder.reset()
        self.prev_hist_action = ['']

    def step(
        self, image: np.ndarray, task_description: Optional[str] = None, proprio = None, *args, **kwargs
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """
        Input:
            image: torch.Tensor of shape (3, H, W)
            task_description: str; task description
            proprio: torch.Tensor; proprioceptive state of the robot
        Output:
            action: numpy.array of shape (1, 16); processed action to be sent to the robot arms
        """
        if task_description is not None:
            if task_description != self.task_description:
                self.reset(task_description)

        image = (image.squeeze().permute(1, 2, 0) * 255).cpu().numpy().astype(np.uint8)

        image: Image.Image = Image.fromarray(image)

        if len(self.prev_hist_action[-1]) > 0:
            prompt = f"In: What action should the robot take to {task_description.lower()}? History action {self.prev_hist_action[-1]}\nOut:"
        else:
            prompt = f"In: What action should the robot take to {task_description.lower()}?\nOut:"


        # predict action (16-dof; un-normalize for bridgev2)
        # Build processor inputs as tensors and move to device/dtype explicitly to avoid BatchEncoding dtype/device misuse
        inputs = self.processor(prompt, image, return_tensors="pt")
        # move all tensor fields to DEVICE and set pixel_values to bfloat16 when using bf16 model
        for k, v in list(inputs.items()):
            if isinstance(v, torch.Tensor):
                inputs[k] = v.to(DEVICE)
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(dtype=torch.bfloat16, device=DEVICE)

        # run prediction without grads
        with torch.no_grad():
            latent_action, visual_embed, generated_ids = self.vla.predict_latent_action(**inputs, unnorm_key=self.unnorm_key, do_sample=True, temperature=0.75, top_p = 0.9)

        latent_action_detokenize = [f'<ACT_{i}>' for i in range(32)]
        hist_action = ''
        for latent_action_ids in generated_ids[0]:
            hist_action += latent_action_detokenize[latent_action_ids.item() - 32001]
        self.prev_hist_action.append(hist_action)
        action = self.action_decoder(latent_action, visual_embed, proprio)

        return action


if __name__ == "__main__":
    policy = UniVLAInference(saved_model_path="/RL/UniVLA/real_world_log/univla-7b-224-sft-simpler-bridge+real_world+b8+lr-0.00035+lora-r32+dropout-0.0=w-LowLevelDecoder-ws-12/10000", 
                             pred_action_horizon=12, 
                             decoder_path="/RL/UniVLA/real_world_log/univla-7b-224-sft-simpler-bridge+real_world+b8+lr-0.00035+lora-r32+dropout-0.0=w-LowLevelDecoder-ws-12/10000/action_decoder-10000.pt")

    curr_image = cv2.imread("/RL/IRMV_FRANKA_ACT3D/decoded_images/rgb/rgb_0031.jpg")
    curr_image = cv2.cvtColor(curr_image, cv2.COLOR_BGR2RGB)
    curr_image = Image.fromarray(curr_image)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),  # 这一步会自动把(H, W, C)转为(C, H, W)并归一化到[0,1]
    ])
    image_tensor = transform(curr_image).cuda()  # 结果为torch.Tensor, shape为(3, 224, 224)

    # create fake inputs
    task_instruction = "Pick up the cup and place it on the plate."
    proprio = torch.zeros((1,16)).cuda()

    # sample actions
    all_actions = policy.step(image_tensor, task_instruction, proprio)

    a=1