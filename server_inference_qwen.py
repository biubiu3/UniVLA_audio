#!/usr/bin/env python3
"""
云端服务器推理脚本 (A)
接收终端数据，调用VLA模型推理,返回动作预测
MODIFIED: 使用 Qwen2_5Omni 模型替代 OpenVLA
MODIFIED: 添加音频支持
MODIFIED: 同时保存音频和图像
"""

import os
# 设置环境变量
os.environ["CUDA_VISIBLE_DEVICES"] = "3"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
    
import time
import json
import base64
import asyncio
import websockets
import numpy as np
import torch
from PIL import Image
from io import BytesIO
import logging
import gzip
import scipy.io.wavfile as wavfile  # MODIFIED: 添加wav文件支持

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# MODIFIED: 导入 Qwen2_5 相关模块
from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

# 导入原始推理模块
from real_world_deployment_chunk_qwen import OptimizedUniVLAInference

class CloudInferenceServer:
    def __init__(self, host='0.0.0.0', port=18001):
        self.host = host
        self.port = port
        self.policy = None
        self.device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        
        # 初始化VLA模型
        self.initialize_model()
        
        # 统计信息
        self.inference_count = 0
        self.total_inference_time = 0.0
        
        # MODIFIED: 音频和图像保存相关
        self.save_audio = True  # 是否保存音频
        self.save_image = True  # 是否保存图像
        self.audio_save_dir = "saved_audio"  # 音频保存根目录
        self.data_save_dir = "saved_data"  # 统一数据保存根目录
        self.episode_counter = 0  # episode计数器
        os.makedirs(self.data_save_dir, exist_ok=True)
        
    def initialize_model(self):
        """初始化UniVLA推理模型（使用 Qwen2_5）"""
        try:
            logger.info("正在初始化Qwen2_5模型...")
            self.policy = OptimizedUniVLAInference(
                saved_model_path="real_world_log/20251018_125734/20251022_212904_step_100000",
                action_chunk_size=8,
                decoder_path="real_world_log/20251018_125734/20251022_212904_step_100000/action_decoder-100000.pt",
                stats_path="white_bottle_cls_filtered/stats/dataset_stats.pkl",
                use_history=True  # 启用历史动作支持
            )
            self.policy.warmup()
            logger.info("Qwen2_5模型初始化完成")
        except Exception as e:
            logger.error(f"模型初始化失败: {e}")
            raise

    def decode_image(self, base64_image):
        """从base64解码图像"""
        try:
            # 解码base64
            image_bytes = base64.b64decode(base64_image)
            # 从字节创建PIL图像
            image = Image.open(BytesIO(image_bytes))
            if image.mode != 'RGB':
                image = image.convert('RGB')
            return image
        except Exception as e:
            logger.error(f"图像解码失败: {e}")
            return None

    # MODIFIED: 添加音频解码函数
    def decode_audio(self, base64_audio):
        """从base64解码音频数据为numpy数组"""
        try:
            if base64_audio is None:
                return None
            # 解码base64
            audio_bytes = base64.b64decode(base64_audio)
            # 转换为numpy数组
            audio_array = np.frombuffer(audio_bytes, dtype=np.float32)
            return audio_array
        except Exception as e:
            logger.error(f"音频解码失败: {e}")
            return None

    def decode_compressed_data(self, compressed_data):
        """解压缩数据"""
        try:
            decompressed = gzip.decompress(compressed_data)
            return json.loads(decompressed.decode('utf-8'))
        except Exception as e:
            logger.error(f"数据解压失败: {e}")
            return None

    # MODIFIED: 添加音频保存函数
    def save_audio_to_file(self, audio_array, episode_dir, audio_index, sample_rate=16000):
        """保存音频数组到WAV文件"""
        try:
            if audio_array is None or len(audio_array) == 0:
                return None
            
            # 创建文件名：audio_<index>_<timestamp>.wav
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"audio_{audio_index:04d}_{timestamp}.wav"
            filepath = os.path.join(episode_dir, filename)
            
            # 确保音频数据在正确的范围内
            # 如果是float32，通常范围是[-1.0, 1.0]，需要转换为int16
            if audio_array.dtype == np.float32:
                # 转换为int16范围 [-32768, 32767]
                audio_int16 = np.clip(audio_array * 32768, -32768, 32767).astype(np.int16)
            else:
                audio_int16 = audio_array.astype(np.int16)
            
            # 保存为WAV文件
            wavfile.write(filepath, sample_rate, audio_int16)
            logger.info(f"音频已保存: {filepath}, 形状: {audio_array.shape}, 采样率: {sample_rate}Hz")
            return filepath
        except Exception as e:
            logger.error(f"音频保存失败: {e}")
            return None

    # MODIFIED: 添加图像保存函数
    def save_image_to_file(self, image, episode_dir, image_index):
        """保存PIL图像到文件"""
        try:
            if image is None:
                return None
            
            # 创建文件名：image_<index>_<timestamp>.jpg
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"image_{image_index:04d}_{timestamp}.jpg"
            filepath = os.path.join(episode_dir, filename)
            
            # 保存为JPEG格式
            image.save(filepath, 'JPEG', quality=95)
            logger.info(f"图像已保存: {filepath}, 尺寸: {image.size}")
            return filepath
        except Exception as e:
            logger.error(f"图像保存失败: {e}")
            return None

    async def process_inference_request(self, websocket, *args):
        """处理推理请求，兼容 websockets 不同版本的 handler 签名"""
        path = args[0] if args else None
        client_addr = getattr(websocket, "remote_address", None)
        logger.info(f"新客户端连接: {client_addr}, path={path}")
        
        # MODIFIED: 为每个连接创建新的episode目录
        self.episode_counter += 1
        episode_dir = None
        audio_index = 0
        image_index = 0
        
        if self.save_audio or self.save_image:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            episode_dir = os.path.join(self.data_save_dir, f"episode_{self.episode_counter:04d}_{timestamp}")
            os.makedirs(episode_dir, exist_ok=True)
            logger.info(f"创建数据保存目录: {episode_dir}")
        
        try:
            async for message in websocket:
                start_time = time.time()
                try:
                    # 解压数据
                    if isinstance(message, bytes):
                        data = self.decode_compressed_data(message)
                    else:
                        data = json.loads(message)
                    
                    if data is None:
                        await websocket.send(json.dumps({
                            "status": "error", 
                            "message": "数据解析失败"
                        }))
                        continue
                    
                    # 提取数据
                    base64_image = data.get('image')
                    qpos = data.get('qpos', [0.0] * 8)
                    task_instruction = data.get('task_instruction', "Pick up the bottle and place it in the designated boxes according to the sound.")
                    chunk_size = int(data.get('chunk_size', 1))  # 读取chunk_size
                    timestamp = data.get('timestamp', time.time())
                    # MODIFIED: 提取音频数据
                    base64_audio = data.get('audio', None)
                    
                    # 解码图像
                    image = self.decode_image(base64_image)
                    if image is None:
                        await websocket.send(json.dumps({"status": "error", "message": "图像解码失败"}))
                        continue

                    # MODIFIED: 保存图像
                    if self.save_image and episode_dir is not None:
                        self.save_image_to_file(image, episode_dir, image_index)
                        image_index += 1

                    # MODIFIED: 解码音频
                    audio = self.decode_audio(base64_audio)
                    if base64_audio is not None:
                        if audio is not None:
                            logger.debug(f"成功解码音频数据，形状: {audio.shape}")
                            # MODIFIED: 保存音频
                            if self.save_audio and episode_dir is not None:
                                self.save_audio_to_file(audio, episode_dir, audio_index)
                                audio_index += 1
                        else:
                            logger.warning("音频解码失败，使用空音频")

                    # qpos tensor
                    qpos_tensor = torch.tensor(qpos[:8], dtype=torch.float32, device=self.device)
                    if qpos_tensor.dim() == 1:
                        qpos_tensor = qpos_tensor.unsqueeze(0)

                    # MODIFIED: 执行推理（传递音频）
                    inference_start = time.time()
                    predicted = self.policy.step(image, task_instruction, qpos_tensor, audio=audio)
                    inference_time = time.time() - inference_start

                    # 标准化输出
                    response = {"status": "success", "inference_time": inference_time,
                                "server_timestamp": time.time(), "client_timestamp": timestamp}

                    if predicted is None:
                        response["status"] = "error"
                        response["message"] = "推理返回空结果"
                    else:
                        if isinstance(predicted, torch.Tensor):
                            pred_np = predicted.detach().cpu().numpy()
                        elif isinstance(predicted, np.ndarray):
                            pred_np = predicted
                        else:
                            pred_np = np.array(predicted)
                        
                        # 判断是否是 (L,8) chunk
                        if pred_np.ndim == 2 and pred_np.shape[-1] == 8 and pred_np.shape[0] > 1:
                            response["predicted_action_chunk"] = pred_np.tolist()
                        else:
                            # 归一为(8,)单步
                            single = pred_np.reshape(-1)[:8]
                            response["predicted_action"] = single.tolist()

                    # 压缩响应数据
                    response_json = json.dumps(response)
                    compressed_response = gzip.compress(response_json.encode('utf-8'))
                    await websocket.send(compressed_response)

                    total_time = time.time() - start_time
                    # 简要日志
                    audio_info = f", audio_len={len(audio)}" if audio is not None else ""
                    if "predicted_action_chunk" in response:
                        first3 = response["predicted_action_chunk"][0][:3]
                        logger.info(f"推理完成 #{self.inference_count+1}: 总时间={total_time:.3f}s, 推理时间={inference_time:.3f}s, chunk_len={len(response['predicted_action_chunk'])}, 动作首步={first3}, 已保存图像#{image_index}{audio_info}")
                    else:
                        first3 = response.get("predicted_action", [0,0,0])[:3]
                        logger.info(f"推理完成 #{self.inference_count+1}: 总时间={total_time:.3f}s, 推理时间={inference_time:.3f}s, 动作={first3}, 已保存图像#{image_index}{audio_info}")

                    # 统计
                    self.inference_count += 1
                    self.total_inference_time += inference_time
                except json.JSONDecodeError as e:
                    logger.error(f"JSON解析错误: {e}")
                    await websocket.send(json.dumps({
                        "status": "error", 
                        "message": "JSON格式错误"
                    }))
                except Exception as e:
                    logger.error(f"推理处理错误: {e}")
                    import traceback
                    traceback.print_exc()
                    await websocket.send(json.dumps({
                        "status": "error", 
                        "message": str(e)
                    }))
                    
        except websockets.exceptions.ConnectionClosed:
            logger.info(f"客户端断开连接: {websocket.remote_address}")
            if episode_dir is not None:
                logger.info(f"Episode {self.episode_counter} 完成，共保存 {image_index} 个图像和 {audio_index} 个音频文件到 {episode_dir}")
        except Exception as e:
            logger.error(f"连接处理错误: {e}")

    async def start_server(self):
        """启动WebSocket服务器"""
        logger.info(f"启动云端推理服务器 {self.host}:{self.port}")
        logger.info(f"使用设备: {self.device}")

        start_server = websockets.serve(
            self.process_inference_request,
            self.host,
            self.port,
            max_size=10 * 1024 * 1024,
            # 放宽心跳容忍度，减少断开
            ping_interval=20,
            ping_timeout=60,
            close_timeout=10,
        )

        await start_server
        logger.info("服务器启动成功，等待连接...")
        
        # 保持服务器运行
        try:
            await asyncio.Future()  # 永远等待
        except KeyboardInterrupt:
            logger.info("收到中断信号，关闭服务器...")

    def print_statistics(self):
        """打印统计信息"""
        if self.inference_count > 0:
            avg_inference_time = self.total_inference_time / self.inference_count
            logger.info(f"推理统计: 总次数={self.inference_count}, "
                       f"平均推理时间={avg_inference_time:.3f}s, "
                       f"推理频率={self.inference_count / self.total_inference_time:.1f}Hz")

async def main():
    """主函数"""
    server = CloudInferenceServer()
    
    try:
        await server.start_server()
    except KeyboardInterrupt:
        server.print_statistics()
        print("服务器已关闭")

if __name__ == "__main__":
    # 运行服务器
    asyncio.run(main())