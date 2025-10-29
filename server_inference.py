#!/usr/bin/env python3
"""
云端服务器推理脚本 (A)
接收终端数据，调用VLA模型推理，返回动作预测
"""

import os
# 设置环境变量
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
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

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 导入原始推理模块
from real_world_deployment_chunk import OptimizedUniVLAInference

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
        
    def initialize_model(self):
        """初始化UniVLA推理模型"""
        try:
            logger.info("正在初始化UniVLA模型...")
            self.policy = OptimizedUniVLAInference(
                saved_model_path="real_world_log/20250928_124106_univla-7b-224-sft-simpler-bridge+real_world+b48+lr-0.00035+lora-r32+dropout-0.0=w-LowLevelDecoder-ws-12/20250929_015715_step_8000",
                action_chunk_size=12,
                decoder_path="real_world_log/20250928_124106_univla-7b-224-sft-simpler-bridge+real_world+b48+lr-0.00035+lora-r32+dropout-0.0=w-LowLevelDecoder-ws-12/20250929_015715_step_8000/action_decoder-8000.pt",
                stats_path="white_bottle_45_short/stats/dataset_stats.pkl",
            )
            self.policy.warmup()
            logger.info("UniVLA模型初始化完成")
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

    def decode_compressed_data(self, compressed_data):
        """解压缩数据"""
        try:
            decompressed = gzip.decompress(compressed_data)
            return json.loads(decompressed.decode('utf-8'))
        except Exception as e:
            logger.error(f"数据解压失败: {e}")
            return None

    async def process_inference_request(self, websocket, *args):
        """处理推理请求，兼容 websockets 不同版本的 handler 签名"""
        path = args[0] if args else None
        client_addr = getattr(websocket, "remote_address", None)
        logger.info(f"新客户端连接: {client_addr}, path={path}")
        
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
                    task_instruction = data.get('task_instruction', "Pick up the bottle and place it on the right.")
                    chunk_size = int(data.get('chunk_size', 1))  # 新增：读取chunk_size
                    timestamp = data.get('timestamp', time.time())
                    
                    # 解码图像
                    image = self.decode_image(base64_image)
                    if image is None:
                        await websocket.send(json.dumps({"status": "error", "message": "图像解码失败"}))
                        continue

                    # qpos tensor
                    qpos_tensor = torch.tensor(qpos[:8], dtype=torch.float32, device=self.device)
                    if qpos_tensor.dim() == 1:
                        qpos_tensor = qpos_tensor.unsqueeze(0)

                    # 执行推理（支持chunk；若不支持则退化为单步）
                    inference_start = time.time()
                    predicted = None
                    if hasattr(self.policy, "step_chunk"):
                        # 期望返回形如 (L, 8) 的Tensor或ndarray
                        predicted = self.policy.step_chunk(image, task_instruction, qpos_tensor, chunk_size)
                    else:
                        predicted = self.policy.step(image, task_instruction, qpos_tensor)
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
                    if "predicted_action_chunk" in response:
                        first3 = response["predicted_action_chunk"][0][:3]
                        logger.info(f"推理完成 #{self.inference_count+1}: 总时间={total_time:.3f}s, 推理时间={inference_time:.3f}s, chunk_len={len(response['predicted_action_chunk'])}, 动作首步={first3}")
                    else:
                        first3 = response.get("predicted_action", [0,0,0])[:3]
                        logger.info(f"推理完成 #{self.inference_count+1}: 总时间={total_time:.3f}s, 推理时间={inference_time:.3f}s, 动作={first3}")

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
                    await websocket.send(json.dumps({
                        "status": "error", 
                        "message": str(e)
                    }))
                    
        except websockets.exceptions.ConnectionClosed:
            logger.info(f"客户端断开连接: {websocket.remote_address}")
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