import os
import sys
import argparse
import h5py
import numpy as np
import zlib
import tempfile
import shutil
import subprocess
import ast
import soundfile as sf  # 添加音频处理库
from pathlib import Path
import io
from PIL import Image, ImageDraw, ImageFont
from multiprocessing import Pool, cpu_count
from functools import partial

def read_blob_slices(data_arr, sizes):
    """从单一 uint8 连续数组按 sizes 切出每个二进制 blob（bytes 对象列表）。"""
    if len(sizes) == 0:
        return []
    if isinstance(data_arr, np.ndarray):
        raw = data_arr.tobytes()
    else:
        raw = bytes(data_arr)
    out = []
    off = 0
    for s in sizes:
        s = int(s)
        out.append(raw[off:off + s])
        off += s
    return out

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)
    return p

def parse_shape_attr(v):
    # meta 中有可能以字符串形式存储 tuple，使用 ast.literal_eval 解析
    if v is None:
        return None
    if isinstance(v, (tuple, list, np.ndarray)):
        return tuple(v)
    if isinstance(v, str):
        try:
            return tuple(ast.literal_eval(v))
        except Exception:
            return None
    return None

def try_decode_depth(blob, dtype_str=None, shape=None):
    # 解压并构造 depth ndarray，若失败返回 None
    try:
        raw = zlib.decompress(blob)
    except Exception:
        raw = blob
    if dtype_str is None:
        dtype_str = "float32"
    try:
        dtype = np.dtype(dtype_str)
        arr = np.frombuffer(raw, dtype=dtype)
        if shape is not None:
            arr = arr.reshape(shape)
        return arr
    except Exception:
        # 尝试 float32 作为后备
        try:
            arr = np.frombuffer(raw, dtype=np.float32)
            if shape is not None:
                arr = arr.reshape(shape)
            return arr
        except Exception:
            return None

def export_images_and_video(blobs, out_dir, fps=15, prefix="frame"):
    # blobs: list of bytes (jpeg)
    n = len(blobs)
    if n == 0:
        return None
    ensure_dir(out_dir)
    # 写出图片文件
    for i, b in enumerate(blobs):
        fname = os.path.join(out_dir, f"{prefix}_{i:06d}.jpg")
        with open(fname, "wb") as f:
            f.write(b)
    # 调用 ffmpeg 生成 mp4
    out_mp4 = os.path.join(out_dir, "video.mp4")
    # ffmpeg pattern  %06d 需要从 0 开始连续编号
    cmd = [
        "ffmpeg", "-y",
        "-framerate", str(fps),
        "-i", os.path.join(out_dir, f"{prefix}_%06d.jpg"),
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        out_mp4
    ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return out_mp4
    except Exception as e:
        print(f"ffmpeg failed: {e}")
        return None

def export_stitched_video(cam_blobs, out_dir, fps=15, order=("h","r","l"), prefix="frame"):
    """将多相机（按 order 列表）每帧图像横向拼接并导出为单个 mp4。"""
    # 计算帧数（取三路相机中最大的长度）
    n = max((len(cam_blobs.get(c, [])) for c in order), default=0)
    if n == 0:
        return None
    ensure_dir(out_dir)

    # 找一个参考尺寸（第一张可用图像）
    ref_w, ref_h = None, None
    for c in order:
        blobs = cam_blobs.get(c, [])
        if len(blobs) > 0:
            try:
                img = Image.open(io.BytesIO(blobs[0])).convert("RGB")
                ref_w, ref_h = img.size
                break
            except Exception:
                continue
    if ref_w is None:
        # 若没有任何可解码图像，直接返回
        print("没有可用的参考图像来确定尺寸")
        return None

    # 逐帧拼接并保存为 jpg
    for i in range(n):
        imgs = []
        heights = []
        widths = []
        for c in order:
            blobs = cam_blobs.get(c, [])
            if i < len(blobs):
                try:
                    im = Image.open(io.BytesIO(blobs[i])).convert("RGB")
                except Exception:
                    # 失败则创建空白
                    im = Image.new("RGB", (ref_w, ref_h), (0, 0, 0))
            else:
                im = Image.new("RGB", (ref_w, ref_h), (0, 0, 0))

            # 如果尺寸不同，调整到参考尺寸（保留纵横比会复杂，这里直接缩放）
            if im.size != (ref_w, ref_h):
                im = im.resize((ref_w, ref_h), resample=Image.BILINEAR)
            imgs.append(im)
            widths.append(im.width)
            heights.append(im.height)

        total_w = sum(widths)
        max_h = max(heights) if heights else ref_h
        stitched = Image.new("RGB", (total_w, max_h), (0, 0, 0))
        x_off = 0
        for im in imgs:
            stitched.paste(im, (x_off, 0))
            x_off += im.width

        out_fname = os.path.join(out_dir, f"{prefix}_{i:06d}.jpg")
        try:
            stitched.save(out_fname, format="JPEG", quality=95)
        except Exception as e:
            print(f"保存拼接帧失败 index={i}: {e}")

    # 用 ffmpeg 合成 mp4
    out_mp4 = os.path.join(out_dir, "stitched_video.mp4")
    cmd = [
        "ffmpeg", "-y",
        "-framerate", str(fps),
        "-i", os.path.join(out_dir, f"{prefix}_%06d.jpg"),
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        out_mp4
    ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return out_mp4
    except Exception as e:
        print(f"ffmpeg failed for stitched video: {e}")
        return None

def export_stitched_video_with_filename(cam_blobs, out_dir, filename, fps=15, order=("h","r","l"), prefix="frame", audio_path=None):
    """将多相机（按 order 列表）每帧图像横向拼接并导出为单个 mp4，在左上角添加文件名，并添加音频。"""
    # 计算帧数（取三路相机中最大的长度）
    n = max((len(cam_blobs.get(c, [])) for c in order), default=0)
    if n == 0:
        return None
    ensure_dir(out_dir)

    # 找一个参考尺寸（第一张可用图像）
    ref_w, ref_h = None, None
    for c in order:
        blobs = cam_blobs.get(c, [])
        if len(blobs) > 0:
            try:
                img = Image.open(io.BytesIO(blobs[0])).convert("RGB")
                ref_w, ref_h = img.size
                break
            except Exception:
                continue
    if ref_w is None:
        # 若没有任何可解码图像，直接返回
        print("没有可用的参考图像来确定尺寸")
        return None

    # 尝试加载字体，如果失败则使用默认字体
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 24)
    except:
        try:
            font = ImageFont.load_default()
        except:
            font = None

    # 逐帧拼接并保存为 jpg
    for i in range(n):
        imgs = []
        heights = []
        widths = []
        for c in order:
            blobs = cam_blobs.get(c, [])
            if i < len(blobs):
                try:
                    im = Image.open(io.BytesIO(blobs[i])).convert("RGB")
                except Exception:
                    # 失败则创建空白
                    im = Image.new("RGB", (ref_w, ref_h), (0, 0, 0))
            else:
                im = Image.new("RGB", (ref_w, ref_h), (0, 0, 0))

            # 如果尺寸不同，调整到参考尺寸
            if im.size != (ref_w, ref_h):
                im = im.resize((ref_w, ref_h), resample=Image.BILINEAR)
            imgs.append(im)
            widths.append(im.width)
            heights.append(im.height)

        total_w = sum(widths)
        max_h = max(heights) if heights else ref_h
        stitched = Image.new("RGB", (total_w, max_h), (0, 0, 0))
        x_off = 0
        for im in imgs:
            stitched.paste(im, (x_off, 0))
            x_off += im.width

        # 在左上角添加文件名
        if font:
            draw = ImageDraw.Draw(stitched)
            # 添加黑色背景矩形
            text_bbox = draw.textbbox((0, 0), filename, font=font)
            text_width = text_bbox[2] - text_bbox[0]
            text_height = text_bbox[3] - text_bbox[1]
            draw.rectangle([5, 5, 15 + text_width, 15 + text_height], fill=(0, 0, 0, 128))
            # 添加白色文字
            draw.text((10, 10), filename, fill=(255, 255, 255), font=font)

        out_fname = os.path.join(out_dir, f"{prefix}_{i:06d}.jpg")
        try:
            stitched.save(out_fname, format="JPEG", quality=95)
        except Exception as e:
            print(f"保存拼接帧失败 index={i}: {e}")

    # 用 ffmpeg 合成 mp4
    out_mp4 = os.path.join(out_dir, f"{filename}.mp4")
    
    # 如果有音频，则合并音频和视频
    if audio_path and os.path.exists(audio_path):
        # 先生成无音频视频
        temp_video = os.path.join(out_dir, f"{filename}_temp.mp4")
        cmd = [
            "ffmpeg", "-y",
            "-framerate", str(fps),
            "-i", os.path.join(out_dir, f"{prefix}_%06d.jpg"),
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            temp_video
        ]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception as e:
            print(f"生成临时视频失败: {e}")
            return None
        
        # 合并音频和视频
        cmd = [
            "ffmpeg", "-y",
            "-i", temp_video,
            "-i", audio_path,
            "-c:v", "copy",
            "-c:a", "aac",
            "-shortest",  # 以较短的流为准
            out_mp4
        ]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            # 删除临时视频
            if os.path.exists(temp_video):
                os.remove(temp_video)
        except Exception as e:
            print(f"合并音频视频失败: {e}")
            # 如果合并失败，使用无音频版本
            if os.path.exists(temp_video):
                shutil.move(temp_video, out_mp4)
    else:
        # 没有音频，直接生成视频
        cmd = [
            "ffmpeg", "-y",
            "-framerate", str(fps),
            "-i", os.path.join(out_dir, f"{prefix}_%06d.jpg"),
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            out_mp4
        ]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception as e:
            print(f"ffmpeg failed for stitched video: {e}")
            return None
    
    # 清理临时图片文件
    for i in range(n):
        temp_file = os.path.join(out_dir, f"{prefix}_{i:06d}.jpg")
        if os.path.exists(temp_file):
            os.remove(temp_file)
    
    return out_mp4

def merge_videos(video_paths, output_path, temp_dir):
    """将多个视频按顺序合并成一个长视频"""
    if len(video_paths) == 0:
        return None
        
    # 创建临时目录存放concat文件
    ensure_dir(temp_dir)
    concat_file = os.path.join(temp_dir, "concat_list.txt")
    
    # 写入concat文件列表
    with open(concat_file, "w") as f:
        for video_path in video_paths:
            f.write(f"file '{os.path.abspath(video_path)}'\n")
    
    # 使用ffmpeg合并视频
    cmd = [
        "ffmpeg", "-y",
        "-f", "concat",
        "-safe", "0",
        "-i", concat_file,
        "-c", "copy",
        output_path
    ]
    
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return output_path
    except Exception as e:
        print(f"合并视频失败: {e}")
        return None

def process_h5_file(h5_path, output_dir, fps=30, enable_audio=True):
    """处理单个H5文件，只生成视频"""
    h5path = Path(h5_path)
    filename = h5path.stem
    
    print(f"处理文件: {filename}")
    
    try:
        with h5py.File(str(h5path), "r") as f:
            # helper to read camera keys (no suffix, _r, _l)
            cams = {
                "h": {"rgb_sizes": "rgb_sizes", "rgb_data": "rgb_data"},
                "r": {"rgb_sizes": "rgb_sizes_r", "rgb_data": "rgb_data_r"},
                "l": {"rgb_sizes": "rgb_sizes_l", "rgb_data": "rgb_data_l"},
            }

            cam_blobs = {}
            for kname, keys in cams.items():
                # rgb
                if keys["rgb_sizes"] in f and keys["rgb_data"] in f:
                    sizes = np.array(f[keys["rgb_sizes"]])
                    data = np.array(f[keys["rgb_data"]])
                    cam_blobs[kname] = read_blob_slices(data, sizes)
                else:
                    cam_blobs[kname] = []
            
            # 读取音频数据（如果启用）
            audio_data = None
            audio_samplerate = 44100  # 默认采样率
            if enable_audio and "audio" in f:
                audio_data = np.array(f["audio"])
                print(f"  发现音频数据，长度: {len(audio_data)}")
                
                # 读取元数据中的音频参数
                if "meta" in f:
                    audio_samplerate = f["meta"].attrs.get("audio_samplerate", 44100)

        # 生成临时目录
        temp_dir = os.path.join(output_dir, f"temp_{filename}")
        ensure_dir(temp_dir)
        
        # 如果有音频数据，先导出为 WAV 文件
        audio_path = None
        if audio_data is not None:
            audio_path = os.path.join(temp_dir, f"{filename}_audio.wav")
            try:
                sf.write(audio_path, audio_data, int(audio_samplerate))
                print(f"  音频已导出: 采样率={audio_samplerate}Hz")
            except Exception as e:
                print(f"  导出音频失败: {e}")
                audio_path = None
        
        # 生成视频（带音频）
        mp4_path = export_stitched_video_with_filename(
            cam_blobs, temp_dir, filename, fps=fps, order=("h","r","l"), prefix="frame", audio_path=audio_path
        )
        
        final_path = None
        if mp4_path:
            # 移动视频到输出目录
            final_path = os.path.join(output_dir, f"{filename}.mp4")
            if os.path.exists(mp4_path):
                shutil.move(mp4_path, final_path)
                audio_info = " (含音频)" if audio_path else ""
                print(f"✓ 生成视频{audio_info}: {final_path}")
            
        # 清理临时目录
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)
            
        return final_path if final_path and os.path.exists(final_path) else None
        
    except Exception as e:
        print(f"✗ 处理 {filename} 时出错: {e}")
        return None

def process_h5_file_wrapper(args):
    """包装函数，用于并行处理"""
    h5_file, output_dir, fps, enable_audio = args
    return process_h5_file(h5_file, output_dir, fps, enable_audio)

def main():
    parser = argparse.ArgumentParser(description="批量将H5文件转换为视频")
    parser.add_argument("--input", "-i", default="white_bottle", help="输入文件夹路径")
    parser.add_argument("--output", "-o", default="videos_output", help="输出目录（默认: videos_output）")
    parser.add_argument("--fps", type=int, default=30, help="导出视频的帧率（默认: 30）")
    parser.add_argument("--merge", action="store_true", help="是否合并所有视频为一个长视频", default=True)
    parser.add_argument("--no-audio", action="store_true", help="不处理音频数据（加快处理速度）",default=False)
    parser.add_argument("--workers", "-w", type=int, default=10, help="并行处理的进程数（默认: 1，设置为 0 则使用所有 CPU 核心）")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"输入路径不存在: {input_path}")
        sys.exit(1)
    
    if not input_path.is_dir():
        print(f"输入路径不是文件夹: {input_path}")
        sys.exit(1)

    output_dir = Path(args.output)
    ensure_dir(output_dir)

    # 查找所有H5文件
    h5_files = list(input_path.glob("*.h5"))
    if not h5_files:
        print(f"在 {input_path} 中未找到任何H5文件")
        sys.exit(1)

    # 按文件名排序
    h5_files.sort(key=lambda x: x.name)
    print(f"找到 {len(h5_files)} 个H5文件")
    
    # 确定使用的进程数
    num_workers = args.workers
    if num_workers == 0:
        num_workers = cpu_count()
    num_workers = max(1, min(num_workers, len(h5_files)))  # 进程数不超过文件数
    
    enable_audio = not args.no_audio
    audio_status = "启用音频" if enable_audio else "禁用音频"
    print(f"处理配置: {audio_status}, 使用 {num_workers} 个进程")
    
    success_count = 0
    generated_videos = []
    
    # 准备参数列表
    task_args = [(h5_file, str(output_dir), args.fps, enable_audio) for h5_file in h5_files]
    
    if num_workers > 1:
        # 并行处理
        print(f"\n使用 {num_workers} 个进程并行处理...")
        with Pool(processes=num_workers) as pool:
            results = pool.map(process_h5_file_wrapper, task_args)
        
        for video_path in results:
            if video_path:
                success_count += 1
                generated_videos.append(video_path)
    else:
        # 串行处理
        print("\n串行处理...")
        for h5_file in h5_files:
            video_path = process_h5_file(h5_file, str(output_dir), fps=args.fps, enable_audio=enable_audio)
            if video_path:
                success_count += 1
                generated_videos.append(video_path)

    print(f"\n完成处理。成功: {success_count}/{len(h5_files)}")
    print(f"输出目录: {output_dir}")
    
    # 合并所有视频
    if args.merge and len(generated_videos) > 0:
        print(f"\n开始合并 {len(generated_videos)} 个视频...")
        
        # 按文件名排序（确保顺序正确）
        generated_videos.sort()
        
        merged_video_path = os.path.join(output_dir, "merged_all_episodes.mp4")
        temp_merge_dir = os.path.join(output_dir, "temp_merge")
        
        result = merge_videos(generated_videos, merged_video_path, temp_merge_dir)
        
        if result:
            print(f"✓ 成功合并视频: {merged_video_path}")
        else:
            print("✗ 合并视频失败")
            
        # 清理临时目录
        if os.path.exists(temp_merge_dir):
            shutil.rmtree(temp_merge_dir)

if __name__ == "__main__":
    main()