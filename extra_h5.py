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
import matplotlib.pyplot as plt  # 添加绘图库
from pathlib import Path
from scipy import signal  # 添加信号处理库
import pywt  # 添加小波变换库 (需要 pip install PyWavelets)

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

def load_noise_profile(noise_file_path):
    """加载底噪样本文件并计算噪声频谱特征。
    
    Args:
        noise_file_path: 底噪样本 WAV 文件路径
        
    Returns:
        noise_spectrum: 噪声功率谱密度估计
        samplerate: 采样率
    """
    try:
        noise_data, sr = sf.read(noise_file_path)
        # 如果是多声道，转为单声道
        if noise_data.ndim > 1:
            noise_data = np.mean(noise_data, axis=1)
        
        # 使用 Welch 方法估计噪声功率谱密度
        freqs, noise_psd = signal.welch(noise_data, sr, nperseg=1024)
        
        print(f"已加载底噪样本: {noise_file_path}")
        print(f"底噪时长: {len(noise_data)/sr:.2f}秒, 采样率: {sr}Hz")
        
        return noise_psd, sr
    except Exception as e:
        print(f"加载底噪样本失败: {e}")
        return None, None

def reduce_noise_spectral_subtraction(audio_data, noise_psd, samplerate, 
                                      alpha=2.0, beta=0.1, frame_len=1024, hop_len=512):
    """使用谱减法消除音频中的底噪。
    
    Args:
        audio_data: 输入音频数据
        noise_psd: 噪声功率谱密度
        samplerate: 采样率
        alpha: 过减因子，控制降噪强度 (推荐 1.5-3.0)
        beta: 谱下限因子，防止过度抑制 (推荐 0.0-0.2)
        frame_len: STFT 帧长
        hop_len: STFT 跳跃长度
        
    Returns:
        denoised_audio: 降噪后的音频数据
    """
    try:
        # 确保输入为1D单声道
        if audio_data.ndim > 1:
            audio_data = np.mean(audio_data, axis=1)
        
        # 短时傅里叶变换 (STFT)
        f, t, Zxx = signal.stft(audio_data, samplerate, nperseg=frame_len, noverlap=frame_len-hop_len)
        
        # 计算幅度谱和相位
        magnitude = np.abs(Zxx)
        phase = np.angle(Zxx)
        
        # 将噪声 PSD 插值到 STFT 频率分辨率
        noise_psd_interp = np.interp(f, np.linspace(0, samplerate/2, len(noise_psd)), noise_psd)
        noise_magnitude = np.sqrt(noise_psd_interp)
        
        # 谱减法: 减去噪声幅度的 alpha 倍
        denoised_magnitude = magnitude - alpha * noise_magnitude[:, np.newaxis]
        
        # 应用谱下限，防止负值
        spectral_floor = beta * magnitude
        denoised_magnitude = np.maximum(denoised_magnitude, spectral_floor)
        
        # 重构复数谱
        denoised_Zxx = denoised_magnitude * np.exp(1j * phase)
        
        # 逆 STFT
        _, denoised_audio = signal.istft(denoised_Zxx, samplerate, nperseg=frame_len, noverlap=frame_len-hop_len)
        
        # 确保输出长度与输入一致
        if len(denoised_audio) > len(audio_data):
            denoised_audio = denoised_audio[:len(audio_data)]
        elif len(denoised_audio) < len(audio_data):
            denoised_audio = np.pad(denoised_audio, (0, len(audio_data) - len(denoised_audio)))
        
        print(f"谱减法降噪完成 (alpha={alpha}, beta={beta})")
        return denoised_audio
        
    except Exception as e:
        print(f"谱减法降噪失败: {e}")
        return audio_data

def reduce_noise_wiener(audio_data, noise_psd, samplerate, frame_len=1024, hop_len=512):
    """使用维纳滤波消除音频中的底噪（通常效果优于谱减法）。
    
    Args:
        audio_data: 输入音频数据
        noise_psd: 噪声功率谱密度
        samplerate: 采样率
        frame_len: STFT 帧长
        hop_len: STFT 跳跃长度
        
    Returns:
        denoised_audio: 降噪后的音频数据
    """
    try:
        # 确保输入为1D单声道
        if audio_data.ndim > 1:
            audio_data = np.mean(audio_data, axis=1)
        
        # 短时傅里叶变换 (STFT)
        f, t, Zxx = signal.stft(audio_data, samplerate, nperseg=frame_len, noverlap=frame_len-hop_len)
        
        # 计算功率谱
        power_spectrum = np.abs(Zxx) ** 2
        
        # 将噪声 PSD 插值到 STFT 频率分辨率
        noise_psd_interp = np.interp(f, np.linspace(0, samplerate/2, len(noise_psd)), noise_psd)
        noise_power = noise_psd_interp[:, np.newaxis]
        
        # 维纳滤波: H(f) = (S(f) - N(f)) / S(f) = 1 - N(f)/S(f)
        # 其中 S(f) 是信号功率谱, N(f) 是噪声功率谱
        wiener_gain = np.maximum(1 - noise_power / (power_spectrum + 1e-10), 0.1)  # 最小增益 0.1
        
        # 应用维纳增益
        denoised_Zxx = Zxx * wiener_gain
        
        # 逆 STFT
        _, denoised_audio = signal.istft(denoised_Zxx, samplerate, nperseg=frame_len, noverlap=frame_len-hop_len)
        
        # 确保输出长度与输入一致
        if len(denoised_audio) > len(audio_data):
            denoised_audio = denoised_audio[:len(audio_data)]
        elif len(denoised_audio) < len(audio_data):
            denoised_audio = np.pad(denoised_audio, (0, len(audio_data) - len(denoised_audio)))
        
        print(f"维纳滤波降噪完成")
        return denoised_audio
        
    except Exception as e:
        print(f"维纳滤波降噪失败: {e}")
        return audio_data

def reduce_noise_wavelet(audio_data, wavelet='db4', level=4, threshold_scale=1.5):
    """使用小波变换降噪（对平稳噪声效果好）。
    
    Args:
        audio_data: 输入音频数据
        wavelet: 小波基函数 ('db4', 'sym4', 'coif1' 等)
        level: 分解层数
        threshold_scale: 阈值缩放因子（越大降噪越强，但可能损失细节）
        
    Returns:
        denoised_audio: 降噪后的音频数据
    """
    try:
        # 确保输入为1D单声道
        if audio_data.ndim > 1:
            audio_data = np.mean(audio_data, axis=1)
        
        # 小波分解
        coeffs = pywt.wavedec(audio_data, wavelet, level=level)
        
        # 估计噪声标准差（使用最高频细节系数的中位数绝对偏差）
        sigma = np.median(np.abs(coeffs[-1])) / 0.6745
        
        # 对每一层细节系数应用软阈值
        threshold = threshold_scale * sigma * np.sqrt(2 * np.log(len(audio_data)))
        
        denoised_coeffs = list(coeffs)
        for i in range(1, len(denoised_coeffs)):
            denoised_coeffs[i] = pywt.threshold(coeffs[i], threshold, mode='soft')
        
        # 小波重构
        denoised_audio = pywt.waverec(denoised_coeffs, wavelet)
        
        # 确保输出长度与输入一致
        if len(denoised_audio) > len(audio_data):
            denoised_audio = denoised_audio[:len(audio_data)]
        elif len(denoised_audio) < len(audio_data):
            denoised_audio = np.pad(denoised_audio, (0, len(audio_data) - len(denoised_audio)))
        
        print(f"小波降噪完成 (wavelet={wavelet}, level={level}, threshold_scale={threshold_scale})")
        return denoised_audio
        
    except Exception as e:
        print(f"小波降噪失败: {e}")
        return audio_data

def reduce_noise_adaptive(audio_data, noise_psd, samplerate, 
                          spectral_alpha=2.5, spectral_beta=0.05,
                          frame_len=1024, hop_len=512):
    """自适应降噪：结合谱减法和维纳滤波的优点。
    
    Args:
        audio_data: 输入音频数据
        noise_psd: 噪声功率谱密度
        samplerate: 采样率
        spectral_alpha: 谱减法过减因子
        spectral_beta: 谱减法谱下限因子
        frame_len: STFT 帧长
        hop_len: STFT 跳跃长度
        
    Returns:
        denoised_audio: 降噪后的音频数据
    """
    try:
        # 确保输入为1D单声道
        if audio_data.ndim > 1:
            audio_data = np.mean(audio_data, axis=1)
        
        # 短时傅里叶变换 (STFT)
        f, t, Zxx = signal.stft(audio_data, samplerate, nperseg=frame_len, noverlap=frame_len-hop_len)
        
        # 计算幅度谱和功率谱
        magnitude = np.abs(Zxx)
        power_spectrum = magnitude ** 2
        phase = np.angle(Zxx)
        
        # 将噪声 PSD 插值到 STFT 频率分辨率
        noise_psd_interp = np.interp(f, np.linspace(0, samplerate/2, len(noise_psd)), noise_psd)
        noise_magnitude = np.sqrt(noise_psd_interp)
        noise_power = noise_psd_interp[:, np.newaxis]
        
        # 步骤1: 谱减法初步降噪
        spectral_magnitude = magnitude - spectral_alpha * noise_magnitude[:, np.newaxis]
        spectral_floor = spectral_beta * magnitude
        spectral_magnitude = np.maximum(spectral_magnitude, spectral_floor)
        
        # 步骤2: 维纳滤波精细调整
        spectral_power = spectral_magnitude ** 2
        wiener_gain = np.maximum(spectral_power / (spectral_power + noise_power + 1e-10), 0.1)
        
        # 组合增益
        final_magnitude = spectral_magnitude * np.sqrt(wiener_gain)
        
        # 重构复数谱
        denoised_Zxx = final_magnitude * np.exp(1j * phase)
        
        # 逆 STFT
        _, denoised_audio = signal.istft(denoised_Zxx, samplerate, nperseg=frame_len, noverlap=frame_len-hop_len)
        
        # 确保输出长度与输入一致
        if len(denoised_audio) > len(audio_data):
            denoised_audio = denoised_audio[:len(audio_data)]
        elif len(denoised_audio) < len(audio_data):
            denoised_audio = np.pad(denoised_audio, (0, len(audio_data) - len(denoised_audio)))
        
        print(f"自适应降噪完成 (spectral_alpha={spectral_alpha}, spectral_beta={spectral_beta})")
        return denoised_audio
        
    except Exception as e:
        print(f"自适应降噪失败: {e}")
        return audio_data

def visualize_audio(audio_original, audio_processed, samplerate, output_path_prefix, audio_denoised=None):
    """Visualize audio data: waveforms and spectra (in English labels).
    
    Args:
        audio_original: original audio array
        audio_processed: processed audio array
        samplerate: sample rate (Hz)
        output_path_prefix: output file path prefix (no extension)
        audio_denoised: optional denoised audio (before gain) for comparison
    """
    try:
        # create figure, 2x2 or 3x2 subplots depending on whether denoised exists
        num_rows = 3 if audio_denoised is not None else 2
        fig, axes = plt.subplots(num_rows, 2, figsize=(16, 5*num_rows))
        
        # time axis
        duration = len(audio_original) / samplerate
        time_axis = np.linspace(0, duration, len(audio_original))
        
        # Top row: waveform comparison
        # 原始波形
        axes[0, 0].plot(time_axis, audio_original, linewidth=0.5, color='blue', alpha=0.7)
        axes[0, 0].set_title('Original Audio Waveform', fontsize=12, fontweight='bold')
        axes[0, 0].set_xlabel('Time (s)')
        axes[0, 0].set_ylabel('Amplitude')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].set_ylim(-1.1, 1.1)
        
        # 原始频谱
        fft_original = np.fft.fft(audio_original)
        freqs_original = np.fft.fftfreq(len(fft_original), 1/samplerate)
        magnitude_original = np.abs(fft_original)
        
        # 只显示正频率部分
        positive_freqs = freqs_original[:len(freqs_original)//2]
        positive_mag_orig = magnitude_original[:len(magnitude_original)//2]
        
        axes[0, 1].plot(positive_freqs, 20*np.log10(positive_mag_orig + 1e-10), 
                        linewidth=0.8, color='blue', alpha=0.7)
        axes[0, 1].set_title('Original Audio Spectrum', fontsize=12, fontweight='bold')
        axes[0, 1].set_xlabel('Frequency (Hz)')
        axes[0, 1].set_ylabel('Magnitude (dB)')
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].set_xlim(0, samplerate/2)
        
        # Middle row: denoised (if available)
        if audio_denoised is not None:
            axes[1, 0].plot(time_axis, audio_denoised, linewidth=0.5, color='green', alpha=0.7)
            axes[1, 0].set_title('Denoised Audio Waveform', fontsize=12, fontweight='bold')
            axes[1, 0].set_xlabel('Time (s)')
            axes[1, 0].set_ylabel('Amplitude')
            axes[1, 0].grid(True, alpha=0.3)
            axes[1, 0].set_ylim(-1.1, 1.1)
            
            fft_denoised = np.fft.fft(audio_denoised)
            magnitude_denoised = np.abs(fft_denoised)
            positive_mag_denoised = magnitude_denoised[:len(magnitude_denoised)//2]
            
            axes[1, 1].plot(positive_freqs, 20*np.log10(positive_mag_denoised + 1e-10), 
                            linewidth=0.8, color='green', alpha=0.7)
            axes[1, 1].set_title('Denoised Audio Spectrum', fontsize=12, fontweight='bold')
            axes[1, 1].set_xlabel('Frequency (Hz)')
            axes[1, 1].set_ylabel('Magnitude (dB)')
            axes[1, 1].grid(True, alpha=0.3)
            axes[1, 1].set_xlim(0, samplerate/2)
        
        # Last row: processed (gain applied)
        last_row = 2 if audio_denoised is not None else 1
        axes[last_row, 0].plot(time_axis, audio_processed, linewidth=0.5, color='red', alpha=0.7)
        axes[last_row, 0].set_title('Processed (denoised + gain) Audio Waveform', fontsize=12, fontweight='bold')
        axes[last_row, 0].set_xlabel('Time (s)')
        axes[last_row, 0].set_ylabel('Amplitude')
        axes[last_row, 0].grid(True, alpha=0.3)
        axes[last_row, 0].set_ylim(-1.1, 1.1)
        
        fft_processed = np.fft.fft(audio_processed)
        magnitude_processed = np.abs(fft_processed)
        positive_mag_proc = magnitude_processed[:len(magnitude_processed)//2]
        
        axes[last_row, 1].plot(positive_freqs, 20*np.log10(positive_mag_proc + 1e-10), 
                        linewidth=0.8, color='red', alpha=0.7)
        axes[last_row, 1].set_title('Processed (denoised + gain) Audio Spectrum', fontsize=12, fontweight='bold')
        axes[last_row, 1].set_xlabel('Frequency (Hz)')
        axes[last_row, 1].set_ylabel('Magnitude (dB)')
        axes[last_row, 1].grid(True, alpha=0.3)
        axes[last_row, 1].set_xlim(0, samplerate/2)
        
        # statistics text in English
        stats_text = (
            f"Original: RMS={np.sqrt(np.mean(audio_original**2)):.6f}, "
            f"Peak={np.max(np.abs(audio_original)):.6f}\n"
        )
        if audio_denoised is not None:
            stats_text += (
                f"Denoised: RMS={np.sqrt(np.mean(audio_denoised**2)):.6f}, "
                f"Peak={np.max(np.abs(audio_denoised)):.6f}\n"
            )
        stats_text += (
            f"Processed: RMS={np.sqrt(np.mean(audio_processed**2)):.6f}, "
            f"Peak={np.max(np.abs(audio_processed)):.6f}"
        )
        fig.text(0.5, 0.02, stats_text, ha='center', fontsize=10, 
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout(rect=[0, 0.05, 1, 1])
        
        # save image
        output_path = output_path_prefix + "_visualization.png"
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Audio visualization saved to: {output_path}")
        return output_path
    except Exception as e:
        print(f"Audio visualization failed: {e}")
        return None

def export_audio_to_wav(audio_data, audio_samplerate, output_path, gain_db=0, normalize=False, 
                       noise_psd=None, denoise_method='wiener', denoise_alpha=2.0, denoise_beta=0.1,
                       wavelet_type='db4', wavelet_level=4, wavelet_threshold=1.5):
    """将音频数据导出为 WAV 文件，且同时保存放大前（原始）和放大后（处理后）两个文件用于比较。
    
    处理流程: 原始音频 → 降噪 → 增益放大 → 归一化 → 输出
    
    Args:
        audio_data: 音频数据数组（1D 单声道或 2D 多声道 (N, C)）
        audio_samplerate: 采样率
        output_path: 处理后输出路径（例如 ..._audio.wav）
        gain_db: 增益值(分贝)
        normalize: 是否归一化到最大值(防止削波)
        noise_psd: 噪声功率谱密度（如果提供则进行降噪）
        denoise_method: 降噪方法 ('spectral', 'wiener', 'wavelet', 'adaptive')
        denoise_alpha: 谱减法过减因子
        denoise_beta: 谱减法谱下限因子
        wavelet_type: 小波类型
        wavelet_level: 小波分解层数
        wavelet_threshold: 小波阈值缩放因子
    """
    try:
        print("\n" + "="*60)
        print("音频处理流程:")
        print("="*60)
        
        # 将输入转换为浮点以便处理（保留原始拷贝用于保存）
        audio_original = audio_data.astype(np.float64)
        audio_processed = audio_original.copy()
        audio_denoised = None
        
        # 步骤1: 降噪处理
        if denoise_method == 'none':
            print("步骤 1/3: 跳过降噪 (方法=none)")
        elif denoise_method == 'wavelet':
            print(f"步骤 1/3: 小波降噪 (方法={denoise_method})...")
            audio_denoised = reduce_noise_wavelet(
                audio_processed, 
                wavelet=wavelet_type, 
                level=wavelet_level,
                threshold_scale=wavelet_threshold
            )
            audio_processed = audio_denoised.copy()
            rms_before = np.sqrt(np.mean(audio_original**2))
            rms_after = np.sqrt(np.mean(audio_denoised**2))
            print(f"  降噪完成: RMS {rms_before:.6f} → {rms_after:.6f} (变化 {(rms_after/rms_before-1)*100:+.1f}%)")
        elif noise_psd is not None:
            print(f"步骤 1/3: 降噪处理 (方法={denoise_method})...")
            if denoise_method == 'spectral':
                audio_denoised = reduce_noise_spectral_subtraction(
                    audio_processed, noise_psd, audio_samplerate,
                    alpha=denoise_alpha, beta=denoise_beta
                )
            elif denoise_method == 'wiener':
                audio_denoised = reduce_noise_wiener(
                    audio_processed, noise_psd, audio_samplerate
                )
            elif denoise_method == 'adaptive':
                audio_denoised = reduce_noise_adaptive(
                    audio_processed, noise_psd, audio_samplerate,
                    spectral_alpha=denoise_alpha, spectral_beta=denoise_beta
                )
            else:
                print(f"  未知降噪方法: {denoise_method}, 使用维纳滤波")
                audio_denoised = reduce_noise_wiener(
                    audio_processed, noise_psd, audio_samplerate
                )
            
            audio_processed = audio_denoised.copy()
            rms_before = np.sqrt(np.mean(audio_original**2))
            rms_after = np.sqrt(np.mean(audio_denoised**2))
            print(f"  降噪完成: RMS {rms_before:.6f} → {rms_after:.6f} (变化 {(rms_after/rms_before-1)*100:+.1f}%)")
        else:
            print("步骤 1/3: 跳过降噪 (未提供底噪样本且非小波方法)")
        
        # 步骤2: 应用增益 (分贝转线性: 10^(dB/20))
        if gain_db != 0:
            print(f"步骤 2/3: 应用增益 {gain_db:+.1f} dB...")
            gain_linear = 10 ** (gain_db / 20.0)
            rms_before_gain = np.sqrt(np.mean(audio_processed**2))
            audio_processed = audio_processed * gain_linear
            rms_after_gain = np.sqrt(np.mean(audio_processed**2))
            print(f"  增益完成: 放大 {gain_linear:.2f} 倍, RMS {rms_before_gain:.6f} → {rms_after_gain:.6f}")
        else:
            print("步骤 2/3: 跳过增益 (gain=0 dB)")
        
        # 步骤3: 归一化处理(防止削波失真)
        if normalize:
            print("步骤 3/3: 归一化处理...")
            max_val = np.abs(audio_processed).max()
            if max_val > 0:
                audio_processed = audio_processed / max_val * 0.95  # 留5%余量
                print(f"  归一化完成: 峰值 {max_val:.6f} → 0.95 (留5%余量)")
            else:
                print("  跳过归一化: 音频为静音")
        else:
            print("步骤 3/3: 跳过归一化")
            # 检查可能的削波
            max_val = np.abs(audio_processed).max()
            if max_val > 1.0:
                print(f"  ⚠️  警告: 峰值={max_val:.2f} > 1.0, 可能削波! 建议使用 --audio-normalize")
        
        print("="*60)
        print("处理完成! 输出文件:")
        print("="*60)
        
        # 生成可视化对比图（原始 vs 降噪 vs 处理后）
        output_path_prefix = os.path.splitext(output_path)[0]
        visualize_audio(audio_original, audio_processed, audio_samplerate, output_path_prefix, audio_denoised)
        
        # 准备写入：soundfile 接受 float32 或 int 类型，保持通道维度
        def _prepare_for_write(arr):
            # 如果为标量或空则返回空数组
            if arr is None:
                return arr
            a = np.asarray(arr)
            if a.ndim == 0:
                return a.reshape(-1).astype(np.float32)
            if a.ndim == 1:
                return a.astype(np.float32)
            if a.ndim == 2:
                return a.astype(np.float32)
            # 对于不常见的维度，尽量展平为一维
            return a.reshape(-1).astype(np.float32)
        
        # 写出原始、降噪（如果有）与处理后文件
        orig_wav = output_path_prefix + "_original.wav"
        proc_wav = output_path  # 保持传入的目标文件名为处理后音频
        
        try:
            sf.write(orig_wav, _prepare_for_write(audio_original), audio_samplerate)
            print(f"  - 原始音频: {orig_wav}")
            
            if audio_denoised is not None:
                denoised_wav = output_path_prefix + "_denoised.wav"
                sf.write(denoised_wav, _prepare_for_write(audio_denoised), audio_samplerate)
                print(f"  - 降噪音频: {denoised_wav}")
            
            sf.write(proc_wav, _prepare_for_write(audio_processed), audio_samplerate)
            print(f"  - 处理后音频 (降噪+增益): {proc_wav}")
            print("="*60 + "\n")
            return True
        except Exception as e:
            print(f"写入 WAV 文件失败: {e}")
            return False
    except Exception as e:
        print(f"导出音频失败: {e}")
        return False

def main():
    parser = argparse.ArgumentParser(description="Convert recorded h5 to CSV + mp4s")
    parser.add_argument("--h5file", help="输入 h5 文件路径",default="white_bottle_cls/white_bottle_episode_4_20251009_231633.h5")
    parser.add_argument("--outdir", "-o", default="extracted_h5", help="输出目录（默认同 h5same dir + _converted）")
    parser.add_argument("--fps", type=int, default=15, help="导出视频的帧率（默认 15）")
    parser.add_argument("--audio-gain", type=float, default=20, help="音频增益(分贝), 例如 20 表示放大约10倍 (默认 20)")
    parser.add_argument("--audio-normalize", action="store_true", help="归一化音频到最大值,防止削波失真")
    parser.add_argument("--noise-file", type=str, default='wav_padding.wav', help="底噪样本文件路径 (例如 wav_padding.wav)")
    parser.add_argument("--denoise-method", type=str, default='spectral', 
                       choices=['spectral', 'wiener', 'wavelet', 'adaptive', 'none'],
                       help="降噪方法: spectral(谱减法), wiener(维纳滤波,推荐), wavelet(小波降噪), adaptive(自适应), none(不降噪)")
    parser.add_argument("--denoise-alpha", type=float, default=3.0, help="谱减法/自适应过减因子 (推荐 1.5-3.0, 默认 2.5)")
    parser.add_argument("--denoise-beta", type=float, default=0.2, help="谱减法/自适应谱下限因子 (推荐 0.0-0.2, 默认 0.05)")
    parser.add_argument("--wavelet-type", type=str, default='db4', help="小波类型: db4, sym4, coif1 等 (默认 db4)")
    parser.add_argument("--wavelet-level", type=int, default=2, help="小波分解层数 (默认 4)")
    parser.add_argument("--wavelet-threshold", type=float, default=1.5, help="小波阈值缩放因子 (默认 1.5)")
    args = parser.parse_args()

    h5path = Path(args.h5file)
    if not h5path.exists():
        print("h5 文件不存在:", h5path)
        sys.exit(1)

    if args.outdir is None:
        outdir = h5path.parent / (h5path.stem + "_converted")
    else:
        outdir = Path(args.outdir)
    ensure_dir(outdir)

    # 加载底噪样本（如果提供）
    noise_psd = None
    if args.noise_file:
        noise_file_path = Path(args.noise_file)
        if noise_file_path.exists():
            noise_psd, noise_sr = load_noise_profile(str(noise_file_path))
            if noise_psd is None:
                print("警告: 底噪样本加载失败，将跳过降噪处理")
        else:
            print(f"警告: 底噪样本文件不存在: {noise_file_path}")

    with h5py.File(str(h5path), "r") as f:
        meta = {}
        if "meta" in f:
            for k, v in f["meta"].attrs.items():
                try:
                    meta[k] = v
                except Exception:
                    meta[k] = str(v)

        # helper to read camera keys (no suffix, _r, _l)
        cams = {
            "h": {"rgb_sizes": "rgb_sizes", "rgb_data": "rgb_data", "depth_sizes": "depth_sizes", "depth_data": "depth_data", "K": "K"},
            "r": {"rgb_sizes": "rgb_sizes_r", "rgb_data": "rgb_data_r", "depth_sizes": "depth_sizes_r", "depth_data": "depth_data_r", "K": "K_r"},
            "l": {"rgb_sizes": "rgb_sizes_l", "rgb_data": "rgb_data_l", "depth_sizes": "depth_sizes_l", "depth_data": "depth_data_l", "K": "K_l"},
        }

        cam_blobs = {}
        cam_depth_blobs = {}
        cam_K = {}
        cam_depth_dtype = {}
        cam_depth_shape = {}
        for kname, keys in cams.items():
            # rgb
            if keys["rgb_sizes"] in f and keys["rgb_data"] in f:
                sizes = np.array(f[keys["rgb_sizes"]])
                data = np.array(f[keys["rgb_data"]])
                cam_blobs[kname] = read_blob_slices(data, sizes)
            else:
                cam_blobs[kname] = []

            # depth
            if keys["depth_sizes"] in f and keys["depth_data"] in f:
                dsizes = np.array(f[keys["depth_sizes"]])
                ddata = np.array(f[keys["depth_data"]])
                cam_depth_blobs[kname] = read_blob_slices(ddata, dsizes)
            else:
                cam_depth_blobs[kname] = []

            # K
            if keys["K"] in f:
                Kdata = np.array(f[keys["K"]])
                cam_K[kname] = Kdata
            else:
                cam_K[kname] = np.array([])

            # try read meta depth dtype/shape for this cam
            dt_key = f"depth_dtype_{kname}"
            sh_key = f"depth_shape_{kname}"
            dt = meta.get(dt_key, meta.get("depth_dtype", None))
            sh = meta.get(sh_key, meta.get("depth_shape", None))
            cam_depth_dtype[kname] = dt
            cam_depth_shape[kname] = parse_shape_attr(sh)

        # structured arrays
        proprio = np.array(f["proprio"]) if "proprio" in f else np.array([])
        t_arr = np.array(f["t"]) if "t" in f else np.array([])
        
        # 读取音频数据
        audio_data = None
        if "audio" in f:
            audio_data = np.array(f["audio"])
            print(f"发现音频数据，长度: {len(audio_data)}")

    # frames count estimate: use时间戳长度优先，否则用主相机 rgb length
    n_frames = int(len(t_arr)) if len(t_arr) > 0 else max(len(cam_blobs.get("h", [])), len(cam_blobs.get("r", [])), len(cam_blobs.get("l", [])))
    print(f"Detected frames: {n_frames}")

    # build CSV header
    header = ["frame_idx", "t"]
    proprio_len = proprio.shape[1] if (proprio.ndim == 2) else (proprio.shape[0] if proprio.ndim == 1 and n_frames==1 else (proprio.shape[1] if proprio.ndim==2 else 0))
    # safer: if proprio is (Nframes, M) use M; else if 1D repeat length?
    if proprio.ndim == 2:
        proprio_M = proprio.shape[1]
    elif proprio.ndim == 1:
        if len(proprio) == n_frames:
            proprio_M = 1
        else:
            # fallback
            proprio_M = proprio.shape[0]
    else:
        proprio_M = 0

    for i in range(proprio_M):
        header.append(f"proprio_{i}")

    # add K elements per camera (if K available and shaped)
    for cname in ("h","r","l"):
        Kdata = cam_K[cname]
        if Kdata.size == 0:
            continue
        # if Kdata shape is (N,3,3) or (3,3)
        if Kdata.ndim == 3:
            K_M = Kdata.shape[1] * Kdata.shape[2]
            for j in range(K_M):
                header.append(f"K_{cname}_{j}")
        elif Kdata.ndim == 2:
            K_M = Kdata.shape[0] * Kdata.shape[1]
            for j in range(K_M):
                header.append(f"K_{cname}_{j}")

    # depth stats columns
    for cname in ("h","r","l"):
        header += [f"depth_{cname}_mean", f"depth_{cname}_min", f"depth_{cname}_max"]

    # write CSV
    import csv
    csv_path = os.path.join(outdir, h5path.stem + ".csv")
    with open(csv_path, "w", newline="") as csvf:
        writer = csv.writer(csvf)
        writer.writerow(header)
        for i in range(n_frames):
            row = [i]
            tval = float(t_arr[i]) if i < len(t_arr) else float("nan")
            row.append(tval)

            # proprio
            if proprio.size == 0:
                for _ in range(proprio_M):
                    row.append(float("nan"))
            else:
                if proprio.ndim == 2:
                    if i < proprio.shape[0]:
                        for j in range(proprio_M):
                            row.append(float(proprio[i, j]))
                    else:
                        for _ in range(proprio_M):
                            row.append(float("nan"))
                elif proprio.ndim == 1:
                    # if single column repeated or single frame:
                    if len(proprio) == n_frames:
                        row.append(float(proprio[i]))
                        for _ in range(proprio_M-1):
                            row.append(float("nan"))
                    else:
                        # assume it's a single vector
                        for val in proprio:
                            row.append(float(val))
                else:
                    for _ in range(proprio_M):
                        row.append(float("nan"))

            # K entries
            for cname in ("h","r","l"):
                Kdata = cam_K[cname]
                if Kdata.size == 0:
                    continue
                if Kdata.ndim == 3:
                    if i < Kdata.shape[0]:
                        Kflat = np.asarray(Kdata[i]).reshape(-1)
                    else:
                        Kflat = np.full(Kdata.shape[1]*Kdata.shape[2], np.nan)
                    for v in Kflat:
                        row.append(float(v))
                elif Kdata.ndim == 2:
                    Kflat = np.asarray(Kdata).reshape(-1)
                    for v in Kflat:
                        row.append(float(v))
                else:
                    # single value?
                    row.append(float(np.asarray(Kdata).reshape(-1)[0]))

            # depth stats per camera
            for cname in ("h","r","l"):
                depth_blobs = cam_depth_blobs.get(cname, [])
                if i < len(depth_blobs):
                    d = try_decode_depth(depth_blobs[i], cam_depth_dtype.get(cname), cam_depth_shape.get(cname))
                    if d is None:
                        row += [float("nan"), float("nan"), float("nan")]
                    else:
                        # 如果为图像，展平成一维后计算
                        da = np.asarray(d).reshape(-1)
                        if da.size == 0:
                            row += [float("nan"), float("nan"), float("nan")]
                        else:
                            row += [float(np.nanmean(da)), float(np.nanmin(da)), float(np.nanmax(da))]
                else:
                    row += [float("nan"), float("nan"), float("nan")]

            writer.writerow(row)

    print("CSV saved to:", csv_path)

    # 导出音频为 WAV 文件
    if audio_data is not None:
        # 从元数据中获取音频参数
        audio_samplerate = meta.get("audio_samplerate", 44100)  # 默认采样率
        audio_channels = meta.get("audio_channels", 1)  # 默认单声道
        audio_duration = meta.get("audio_duration", len(audio_data) / audio_samplerate)
        
        wav_path = os.path.join(outdir, h5path.stem + "_audio.wav")
        
        print(f"导出音频: 采样率={audio_samplerate}Hz, 声道数={audio_channels}, 时长={audio_duration:.2f}秒")
        print(f"降噪方法: {args.denoise_method}")
        if args.denoise_method in ['spectral', 'adaptive'] and noise_psd is not None:
            print(f"降噪参数: alpha={args.denoise_alpha}, beta={args.denoise_beta}")
        elif args.denoise_method == 'wavelet':
            print(f"小波参数: type={args.wavelet_type}, level={args.wavelet_level}, threshold={args.wavelet_threshold}")
        
        if export_audio_to_wav(audio_data, int(audio_samplerate), wav_path, 
                              gain_db=args.audio_gain, normalize=args.audio_normalize,
                              noise_psd=noise_psd, denoise_method=args.denoise_method,
                              denoise_alpha=args.denoise_alpha, denoise_beta=args.denoise_beta,
                              wavelet_type=args.wavelet_type, wavelet_level=args.wavelet_level,
                              wavelet_threshold=args.wavelet_threshold):
            print(f"音频已导出到: {wav_path}")
        else:
            print("音频导出失败")
    else:
        print("未发现音频数据")

    # 导出每个相机的图片并用 ffmpeg 生成 mp4
    videos = {}
    for cname, blobs in cam_blobs.items():
        if len(blobs) == 0:
            continue
        cam_out = os.path.join(outdir, f"cam_{cname}")
        ensure_dir(cam_out)
        print(f"Exporting {len(blobs)} images for cam_{cname} ...")
        mp4 = export_images_and_video(blobs, cam_out, fps=args.fps, prefix="frame")
        videos[cname] = mp4
        if mp4:
            print(f"cam_{cname} video -> {mp4}")
        else:
            print(f"cam_{cname} video generation failed")

    print("完成。输出目录:", outdir)

if __name__ == "__main__":
    main()