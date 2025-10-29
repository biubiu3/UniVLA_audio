#!/usr/bin/env python3
"""
从已筛选的 episode (.h5) 中导出每帧音频为独立的 WAV 文件。
支持两种情况：
 - audio dataset 为 (n_frames, samples[, channels])：逐帧直接写出
 - audio dataset 为 1D 原始流且存在 t 时间数组：按每帧时间点向前截取 --audio-duration 秒
"""
import os
import argparse
import h5py
import numpy as np
import soundfile as sf

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def write_wav(path, data, samplerate):
    # soundfile 接受 (n_samples,) 或 (n_samples, n_channels)
    sf.write(path, data, samplerate)
    print(f"  -> {path}")

def process_file(h5_path, out_dir, audio_duration, samplerate_override):
    print(f"Processing file: {h5_path}")
    with h5py.File(h5_path, 'r') as f:
        if 'audio' not in f:
            print("  No 'audio' dataset found, skipping.")
            return

        audio_ds = f['audio']
        audio = audio_ds[...]
        # 尝试从 meta 或 attrs 中读取采样率（优先 meta.attrs）
        samplerate = None
        if 'meta' in f and hasattr(f['meta'], 'attrs'):
            try:
                samplerate = int(f['meta'].attrs.get('audio_samplerate', samplerate_override or 16000))
            except Exception:
                samplerate = samplerate_override
        else:
            try:
                samplerate = int(f.attrs.get('audio_samplerate', samplerate_override or 16000))
            except Exception:
                samplerate = samplerate_override

        samplerate = int(samplerate or 16000)

        # 输出目录以文件名为子文件夹
        base = os.path.splitext(os.path.basename(h5_path))[0]
        file_out_dir = os.path.join(out_dir, base)
        ensure_dir(file_out_dir)

        # 尝试读取 t（如果存在）
        t = f['t'][...] if 't' in f else None

        # 情况1：audio 已经是分帧矩阵 (n_frames, samples[, channels])
        if audio.ndim == 2 and t is not None and audio.shape[0] == len(t):
            # (n_frames, samples) 或 (n_frames, samples*channels) 的情况
            n_frames = audio.shape[0]
            for i in range(n_frames):
                frame_audio = audio[i]
                # 若 frame_audio 为 1D，写为单声道；若为 2D（samples, channels）亦可直接写出
                out_path = os.path.join(file_out_dir, f"frame_{i:04d}.wav")
                write_wav(out_path, frame_audio.astype(np.float32), samplerate)
            print(f"  Extracted {n_frames} frames (matrix with matching t) -> {file_out_dir}")
            return

        # 另外一种常见的分帧格式：audio.ndim==2 且 channels 在最后维度（例如 (n_frames, samples, channels) 被读为 3D）
        if audio.ndim == 3 and audio.shape[0] > 1:
            n_frames = audio.shape[0]
            for i in range(n_frames):
                frame_audio = audio[i]
                out_path = os.path.join(file_out_dir, f"frame_{i:04d}.wav")
                write_wav(out_path, frame_audio.astype(np.float32), samplerate)
            print(f"  Extracted {n_frames} frames (3D matrix) -> {file_out_dir}")
            return

        # 情况2：audio 为 1D 原始流或被认为是流（samples,) / (samples, channels)
        if audio.ndim == 1 or (audio.ndim == 2 and (t is None or audio.shape[0] != len(t))):
            # 如果是多通道流 (samples, channels) 将其转为单声道（平均）
            if audio.ndim == 2:
                # 假设格式为 (n_samples, channels)
                if audio.shape[0] > audio.shape[1]:
                    audio_stream = audio
                else:
                    # 退化情况：可能是 (channels, samples) -> 转置
                    audio_stream = audio.T
                if audio_stream.ndim == 2:
                    audio_stream = np.mean(audio_stream, axis=1)
            else:
                audio_stream = audio

            if t is None:
                print("  audio appears to be a stream but no 't' dataset found. Use --audio-duration with --samplerate to split or skip.")
                print("  Skipping file.")
                return

            if len(t) == 0:
                print("  't' is empty, skipping.")
                return

            total_audio_seconds = len(audio_stream) / samplerate
            print(f"  Detected samplerate={samplerate}, audio length={total_audio_seconds:.3f}s, t length={len(t)}")

            # 为每帧按 current_time 向前截取 audio_duration 秒
            frame_count = len(t)
            target_samples = int(round(audio_duration * samplerate))
            for i in range(frame_count):
                idx = min(i, len(t) - 1)
                current_time = float(t[idx])
                start_time = max(float(t[0]), current_time - audio_duration)
                end_time = current_time

                rel_start = start_time - float(t[0])
                rel_end = end_time - float(t[0])

                start_sample = max(0, int(round(rel_start * samplerate)))
                end_sample = min(len(audio_stream), int(round(rel_end * samplerate)))

                if start_sample < end_sample:
                    frame_audio = audio_stream[start_sample:end_sample]
                    # pad 到 target_samples（前填充静音）
                    if len(frame_audio) < target_samples:
                        pad = target_samples - len(frame_audio)
                        frame_audio = np.pad(frame_audio, (pad, 0), mode='constant', constant_values=0)
                    elif len(frame_audio) > target_samples:
                        frame_audio = frame_audio[-target_samples:]
                else:
                    frame_audio = np.zeros(target_samples, dtype=audio_stream.dtype)

                out_path = os.path.join(file_out_dir, f"frame_{i:04d}.wav")
                # soundfile 需要 float 或 int 数据
                write_wav(out_path, frame_audio.astype(np.float32), samplerate)
                if i < 3:
                    print(f"    frame {i}: time={current_time:.3f}s, samples={start_sample}-{end_sample}, wrote {out_path}")

            print(f"  Extracted {frame_count} frames (from stream) -> {file_out_dir}")
            return

        # 其他奇怪的形状
        print(f"  Unsupported audio shape: {audio.shape}, skipping.")

def collect_h5_files(input_path):
    if os.path.isdir(input_path):
        files = [os.path.join(input_path, p) for p in sorted(os.listdir(input_path)) if p.lower().endswith('.h5')]
        return files
    elif os.path.isfile(input_path) and input_path.lower().endswith('.h5'):
        return [input_path]
    else:
        return []

def main():
    parser = argparse.ArgumentParser(description="从已筛选的 episode 导出每帧音频为 WAV 文件")
    parser.add_argument("--input", "-i", default='white_bottle_full_filtered/white_bottle_episode_59_20251012_121621.h5', help="单个 .h5 文件或包含 .h5 的目录")
    parser.add_argument("--output", "-o", default='output_audio', help="输出目录（每个 episode 会有子目录）")
    parser.add_argument("--audio-duration", type=float, default=1.0, help="当 audio 为流时，每帧截取的时长（秒），默认 8.0")
    parser.add_argument("--samplerate", type=int, default=16000, help="音频采样率（若无法从文件读取时使用），默认 16000")
    args = parser.parse_args()

    files = collect_h5_files(args.input)
    if not files:
        print("No .h5 files found at input.")
        return

    ensure_dir(args.output)
    for fpath in files:
        try:
            process_file(fpath, args.output, args.audio_duration, args.samplerate)
        except Exception as e:
            print(f"Error processing {fpath}: {e}")

if __name__ == "__main__":
    main()