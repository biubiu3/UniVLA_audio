import numpy as np
import warnings
import h5py
import os
import threading
import time
import rospy
import sapien
warnings.filterwarnings("ignore")
import cv2
import zlib
import sounddevice as sd
import soundfile as sf

from gsnet.my_vis_grasp3 import GSNET # graspnet
from detector import Detector # groundingdino
from franka_utils.joint_impedance_control import Franka3
from camera_utils.camera_zed import CameraGimbal
from camera_utils.camera import Camera_hand
from arm_utils.franka_pytorch import FrankaPytorch
from arm_utils.mplib_wrapper import MplibWrapper
from franka_utils.camera_info import Tcam2base
from franka_utils.camera_info import cfg


class DataRecorder:  
    def __init__(self, save_dir="./episodes", sample_hz=15, audio_device=3, audio_samplerate=96000):
        self.save_dir = save_dir
        self.sample_hz = sample_hz
        self.audio_device = audio_device
        self.audio_samplerate = audio_samplerate
        self._buf = None
        self._thread = None
        self._stop = threading.Event()
        self._meta = {}
        
        # 音频录制相关
        self._audio_frames = []
        self._audio_thread = None
        self._audio_stop = threading.Event()
        self._audio_recording = False
        
        os.makedirs(self.save_dir, exist_ok=True)

    def start_episode(self, grasper, meta=None):
        
        self._buf = {
            "rgb": [],
            "depth": [],
            "K": [],
            "proprio": [],
            "t": [],
        }
        self._meta = {} if meta is None else dict(meta)
        self._stop.clear()
        
        self._thread = threading.Thread(target=self._loop, args=(grasper,))
        self._thread.daemon = True
        self._thread.start()

    def start_audio_recording(self):
        """开始音频录制"""
        if self._audio_recording:
            return
        
        self._audio_frames = []
        self._audio_stop.clear()
        self._audio_recording = True
        
        self._audio_thread = threading.Thread(target=self._audio_loop)
        self._audio_thread.daemon = True
        self._audio_thread.start()
        device_info = sd.query_devices(self.audio_device)
        device_name = device_info['name'] if device_info else str(self.audio_device)
        print(f"开始音频录制 - 设备 {self.audio_device}: {device_name}, 采样率 {self.audio_samplerate}")

    def _audio_loop(self):
        """音频录制循环"""
        def audio_callback(indata, frames, time_info, status):
            if status:
                print(f"音频状态: {status}")
            if not self._audio_stop.is_set():
                self._audio_frames.append(indata.copy())

        try:
            with sd.InputStream(
                device=self.audio_device, 
                channels=1,  # 单声道
                samplerate=self.audio_samplerate, 
                callback=audio_callback
            ):
                while not self._audio_stop.is_set():
                    sd.sleep(100)  # 100ms 间隔检查
        except Exception as e:
            print(f"音频录制出错: {e}")

    def stop_audio_recording(self):
        """停止音频录制并返回音频数据"""
        if not self._audio_recording:
            return None
        
        self._audio_stop.set()
        if self._audio_thread is not None:
            self._audio_thread.join()
        
        self._audio_recording = False
        
        if self._audio_frames:
            audio_data = np.concatenate(self._audio_frames, axis=0)
            print(f"音频录制完成 - 时长: {len(audio_data) / self.audio_samplerate:.2f}秒")
            return audio_data
        else:
            print("未录制到音频数据")
            return None

    def _loop(self, grasper):
        period = 1.0 / float(self.sample_hz)
        while not self._stop.is_set():
            # 连续采集图像与 proprio
            rgb, depth, K = grasper.capture()
            # 转换 r 和 b 通道
            rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
            # 修改为记录包含夹爪状态的8维向量
            qpos = grasper.franka.qpos_with_gripper
            t = rospy.get_time()

            # compress rgb as JPEG bytes
            try:
                ok, enc = cv2.imencode('.jpg', rgb, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                if ok:
                    rgb_bytes = enc.tobytes()
                else:
                    rgb_bytes = np.asarray(rgb).tobytes()
            except Exception:
                rgb_bytes = np.asarray(rgb).tobytes()

            # compress depth with zlib and record dtype/shape once
            depth_arr = np.asarray(depth)
            try:
                depth_bytes = zlib.compress(depth_arr.tobytes())
                if "depth_dtype" not in self._meta:
                    self._meta["depth_dtype"] = str(depth_arr.dtype)
                if "depth_shape" not in self._meta:
                    self._meta["depth_shape"] = tuple(depth_arr.shape)
            except Exception:
                depth_bytes = depth_arr.tobytes()

            self._buf["rgb"].append(rgb_bytes)
            self._buf["depth"].append(depth_bytes)
            self._buf["K"].append(np.asarray(K))
            self._buf["proprio"].append(np.asarray(qpos))
            self._buf["t"].append(t)

            time.sleep(period)

    def stop_and_save(self, filename_base, audio_data=None):

        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        # get buffered data; rgb/depth are lists of bytes
        rgb_list = list(self._buf["rgb"]) if self._buf and self._buf["rgb"] is not None else []
        depth_list = list(self._buf["depth"]) if self._buf and self._buf["depth"] is not None else []
        K = np.asarray(self._buf["K"]) if self._buf and self._buf["K"] is not None else np.array([])
        proprio = np.asarray(self._buf["proprio"]) if self._buf and self._buf["proprio"] is not None else np.array([])
        t = np.asarray(self._buf["t"]) if self._buf and self._buf["t"] is not None else np.array([])

        ts = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        out_path = os.path.join(self.save_dir, f"{filename_base}_{ts}.h5")

        # variable-length bytes dtype
        vlen_dt = h5py.special_dtype(vlen=bytes)

        with h5py.File(out_path, "w") as f:
            # 存储RGB图像数据为字节数组
            if rgb_list:
                # 创建一个数据集来存储每个图像的大小
                rgb_sizes = [len(rgb) for rgb in rgb_list]
                f.create_dataset("rgb_sizes", data=np.array(rgb_sizes, dtype=np.int64))
                
                # 将所有图像数据连接成一个大字节数组
                rgb_data = b''.join(rgb_list)
                f.create_dataset("rgb_data", data=np.frombuffer(rgb_data, dtype=np.uint8))
            
            # 存储深度数据为字节数组
            if depth_list:
                # 创建一个数据集来存储每个深度图像的大小
                depth_sizes = [len(depth) for depth in depth_list]
                f.create_dataset("depth_sizes", data=np.array(depth_sizes, dtype=np.int64))
                
                # 将所有深度数据连接成一个大字节数组
                depth_data = b''.join(depth_list)
                f.create_dataset("depth_data", data=np.frombuffer(depth_data, dtype=np.uint8))

            f.create_dataset("K", data=K)
            f.create_dataset("proprio", data=proprio)
            f.create_dataset("t", data=t)
            
            # 保存音频数据
            if audio_data is not None:
                f.create_dataset("audio", data=audio_data)
                print(f"音频数据已保存到 HDF5 文件")

            meta_grp = f.create_group("meta")
            for k, v in self._meta.items():
                try:
                    meta_grp.attrs[k] = v
                except Exception:
                    meta_grp.attrs[k] = str(v)

            meta_grp.attrs["sample_hz"] = self.sample_hz
            meta_grp.attrs["rgb_encoding"] = "jpg"
            meta_grp.attrs["depth_compression"] = "zlib"
            if "depth_dtype" in self._meta:
                meta_grp.attrs["depth_dtype"] = str(self._meta["depth_dtype"])
            if "depth_shape" in self._meta:
                meta_grp.attrs["depth_shape"] = str(self._meta["depth_shape"])

            # 添加标识符以表明使用了新的存储格式
            meta_grp.attrs["data_format"] = "binary_blob"

            # 保存音频元数据
            if audio_data is not None:
                meta_grp.attrs["audio_device"] = self.audio_device
                meta_grp.attrs["audio_samplerate"] = self.audio_samplerate
                meta_grp.attrs["audio_channels"] = 1
                meta_grp.attrs["audio_duration"] = len(audio_data) / self.audio_samplerate

        self._buf = None
        self._thread = None
        self._meta = {}
        return out_path


class Grasper:
    def __init__(self, cfg, recorder):
        self.franka_ik = FrankaPytorch("chassis_link")

        self._basecam = cfg["use_base_camera"]

        self.franka = Franka3(False)

        self.Tcam2base = cfg["Tcam2base"]
        self.planner = MplibWrapper(self.Tcam2base)

        self.gsnet = GSNET()
        self.detector = Detector()
        if self._basecam:
            self.cam = CameraGimbal() # current use base camera
        else:
            self.cam = Camera_hand()

        self.right_qpos_topdown = cfg["left_qpos_topdown"]
        self.right_place_qpos = cfg["left_place_qpos"]
        self.Tcam_right_topdown2base = cfg["right_topdown_handcam2base"]
        
        self.rate = rospy.Rate(30)

        self.grasps = None
        self.cur_image = None
        self.result = None
        self.result2 = None
        self.pose = None

        self.collector = recorder


    def reset(self):
        self.franka.open()  # 重置时打开夹爪，状态会自动更新为-1
        self.franka.reset(self.right_qpos_topdown)
    


    def capture(self):

        while not rospy.is_shutdown() and self.cam.read() is None:
            rospy.logwarn("camera not start")
            self.rate.sleep()
            continue

        return self.cam.read()



    def detect_pose(self):

        if self.cur_image is None:
            return False


        image, depth, K,  seg = self.cur_image
        grasps, _, grasp_meshes = grasper.gsnet.infer(depth, image, seg, K, False)
        self.set_pose(grasps)
        
        self.cur_image = None          

        return True if grasps else False  
    


    def set_image(self, rgb, depth, K, seg=None):
        self.cur_image = [rgb, depth, K, seg]
    


    def set_pose(self, pose):
        self.pose = pose
    


    def plan(self):

        if self.pose is None:
            return False
        
        grasps = self.pose

        select_idx =  -1

        if len(grasps) > 0:
            for i,grasp in enumerate(grasps):
                x,y,z,qx,qy,qz,qw = grasp

                gripper_pose = sapien.Pose([x,y,z],[qw,qx,qy,qz])
                grasp_pos = gripper_pose.to_transformation_matrix()         # 通过Sapien转换成齐次4*4外参矩阵

                if self._basecam:
                    Tg = self.Tcam2base @ grasp_pos             # base camera，后续的Tg计算已经都是机械臂base坐标系
                else:
                    Tg = self.Tcam_right_topdown2base @ grasp_pos  

                g_xyz = Tg[:3, 3] + Tg[:3, 2] * 0.02 
                Tg[:3, 3] = g_xyz

                # plan to pre_grasp pose
                qpos = self.franka.qpos             # 22个关节值，第一个是标志位，然后7个为机械臂，最后3个为gripper，之前ikpy中每个臂对应15个值
                print("!!!!!!!!!", qpos)
                
                Tpreg = Tg.copy()
                Tpreg[:3,3] -= Tpreg[:3,2] * 0.1

                (flag,result), _ = self.planner.solve_ptp(Tpreg,qpos, None,None)             # 区分左右臂 ???

                if result is None or len(result) == 0:
                    print(f"预抓取规划失败(位姿{i})")
                    continue
                

                # plan to grasp pose
                qpos_pre = result[-1]

                (flag,result2), _ = self.planner.solve_ptp(Tg,qpos_pre, None,None)           # 区分左右臂 ???
                if result2 is None or len(result2) == 0:
                    print(f"抓取规划失败(位姿{i})")
                    continue


                self.result = result
                self.Tg = Tg
                self.result2 = result2
                select_idx = i

                break

            if select_idx < 0:
                print("top10 pose plan fail")
                return False
        
            print('2 stage plan success')

        else:
            print("No grasp poses generated!")        

        self.pose = None

        return True
    


    def grasp(self):
        franka = self.franka
        result = self.result
        result2 = self.result2

        if result is None or result2 is None:
            return False

        # 开始音频录制
        self.collector.start_audio_recording()

        for i, action in enumerate(result):
            time.sleep(0.08)
            franka.step(action,False)

        for i, action in enumerate(result2):
            time.sleep(0.15)
            franka.step(action,False)

        franka.grasp()

        qpos = franka.qpos
        Tlift = self.Tg.copy()

        Tlift[2, 3] += 0.2              # 4*4矩阵的第三行，第四列，代表z轴方向上的高度

        lift, _ = self.franka_ik.solve_ik(Tlift, None, qpos, None)         # 区分左右臂 ???
        franka.reset(lift,True) 
        time.sleep(0.5)  # 增加等待时间确保到位

        # 记录当前关节位置（抬升后的位置）
        current_qpos = franka.qpos.copy()
        print(f"记录当前关节位置: {current_qpos}")
        
        # 获取第五个关节的当前位置（索引为5）
        joint_5_original = current_qpos[5]  # 第五个关节
        print(f"第五个关节原始位置: {joint_5_original}")
        
        # 创建关节摆动动作
        shake_qpos_positive = current_qpos.copy()
        shake_qpos_negative = current_qpos.copy()
        
        # 设置关节限制（根据Franka机械臂规格调整）
        joint_limit_positive = 1.0  # 正极限
        joint_limit_negative = -2.0  # 负极限
        
        # 运动到正极限
        shake_qpos_positive[5] = joint_limit_positive
        print(f"运动到正极限: {joint_limit_positive}")
        franka.reset(shake_qpos_positive, True)
        time.sleep(0.8)  # 等待运动完成
        
        # 运动到负极限
        shake_qpos_negative[5] = joint_limit_negative
        print(f"运动到负极限: {joint_limit_negative}")
        franka.reset(shake_qpos_negative, True)
        time.sleep(0.8)  # 等待运动完成
        
        # 归位到记录的位置
        print(f"归位到原始位置: {joint_5_original}")
        franka.reset(current_qpos, True)
        time.sleep(0.5)  # 等待归位完成

        # 继续后续动作
        place_pose = self.right_place_qpos
        franka.reset(place_pose,True)
        time.sleep(0.1)

        franka.open()

        # 停止音频录制
        audio_data = self.collector.stop_audio_recording()

        self.result = None
        self.result2 = None
        self.Tg = None

        return True, audio_data


if __name__ == "__main__":


    rospy.init_node("grasper_data_collection")
    rate = rospy.Rate(30)

    # 使用指定的音频设备和采样率
    recorder = DataRecorder(save_dir="./episodes", sample_hz=15, audio_device=3, audio_samplerate=44100)

    grasper = Grasper(cfg, recorder)

    episode_id = 0


    while not rospy.is_shutdown():    
        
        grasper.reset()
        
        # positive_object_query = input("请输入目标物体名称, 例如 'bear': ")
        positive_object_query = "white bottle"
        print(f"正在寻找目标物体：{positive_object_query}")

        image, depth, K = grasper.capture()

        seg = grasper.detector.track_target(image, positive_object_query)

        grasper.set_image(image, depth, K, seg)

        # pcd = grasper.gsnet.get_cloud(depth, image, seg, K, show_seg=True) 
        # 可以继续添加可视化抓取位姿的功能，但是需要考虑到有时候不存在抓取位姿   ???


        if not grasper.detect_pose():
            print("未检测到可用抓取位姿，重新开始！")
            continue

        if not grasper.plan():
            print("规划失败，重新开始！")
            continue


        recorder.start_episode(
            grasper,
            meta={
                "task": "pick_and_place",
                "target": positive_object_query,
                "camera": "base" if grasper._basecam else "hand",
            },
        )



        result = grasper.grasp()
        
        if isinstance(result, tuple):
            flag, audio_data = result
        else:
            flag, audio_data = result, None

        if flag:
            out_path = recorder.stop_and_save(filename_base=f"episode_{episode_id}", audio_data=audio_data)
            print(f"成功完成一次 pick & place，已保存：{out_path}")
            episode_id += 1

            cont = input("是否继续采集？(yes/no): ").strip().lower()
            if cont == "no":
                print("结束采集。")
                break
        else:
            print("抓取失败，回到输入步骤")



        print("成功 Pick & Place !")