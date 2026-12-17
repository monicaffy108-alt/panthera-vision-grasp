"""
演示用简易 GUI
================
一个简单的 tkinter 界面，用来展示视觉抓取系统
左边：摄像头画面 + 检测结果
右边：控制按钮 + 状态信息
"""
import cv2
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
import threading
import time


class GraspGUI:
    """抓取系统 GUI"""

    def __init__(self, system):
        self.system = system
        self.root = tk.Tk()
        self.root.title("🤖 视觉引导机械臂抓取系统")
        self.root.geometry("1000x600")

        # 状态变量
        self.is_running = False
        self.current_target = tk.StringVar(value="cup")
        self.status_text = tk.StringVar(value="系统就绪")

        self._build_ui()

    def _build_ui(self):
        """构建界面"""
        # 左边：视频区域
        left_frame = ttk.Frame(self.root, padding=10)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        ttk.Label(left_frame, text="实时画面", font=("Arial", 14, "bold")).pack(pady=5)
        self.video_label = ttk.Label(left_frame)
        self.video_label.pack(fill=tk.BOTH, expand=True)

        # 右边：控制面板
        right_frame = ttk.Frame(self.root, padding=10, width=300)
        right_frame.pack(side=tk.RIGHT, fill=tk.Y)
        right_frame.pack_propagate(False)

        ttk.Label(right_frame, text="控制面板", font=("Arial", 14, "bold")).pack(pady=5)

        # 目标选择
        ttk.Label(right_frame, text="目标物体:").pack(anchor=tk.W, pady=(10, 5))
        target_combo = ttk.Combobox(right_frame, textvariable=self.current_target,
                                    values=["cup", "bottle", "book", "mouse", "cell phone"])
        target_combo.pack(fill=tk.X)

        # 抓取按钮
        ttk.Button(right_frame, text="🎯 抓取目标", command=self.on_grasp,
                   style="Accent.TButton").pack(fill=tk.X, pady=15)

        # 回零按钮
        ttk.Button(right_frame, text="🏠 回零位", command=self.on_home).pack(fill=tk.X, pady=5)

        # 打开/关闭夹爪
        btn_frame = ttk.Frame(right_frame)
        btn_frame.pack(fill=tk.X, pady=5)
        ttk.Button(btn_frame, text="打开夹爪", command=self.on_open_gripper).pack(side=tk.LEFT, expand=True, fill=tk.X)
        ttk.Button(btn_frame, text="关闭夹爪", command=self.on_close_gripper).pack(side=tk.RIGHT, expand=True, fill=tk.X)

        # 分隔线
        ttk.Separator(right_frame, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=15)

        # 状态显示
        ttk.Label(right_frame, text="状态信息", font=("Arial", 12, "bold")).pack(anchor=tk.W)
        ttk.Label(right_frame, textvariable=self.status_text,
                  wraplength=280, justify=tk.LEFT).pack(anchor=tk.W, pady=5)

        # 检测结果
        ttk.Label(right_frame, text="检测结果", font=("Arial", 12, "bold")).pack(anchor=tk.W, pady=(15, 5))
        self.detection_info = tk.Text(right_frame, height=8, width=35)
        self.detection_info.pack(fill=tk.X)
        self.detection_info.insert(tk.END, "等待检测...\n")
        self.detection_info.config(state=tk.DISABLED)

    def on_grasp(self):
        """抓取按钮"""
        target = self.current_target.get()
        self.set_status(f"正在抓取 {target}...")

        # 在线程里执行，不卡界面
        def do_grasp():
            success = self.system.grasp_object(target)
            if success:
                self.set_status(f"✅ 抓取 {target} 完成！")
            else:
                self.set_status(f"❌ 抓取 {target} 失败")

        threading.Thread(target=do_grasp, daemon=True).start()

    def on_home(self):
        """回零位"""
        self.set_status("正在回零位...")
        if self.system.arm:
            def do_home():
                self.system.arm.go_home()
                self.set_status("✅ 已到零位")
            threading.Thread(target=do_home, daemon=True).start()
        else:
            self.set_status("⚠️  机械臂未连接")

    def on_open_gripper(self):
        if self.system.arm:
            self.system.arm.open_gripper()
            self.set_status("夹爪已打开")
        else:
            self.set_status("⚠️  机械臂未连接")

    def on_close_gripper(self):
        if self.system.arm:
            self.system.arm.close_gripper()
            self.set_status("夹爪已关闭")
        else:
            self.set_status("⚠️  机械臂未连接")

    def set_status(self, text):
        self.status_text.set(text)

    def update_detections(self, detections):
        """更新检测结果显示"""
        self.detection_info.config(state=tk.NORMAL)
        self.detection_info.delete(1.0, tk.END)
        if detections:
            for d in detections:
                self.detection_info.insert(tk.END,
                    f"{d['class_name']}: {d['confidence']:.0%}\n")
        else:
            self.detection_info.insert(tk.END, "未检测到物体\n")
        self.detection_info.config(state=tk.DISABLED)

    def update_frame(self, frame, detections):
        """更新视频帧"""
        # OpenCV BGR -> RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)
        img = img.resize((640, 480), Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(img)
        self.video_label.config(image=photo)
        self.video_label.image = photo

        # 更新检测结果
        self.update_detections(detections)

    def run(self):
        """启动 GUI"""
        self.is_running = True

        # 视频更新线程
        def video_loop():
            while self.is_running and self.system.cap:
                ret, frame = self.system.cap.read()
                if ret:
                    detections = self.system.detect_objects(frame)
                    # 画框
                    for d in detections:
                        x1, y1, x2, y2 = d['bbox']
                        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                        cv2.putText(frame, f"{d['class_name']} {d['confidence']:.0%}",
                                   (int(x1), int(y1)-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                    # 在主线程更新 UI
                    self.root.after(0, lambda f=frame, d=detections: self.update_frame(f, d))
                time.sleep(0.03)  # ~30fps

        threading.Thread(target=video_loop, daemon=True).start()
        self.root.mainloop()
        self.is_running = False


if __name__ == "__main__":
    print("这个 GUI 需要和视觉抓取系统一起使用")
    print("示例:")
    print("  from vision_grasp_main import VisionGraspSystem")
    print("  from gui_demo import GraspGUI")
    print("  system = VisionGraspSystem()")
    print("  system.connect_camera()")
    print("  gui = GraspGUI(system)")
    print("  gui.run()")
