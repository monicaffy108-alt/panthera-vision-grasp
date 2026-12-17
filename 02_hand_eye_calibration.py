"""
手眼标定模板 - Eye-to-Hand（相机固定，不随机械臂动）
==================================================
原理：用标定板拍不同机械臂位姿下的照片，计算相机坐标系到机械臂基座坐标系的变换矩阵。

使用步骤：
1. 打印一张棋盘格标定板（A4 纸就行）
2. 把标定板放在机械臂工作范围内
3. 移动机械臂到不同位姿，每次拍一张照片，同时记录机械臂当前位姿
4. 把照片和位姿数据填到下面，运行这个脚本

注意：这是模板代码，需要根据实际情况修改参数
"""
import cv2
import numpy as np

# ==================== 需要修改的参数 ====================

# 棋盘格参数
CHECKERBOARD = (9, 6)  # 棋盘格内角点数量（宽x高），根据你的标定板改
SQUARE_SIZE = 20.0     # 每个格子的大小，单位 mm

# 标定图片路径列表（拍好的照片放进来）
image_paths = [
    # "calib_images/img_01.jpg",
    # "calib_images/img_02.jpg",
    # "calib_images/img_03.jpg",
    # ... 至少拍 15-20 张
]

# 对应的机械臂末端位姿（相对于基座），单位：mm 和 弧度
# 格式：[x, y, z, rx, ry, rz]  或者用齐次变换矩阵
# 需要和图片一一对应
robot_poses = [
    # [x1, y1, z1, rx1, ry1, rz1],
    # [x2, y2, z2, rx2, ry2, rz2],
    # ...
]

# ==================== 标定函数 ====================

def rvec_tvec_to_homogeneous(rvec, tvec):
    """把旋转向量和平移向量转成 4x4 齐次变换矩阵"""
    R, _ = cv2.Rodrigues(rvec)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = tvec.flatten()
    return T

def pose_to_homogeneous(x, y, z, rx, ry, rz):
    """把机械臂位姿(x,y,z,rx,ry,rz)转成 4x4 齐次变换矩阵"""
    # 这里用欧拉角转旋转矩阵，具体要看机械臂的欧拉角约定
    # 常见的是 RZ-RY-RX（固定角）或其他约定，需要和机械臂确认
    R_x = np.array([
        [1, 0, 0],
        [0, np.cos(rx), -np.sin(rx)],
        [0, np.sin(rx), np.cos(rx)]
    ])
    R_y = np.array([
        [np.cos(ry), 0, np.sin(ry)],
        [0, 1, 0],
        [-np.sin(ry), 0, np.cos(ry)]
    ])
    R_z = np.array([
        [np.cos(rz), -np.sin(rz), 0],
        [np.sin(rz), np.cos(rz), 0],
        [0, 0, 1]
    ])
    R = R_z @ R_y @ R_x  # 注意顺序，根据实际情况调整
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [x, y, z]
    return T


def calibrate_hand_eye():
    """手眼标定主函数"""

    if len(image_paths) == 0:
        print("请先填写 image_paths 和 robot_poses！")
        return

    # 准备对象点（棋盘格 3D 坐标）
    objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)
    objp *= SQUARE_SIZE

    obj_points = []  # 3D 点
    img_points = []  # 2D 点
    R_gripper2base_list = []  # 机械臂末端到基座的旋转
    t_gripper2base_list = []  # 机械臂末端到基座的平移
    R_target2cam_list = []    # 标定板到相机的旋转
    t_target2cam_list = []    # 标定板到相机的平移

    # 读取每张图，检测角点
    for i, img_path in enumerate(image_paths):
        print(f"处理图片 {i+1}/{len(image_paths)}: {img_path}")
        img = cv2.imread(img_path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # 检测棋盘格角点
        ret, corners = cv2.findChessboardCorners(gray, CHECKERBOARD, None)

        if ret:
            obj_points.append(objp)
            # 亚像素精化
            corners_refined = cv2.cornerSubPix(
                gray, corners, (11, 11), (-1, -1),
                (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            )
            img_points.append(corners_refined)

            # 画出来看看
            cv2.drawChessboardCorners(img, CHECKERBOARD, corners_refined, ret)
            cv2.imshow('corners', img)
            cv2.waitKey(500)
        else:
            print(f"  警告：第 {i+1} 张图没检测到棋盘格，跳过")
            continue

    cv2.destroyAllWindows()

    if len(obj_points) < 10:
        print(f"只有 {len(obj_points)} 张有效图片，至少需要 10 张！")
        return

    # 相机内参标定
    ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
        obj_points, img_points, gray.shape[::-1], None, None
    )
    print(f"\n相机内参标定完成，重投影误差: {ret:.4f}")
    print(f"相机内参矩阵:\n{mtx}")
    print(f"畸变系数:\n{dist}")

    # 准备手眼标定数据
    for i in range(len(rvecs)):
        # 标定板到相机的变换
        R_target2cam, _ = cv2.Rodrigues(rvecs[i])
        t_target2cam = tvecs[i]
        R_target2cam_list.append(R_target2cam)
        t_target2cam_list.append(t_target2cam)

        # 机械臂末端到基座的变换
        pose = robot_poses[i]
        T_gripper2base = pose_to_homogeneous(*pose)
        R_gripper2base_list.append(T_gripper2base[:3, :3])
        t_gripper2base_list.append(T_gripper2base[:3, 3])

    # 手眼标定（eye-to-hand）
    # 求的是 camera 到 base 的变换：T_cam2base
    R_cam2base, t_cam2base = cv2.calibrateHandEye(
        R_gripper2base_list, t_gripper2base_list,
        R_target2cam_list, t_target2cam_list,
        method=cv2.CALIB_HAND_EYE_TSAI
    )

    T_cam2base = np.eye(4)
    T_cam2base[:3, :3] = R_cam2base
    T_cam2base[:3, 3] = t_cam2base.flatten()

    print(f"\n✅ 手眼标定完成！")
    print(f"相机到基座的变换矩阵 T_cam2base:\n{T_cam2base}")

    # 保存结果
    np.savez('hand_eye_result.npz',
             T_cam2base=T_cam2base,
             camera_matrix=mtx,
             dist_coeffs=dist)
    print("结果已保存到 hand_eye_result.npz")

    return T_cam2base, mtx, dist


if __name__ == "__main__":
    calibrate_hand_eye()
