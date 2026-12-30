import cv2
import numpy as np
import random


def add_gaussian_noise(image, strength_range=(15, 60)):
    # 随机生成当前图片的噪声强度（标准差）
    sigma = random.uniform(*strength_range)
    # 生成与图片同尺寸的高斯噪声
    noise = np.random.normal(0, sigma, image.shape).astype(np.float32)
    # 将噪声叠加到原图上
    noisy_image = image.astype(np.float32) + noise
    # 截断超出 [0, 255] 范围的像素值，并转换回 uint8
    noisy_image = np.clip(noisy_image, 0, 255).astype(np.uint8)
    return noisy_image


if __name__ == "__main__":
    # 1. 指定图片路径
    file_path = r"图片路径"
    # 2. 读取图片
    img = cv2.imread(file_path)
    # 3. 添加高斯噪声
    noisy_img = add_gaussian_noise(img, strength_range=(15, 60))
    # 4. 覆盖原文件 (保持文件名和路径不变)
    cv2.imwrite(file_path, noisy_img)
    print(f"已加噪并覆盖: {file_path}")