import os
import open3d as o3d
import numpy as np
import cv2
import matplotlib.cm as cm
import torch

def onlyDepth(depth, save_name):
    cmap = cm.Spectral
    depth = (depth - depth.min()) / (depth.max() - depth.min()) * 255.0
    depth = depth.cpu().detach().numpy()
    depth = depth.astype(np.uint8)
    
    c_depth = (cmap(depth)[:, :, :3] * 255)[:, :, ::-1].astype(np.uint8)
    cv2.imwrite(save_name, c_depth)

def equirectangular_to_xyz(width, height):
    """Convert equirectangular coordinates to spherical 3D coordinates."""
    theta = (np.linspace(0, 2 * np.pi, width)).reshape(1, width)
    phi = (np.linspace(0, np.pi, height)).reshape(height, 1)

    theta, phi = np.meshgrid(theta, phi)

    x = np.sin(phi) * np.cos(theta)
    y = np.sin(phi) * np.sin(theta)
    z = np.cos(phi)
    
    return np.stack((x, y, z), axis=-1)

# Load depth and color images using OpenCV
depth_image = cv2.imread('/home/wangqw/nerf/Depth-Anywhere/outputs/examples/UniFuse/UniFuse_SpatialAudioGen/vigor1.jpg', cv2.IMREAD_GRAYSCALE)  # Read as single-channel grayscale

depth_image_normalized = depth_image.astype(np.float32) / 255.0
depth_map = np.where(depth_image_normalized > 0, 1 / depth_image_normalized, np.inf)
max_depth_value = 30
depth_map = np.where(depth_map == np.inf, 0, depth_map)
depth_map = np.where(depth_map > max_depth_value, max_depth_value, depth_map)

onlyDepth(torch.tensor(depth_map), 'grd_depth.png')
# # Normalize depth map for display (scale to 0-255 range)
# depth_map_normalized = np.uint8((depth_map / max_depth_value) * 255)

# # Save the depth map as an image
# cv2.imwrite('processed_depth.png', depth_map_normalized)

