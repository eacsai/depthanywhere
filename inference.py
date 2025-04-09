import argparse
import os
from typing import List

import cv2
import numpy as np
import torch
from torchvision import transforms
from tqdm import tqdm
import torch.nn.functional as F

from baseline_models.UniFuse.networks import UniFuse
from baseline_models.BiFuseV2 import BiFuse
import sys
sys.path.append("baseline_models/HoHoNet/")
from baseline_models.HoHoNet.lib.model.hohonet import HoHoNet
sys.path.append("baseline_models/EGformer/")
from baseline_models.EGformer.models.egformer import EGDepthModel
from utils.Projection import py360_E2C
# import plotly.graph_objs as go
from PIL import Image

np.bool = np.bool_
np.float = np.float32
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
to_pil_image = transforms.ToPILImage()

import cv2
import matplotlib.cm as cm
def onlyDepth(depth, save_name):
    cmap = cm.Spectral
    depth = (depth - depth.min()) / (depth.max() - depth.min()) * 255.0
    depth = depth.cpu().detach().numpy()
    depth = depth.astype(np.uint8)
    
    c_depth = (cmap(depth)[:, :, :3] * 255)[:, :, ::-1].astype(np.uint8)
    cv2.imwrite(save_name, c_depth)

def equirectangular_to_xyz(width, height, device):
    """Convert equirectangular coordinates to spherical 3D coordinates in OpenCV convention and rotate 90° around Y-axis using PyTorch."""
    # 创建 theta 和 phi 为 1D 张量
    theta = torch.linspace(0, 2 * torch.pi, width, device=device)  # 方位角 [0, 2π]
    phi = torch.linspace(0, torch.pi, height, device=device)       # 仰角 [0, π]
    
    # 生成网格，调整 indexing='ij' 确保符合 PyTorch 约定
    phi, theta = torch.meshgrid(phi, theta, indexing='ij')

    # 计算 OpenCV 形式的 X, Y, Z 坐标
    x = torch.sin(phi) * torch.cos(theta)   # OpenCV X: 右
    y = -torch.cos(phi)                     # OpenCV Y: 下
    z = -torch.sin(phi) * torch.sin(theta)  # OpenCV Z: 前

    # 将 x, y, z 堆叠在一起，并调整维度 (height, width, 3)
    xyz = torch.stack((x, y, z), dim=-1)  # (B, V, H, W, 3)

    # 旋转矩阵 (顺时针旋转 90 度)
    R_y_90 = torch.tensor([
        [0, 0, 1],  
        [0, 1, 0],  
        [-1, 0, 0]
    ], dtype=torch.float32, device=device)

    # 将点云展平进行矩阵乘法 (B*V*H*W, 3) x (3,3)
    xyz_rotated = xyz.reshape(-1, 3) @ R_y_90.T  # 应用旋转

    # 还原形状为 (H, W, 3)
    xyz_rotated = xyz_rotated.view(height, width, 3)

    return xyz_rotated


def get_args() -> argparse.Namespace:
    """Load input arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--input_dir', 
        default='data/examples/sf3d', 
        help='Path to the input directory.')
    parser.add_argument(
        '--pretrained_weight', 
        default='checkpoints/UniFuse/UniFuse_SpatialAudioGen.pth', 
        help='Path to the checkpoint.')
    parser.add_argument(
        '--output_dir', 
        default='outputs/', 
        help='Path to the output directory.')
    args = parser.parse_args()

    # model name
    args.baseline_model = os.path.split(
        os.path.split(args.pretrained_weight)[0]
        )[1]

    # append output dir
    data_name = os.path.basename(os.path.dirname(args.input_dir))
    args.output_dir = os.path.join(args.output_dir, data_name)
    ckpt_name = os.path.splitext(os.path.basename(args.pretrained_weight))[0]
    args.output_dir = os.path.join(args.output_dir, args.baseline_model, ckpt_name)

    args.requires_cube = False
    if args.baseline_model.upper() in ('UNIFUSE'):
        args.requires_cube = True

    if not os.path.isdir(args.input_dir):
        raise FileNotFoundError(f'{args.input_dir} not found!')

    return args


def load_data(input_dir: str) -> List[str]:
    """Load data from input dir."""

    data_extensions = ['.png', '.jpg']
    # get data name
    data_names = [x for x in os.listdir(
        input_dir) if os.path.splitext(x)[-1] in data_extensions]

    return data_names


def load_model(ckpt_path: str, device: str, model_name: str='UniFuse'):
    """Load pretrained model."""

    print(f"Load baseline model: {model_name}'")
    if model_name.upper() == 'UNIFUSE':
        # set arguments
        model_dict = {
            'num_layers': 18,
            'equi_h': 512,
            'equi_w': 1024,
            'pretrained': True,
            'max_depth': 10.0,
            'fusion_type': 'cee',
            'se_in_fusion': True
        }
        model = UniFuse(**model_dict)
    elif model_name.upper() == 'BIFUSEV2':
        # set arguments
        dnet_args = {
            'layers': 34,
            'CE_equi_h': [8, 16, 32, 64, 128, 256, 512]
        }
        model = BiFuse.SupervisedCombinedModel('outputs', dnet_args)
    elif model_name.upper() == 'HOHONET':
        model = HoHoNet(
            emb_dim=256,
            backbone_config={
                'module': 'Resnet',
                'kwargs': {
                    'backbone': 'resnet50'}
            },
            decode_config={
                'module': 'EfficientHeightReduction'},
            refine_config={
                'module': 'TransEn',
                'kwargs': {
                    'position_encode': 256,
                    'num_layers': 1
                    }
            },
            modalities_config={
                'DepthEstimator': {
                    'basis': 'dct',
                    'n_components': 64,
                    'loss': 'l1'
                    }
                }
        )
        model.forward = model.infer
    elif model_name.upper() == 'EGFORMER':
        model = EGDepthModel(hybrid=False)
    else:
        raise NotImplementedError(f'Baseline model {model_name} not implemented!')
    
    # to device
    model.to(device)

    # load pretrained weight
    ckpt = torch.load(ckpt_path)
    model.load_state_dict(ckpt)
    model.eval()
    
    return model


def load_rgb(
        path: str, 
        height: int=512, 
        width: int=1024, 
        device: str='cuda') -> torch.tensor:
    """Load rgb image and return processed tensor."""

    # Define Function
    totensor = transforms.ToTensor()
    normalize = transforms.Normalize(mean=MEAN, std=STD)
    E2C = py360_E2C(equ_h=height, equ_w=width, face_w=(height//2))

    # load rgb
    rgb = cv2.imread(path)
    rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)

    # process size
    rgb = cv2.resize(
        rgb, dsize=(width, height), interpolation=cv2.INTER_CUBIC)
    cube_rgb = E2C.run(rgb)

    # to tensor
    tensor_rgb = totensor(rgb)
    normalize_rgb = normalize(tensor_rgb)
    tensor_cube_rgb = totensor(cube_rgb)
    normalize_cube_rgb = normalize(tensor_cube_rgb)

    # CHW -> BCHW
    normalize_rgb = normalize_rgb.unsqueeze(0)
    normalize_cube_rgb = normalize_cube_rgb.unsqueeze(0)
    for b in range(6):
        start = 256 * b
        stop = 256 * (b+1)
        cube = to_pil_image(tensor_cube_rgb[..., start:stop])
        cube.save(f'cube_{b}.png')
    # to device
    normalize_rgb = normalize_rgb.to(device)
    normalize_cube_rgb = normalize_cube_rgb.to(device)

    return normalize_rgb, normalize_cube_rgb

def forward_project(image_tensor, depth, meter_per_pixel, sat_width=512):
    B, C, grd_H, grd_W = image_tensor.shape
    image_tensor = image_tensor.permute(0,2,3,1).contiguous().view(B*grd_H*grd_W, -1)
    depth = depth.permute(0,2,3,1)
    # xyz_grd = xyz_w * depth / meter_per_pixel
    
    xyz_coords = equirectangular_to_xyz(grd_W, grd_H, image_tensor.device)
    xyz_grd = xyz_coords.unsqueeze(0) * depth

    # xyz_grd = xyz_grd.long()
    # xyz_grd[:,:,:,0:1] += sat_width // 2
    # xyz_grd[:,:,:,2:3] += sat_width // 2
    # B, H, W, C = xyz_grd.shape
    xyz_grd[..., 0] = xyz_grd[..., 0] / meter_per_pixel[:,None,None]
    xyz_grd[..., 2] = xyz_grd[..., 2] / meter_per_pixel[:,None,None]
    xyz_grd[..., 0] = xyz_grd[..., 0].long()
    xyz_grd[..., 2] = xyz_grd[..., 2].long()
    xyz_grd = xyz_grd.view(B*grd_H*grd_W, -1)

    batch_ix = torch.cat([torch.full([grd_H*grd_W, 1], ix, device=image_tensor.device) for ix in range(B)], dim=0)
    xyz_grd = torch.cat([xyz_grd, batch_ix], dim=-1)

    kept = (xyz_grd[:,0] >= -(sat_width // 2)) & (xyz_grd[:,0] <= (sat_width // 2) - 1) & (xyz_grd[:,2] >= -(sat_width // 2)) & (xyz_grd[:,2] <= (sat_width // 2) - 1)

    xyz_grd_kept = xyz_grd[kept]
    image_tensor_kept = image_tensor[kept]

    max_height = xyz_grd_kept[:,1].max()

    xyz_grd_kept[:,0] = xyz_grd_kept[:,0] + sat_width // 2
    xyz_grd_kept[:,1] = max_height - xyz_grd_kept[:,1]
    xyz_grd_kept[:,2] = xyz_grd_kept[:,2] + sat_width // 2
    xyz_grd_kept = xyz_grd_kept[:,[2,0,1,3]]
    rank = torch.stack((xyz_grd_kept[:, 0] * sat_width * B + (xyz_grd_kept[:, 1] + 1) * B + xyz_grd_kept[:, 3], xyz_grd_kept[:, 2]), dim=1)
    sorts_second = torch.argsort(rank[:, 1])
    xyz_grd_kept = xyz_grd_kept[sorts_second]
    image_tensor_kept = image_tensor_kept[sorts_second]
    sorted_rank = rank[sorts_second]
    sorts_first = torch.argsort(sorted_rank[:, 0], stable=True)
    xyz_grd_kept = xyz_grd_kept[sorts_first]
    image_tensor_kept = image_tensor_kept[sorts_first]
    sorted_rank = sorted_rank[sorts_first]
    kept = torch.ones_like(sorted_rank[:, 0])
    kept[:-1] = sorted_rank[:, 0][:-1] != sorted_rank[:, 0][1:]
    res_xyz = xyz_grd_kept[kept.bool()]
    res_image = image_tensor_kept[kept.bool()]
    
    # grd_image_index = torch.cat((-res_xyz[:,1:2] + grd_image_width - 1,-res_xyz[:,0:1] + grd_image_height - 1), dim=-1)
    final = torch.zeros(B,sat_width,sat_width,C).to(torch.float32).to('cuda')
    sat_height = torch.zeros(B,sat_width,sat_width,1).to(torch.float32).to('cuda')
    final[res_xyz[:,3].long(),res_xyz[:,1].long(),res_xyz[:,0].long(),:] = res_image

    res_xyz[:,2][res_xyz[:,2] < 1e-1] = 1e-1
    sat_height[res_xyz[:,3].long(),res_xyz[:,1].long(),res_xyz[:,0].long(),:] = res_xyz[:,2].unsqueeze(-1)
    sat_height = sat_height.permute(0,3,1,2)
    # img_num = 0
    # project_grd_img = to_pil_image(final[img_num].permute(2, 0, 1))
    # project_grd_img.save('sat_feat.png')

    # project_grd_img = to_pil_image(origin_image_tensor[img_num])
    # project_grd_img.save('grd_feat.png')

    return final.permute(0,3,1,2)


def main():
    args = get_args()
    # create output dir
    os.makedirs(args.output_dir, exist_ok=True)
    # get device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    data_names = load_data(args.input_dir)
    model = load_model(args.pretrained_weight, device, args.baseline_model)
    model.eval()

    for name in tqdm(data_names, desc='run model images'):
        path = os.path.join(args.input_dir, name)
        output_path = os.path.join(args.output_dir, name)

        rgb, cube = load_rgb(path, device=device)
        with torch.no_grad():
            if args.requires_cube:
                outputs = model(rgb, cube)
            else:
                outputs = model(rgb)

        depth = F.interpolate(outputs['pred_depth'], (512, 1024), mode='bilinear', align_corners=True)
        depth = depth.squeeze().cpu().numpy()
        depth = depth - depth.min()
        depth = depth / depth.max()
        
        # clamping the farthest depth to 30x of the nearest
        range1 = np.minimum (depth.max() / (depth.min() + 0.001), 35.0)
        max1 = depth.max()
        min1 = max1 / range1
        
        depth1 = 1 / np.maximum (depth, min1)
        H,W = depth1.shape

        transform = transforms.Compose([
            transforms.Resize((H, W), interpolation=Image.BILINEAR),
            transforms.ToTensor()
        ])
        image = Image.open(path)
        image = transform(image)
        mask = (image != 0).any(dim=0, keepdim=True).float().squeeze().cpu().numpy() 
        depth1 = depth1 * mask
        
        forward_map = forward_project(torch.tensor(image[None, ...]).to('cuda'), torch.tensor(depth1[None, None, ...]).to('cuda'), torch.tensor([0.1367]).to('cuda'), 512)
        test_img = to_pil_image(forward_map[0])
        test_img.save(f'{name}_bev.png')
        # corr = equirectangular_to_xyz(W,H)
        # corr_w = corr * depth1[:, :, None]
        # points = corr_w.reshape(-1, 3)
        # colors = image.permute(1, 2, 0).reshape(-1, 3).cpu().numpy()

        # colors_rgb = ['rgb({},{},{})'.format(int(r * 255), int(g * 255), int(b * 255)) for r, g, b in colors]  # 转换为字符串形式的 RGB

        # fig = go.Figure(data=[go.Scatter3d(
        #     x=points[:, 0],
        #     y=points[:, 1],
        #     z=points[:, 2],
        #     mode='markers',
        #     marker=dict(
        #         size=3,
        #         color=colors_rgb,  # 设置颜色
        #     )
        # )])
        # fig.update_layout(scene=dict(
        #     xaxis=dict(title='X', tick0=0, dtick=1),  # X 轴方向正确
        #     yaxis=dict(title='Y (Down)', tick0=0, dtick=-1),  # 翻转Y轴
        #     zaxis=dict(title='Z', tick0=0, dtick=1),  # Z 轴方向正确
        #     aspectmode='cube'  # 确保XYZ比例一致
        # ))
        # # fig.show()

        # # 保存为 HTML 文件，下载后用浏览器打开
        # fig.write_html("point_cloud1.html")

        onlyDepth(torch.tensor(depth1), 'grd_depth.png')
    

if __name__ == '__main__':
    main()