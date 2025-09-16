import torch.nn as nn
import torch
from torchvision import transforms
from fractions import Fraction
import cv2
from baseline_models.UniFuse.networks import UniFuse
from utils.Projection import py360_E2C
import torch.nn.functional as F
from PIL import Image
import numpy as np
import torch


np.bool = np.bool_
np.float = np.float32
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
to_pil_image = transforms.ToPILImage()
# original_raw_Lpips_step = 50000
raw_Lpips_step = 25000
# original_L1_step = 100000
L1_step = 40000
# original_refine_Lpips_step = 100000
refine_Lpips_step = 40000
# original_discriminator_loss_active_step = 125000
discriminator_loss_active_step = 60000
import matplotlib.cm as cm

def onlyDepth(depth, save_name):
    cmap = cm.Spectral
    depth = (depth - depth.min()) / (depth.max() - depth.min()) * 255.0
    depth = depth.cpu().detach().numpy()
    depth = depth.astype(np.uint8)
    
    c_depth = (cmap(depth)[:, :, :3] * 255)[:, :, ::-1].astype(np.uint8)
    cv2.imwrite(save_name, c_depth)

def compute_scaling_factor(d_Metric3D, d_MoGE):
    """
    计算缩放因子 s_metric。
    
    Args:
        d_Metric3D: Metric3D 的深度图，形状 (B, H, W)。
        d_MoGE: MoGE 的深度图，形状 (B, H, W)。
    
    Returns:
        s_metric: 缩放因子。
        d_metric_MoGE: 对齐后的度量深度图。
    """
    # 计算分位数 Q(0.8, d_Metric3D), Q(0.2, d_Metric3D)
    B = d_Metric3D.shape[0]
    q80_Metric3D = torch.quantile(d_Metric3D.view(B, -1), 0.8, dim=1, keepdim=True)
    q20_Metric3D = torch.quantile(d_Metric3D.view(B, -1), 0.2, dim=1, keepdim=True)
    
    # 计算缩放因子 s_metric
    s_metric = q80_Metric3D - q20_Metric3D
    
    # 将 MoGE 的深度图 d_MoGE 对齐到度量深度 d_metric_MoGE
    d_metric_MoGE = s_metric.unsqueeze(-1) * d_MoGE
    
    return s_metric, d_metric_MoGE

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

    # to device
    normalize_rgb = normalize_rgb.to(device)
    normalize_cube_rgb = normalize_cube_rgb.to(device)

    return normalize_rgb, normalize_cube_rgb

def get_integer(f: Fraction) -> int:
    assert f.denominator == 1, "Fraction is not integer"
    return f.numerator

model_configs = {
    'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
    'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
    'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
    'vitg': {'encoder': 'vitg', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]}
}


def save_depth_map(image_path, depth_data):
    """
    根据给定的图像路径，将深度数据保存到指定的目录结构下。

    Args:
        image_path (Path): 原始图像的 Path 对象。
                           例如: Path('/data/qiwei/nips25/360Loc/concourse/mapping/daytime_360_1/image/0002.jpg')
        depth_data (numpy.ndarray): 要保存的深度图数据（通常是一个 NumPy 数组）。
    """
    # 1. 获取 'image' 目录的父目录，也就是 .../daytime_360_1/
    # image_path.parent 指向 .../image/
    # image_path.parent.parent 指向 .../daytime_360_1/
    base_dir = image_path.parent.parent

    # 2. 构建新的 'depthanywhere' 目录路径
    # 这会在 .../daytime_360_1/ 后面拼接 'depthanywhere'
    depth_dir = base_dir / "depthanywhere"

    # 3. 创建目录（如果它不存在）
    # exist_ok=True 意味着如果目录已经存在，这个命令不会报错，会直接跳过。
    depth_dir.mkdir(parents=True, exist_ok=True)

    # 4. 构建新的文件名
    # image_path.stem 会获取不带扩展名的文件名，即 "0002"
    new_filename = f"{image_path.stem}_depth_anywhere.png"

    # 5. 构建完整的保存路径
    save_path = depth_dir / new_filename
    
    # 6. 保存深度数据
    # 这里我们假设深度数据是一个 NumPy 数组，适合用 cv2.imwrite 保存。
    # 注意：如果你的深度数据是浮点数，为了无损保存，需要确保它被正确处理。
    # 通常会将浮点深度图（米为单位）乘以一个系数（如1000）转为16位整数（uint16）保存。
    pil_image = Image.fromarray(depth_data)
    # onlyDepth(depth1[b], 'grd_depth.png')
    pil_image.save(save_path, format='PNG')


class Model360Loc(nn.Module):
    def __init__(self, device):  # device='cuda:0',
        super(Model360Loc, self).__init__()
        self.device = device
        self.global_step = 0
        self.model = load_model('checkpoints/UniFuse/UniFuse_SpatialAudioGen.pth', device, 'UniFuse')
        # self.metric_model = torch.hub.load("/home/qiwei/.cache/torch/hub/yvanyin_metric3d_main", "metric3d_vit_large", source='local')
        # self.metric_model = torch.hub.load('yvanyin/metric3d', 'metric3d_vit_large', pretrain=True)
        self.model.eval()

    def create_data(self, grd, grd_path):
        # grd = F.interpolate(grd, (80, 160), mode='bilinear', align_corners=False)
        rgbs = []
        cubes = []
        for b in range(len(grd_path)):
            rgb, cube = load_rgb(grd_path[b], device=self.device)
            rgbs.append(rgb)
            cubes.append(cube)
        rgb = torch.stack(rgbs, dim=0).squeeze(1)
        cube = torch.stack(cubes, dim=0).squeeze(1)
        with torch.no_grad():
            outputs = self.model(rgb, cube)
            depth = F.interpolate(outputs['pred_depth'], (512, 1024), mode='bilinear', align_corners=True)

            depth = depth.squeeze()
            depth = depth - depth.min()
            depth = depth / depth.max()
            
            # clamping the farthest depth to 35x of the nearest
            range1 = torch.minimum(depth.max() / (depth.min() + torch.tensor(0.001).to(self.device)), torch.tensor(35.0).to(self.device))
            max1 = depth.max()
            min1 = max1 / range1
            
            depth1 = 1 / torch.maximum(depth, min1)
            depth1 = depth1 / range1

            # s_metric, d_metric_Pano = compute_scaling_factor(metric_depth, depth1)
            depth1 =  depth1 * 255
            depth_numpy = depth1.to(torch.uint8).cpu().numpy()
            for b in range(len(grd_path)):
                save_depth_map(grd_path[b], depth_numpy[b])
                # test_img = to_pil_image((grd[b]/255).clip(min=0, max=1))
                # test_img.save('grd.png')
            # i = 2
            # showDepth(depth[0, i], tensor_to_cv2_image(pers_imgs[0, i]))
