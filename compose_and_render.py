import numpy as np
import torch
import cv2
from pathlib import Path
import sys

# Add 3DDFA_V2 to path
sys.path.insert(0, '3DDFA_V2')

try:
    import pytorch3d
    from pytorch3d.structures import Meshes
    from pytorch3d.renderer import (
        FoVPerspectiveCameras, RasterizationSettings, MeshRenderer,
        MeshRasterizer, SoftPhongShader, TexturesVertex, PointLights
    )
    HAS_PYTORCH3D = True
except ImportError:
    print("Warning: PyTorch3D not installed. Falling back to simple rendering.")
    HAS_PYTORCH3D = False


class FaceComposer:
    """Compose source identity with target pose and render guidance"""
    
    def __init__(self, device='cuda'):
        self.device = device
        
        # Load BFM model for rendering (3DDFA_V2 uses BFM)
        # You'll need to get BFM topology
        self.load_bfm_model()
        
    def load_bfm_model(self):
        """Load Basel Face Model topology"""
        # 3DDFA_V2 uses a subset of BFM
        # This is a placeholder - you need to load actual BFM triangles
        try:
            # Attempt to load from 3DDFA_V2
            from utils.tddfa_util import load_BFM_info
            self.bfm_info = load_BFM_info('configs/bfm_info.pkl')
            self.tri = self.bfm_info['tri']  # Face triangles
        except:
            print("Warning: Could not load BFM topology. Using placeholder.")
            # Placeholder - replace with actual BFM topology
            self.tri = np.zeros((0, 3), dtype=np.int32)
    
    def compose_parameters(self, source_params, target_params):
        """
        Compose source identity with target pose/expression
        
        Args:
            source_params: dict from extract_3d_params (source identity)
            target_params: dict from extract_3d_params (target pose)
            
        Returns:
            composed_param: 62-dim parameter vector with:
                - Source identity (shape coefficients)
                - Target pose
                - Target expression (or source, depending on your choice)
        """
        composed_param = np.zeros(62, dtype=np.float32)
        
        # Target pose (first 12 dims)
        composed_param[:12] = target_params['param'][:12]
        
        # Source identity (shape coefficients, dims 12-52)
        composed_param[12:52] = source_params['shape_params']
        
        # Expression - you can choose:
        # Option 1: Use target expression (more natural for pose)
        composed_param[52:62] = target_params['exp_params']
        
        # Option 2: Use source expression (uncomment if preferred)
        # composed_param[52:62] = source_params['exp_params']
        
        return composed_param
    
    def reconstruct_vertices(self, composed_param):
        """
        Reconstruct 3D vertices from composed parameters
        
        This is a simplified version - you'll need to implement
        the actual 3DMM reconstruction from 3DDFA_V2
        """
        # This requires the BFM model and 3DDFA_V2's reconstruction pipeline
        # For now, return placeholder
        # You need to adapt this from 3DDFA_V2's TDDFA.recon_vers method
        
        try:
            from TDDFA import TDDFA
            tddfa = TDDFA(gpu_mode=True)
            # Reconstruct vertices - this is approximate
            # You may need to adjust based on 3DDFA_V2's actual API
            vertices = tddfa.recon_vers([composed_param], [np.array([0, 0, 120, 120])])[0]
            return vertices
        except:
            print("Warning: Using placeholder vertices")
            return np.zeros((53215, 3), dtype=np.float32)  # BFM vertex count
    
    def render_normal_map(self, vertices, tri, image_size=(512, 512), 
                         roi_box=None, camera_params=None):
        """
        Render normal map from 3D vertices
        
        Args:
            vertices: 3D vertices (N, 3)
            tri: triangulation (M, 3)
            image_size: output image size
            roi_box: face bounding box from target
            camera_params: camera parameters from target
            
        Returns:
            normal_map: RGB normal map (H, W, 3) in [-1, 1]
        """
        if not HAS_PYTORCH3D:
            return self._simple_normal_render(vertices, image_size)
        
        # Convert to torch
        vertices_tensor = torch.from_numpy(vertices).float().unsqueeze(0).to(self.device)
        faces_tensor = torch.from_numpy(tri).long().unsqueeze(0).to(self.device)
        
        # Create mesh
        mesh = Meshes(verts=vertices_tensor, faces=faces_tensor)
        
        # Compute normals
        normals = mesh.verts_normals_packed()
        normals = normals.unsqueeze(0)
        
        # Create texture from normals (map [-1,1] to [0,1] for rendering)
        textures = TexturesVertex(verts_features=(normals + 1) / 2)
        mesh.textures = textures
        
        # Setup camera - adjust based on target's camera
        cameras = FoVPerspectiveCameras(device=self.device, fov=12.0)
        
        # Rasterization settings
        raster_settings = RasterizationSettings(
            image_size=image_size,
            blur_radius=0.0,
            faces_per_pixel=1,
        )
        
        # Renderer
        renderer = MeshRenderer(
            rasterizer=MeshRasterizer(cameras=cameras, raster_settings=raster_settings),
            shader=SoftPhongShader(device=self.device, cameras=cameras)
        )
        
        # Render
        images = renderer(mesh)
        normal_map = images[0, ..., :3].cpu().numpy()
        
        # Map back to [-1, 1]
        normal_map = normal_map * 2 - 1
        
        # Crop to ROI if provided
        if roi_box is not None:
            normal_map = self._crop_to_roi(normal_map, roi_box, image_size)
        
        return normal_map
    
    def _simple_normal_render(self, vertices, image_size):
        """Fallback simple normal rendering without PyTorch3D"""
        # Compute face normals simply
        normal_map = np.zeros((*image_size, 3), dtype=np.float32)
        # This is a placeholder - implement proper rendering or use PyTorch3D
        return normal_map
    
    def _crop_to_roi(self, image, roi_box, output_size):
        """Crop and resize image to ROI"""
        x1, y1, x2, y2 = roi_box.astype(int)
        h, w = image.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        
        cropped = image[y1:y2, x1:x2]
        resized = cv2.resize(cropped, output_size)
        return resized
    
    def render_depth_map(self, vertices, image_size=(512, 512)):
        """Render depth map from vertices"""
        # Similar to normal map rendering but output Z-buffer
        depth_map = np.zeros(image_size, dtype=np.float32)
        # Placeholder - implement proper depth rendering
        return depth_map
    
    def create_guidance(self, source_params, target_params, output_size=(512, 512)):
        """
        Create all guidance images for training
        
        Args:
            source_params: source face parameters
            target_params: target face parameters
            output_size: output image size
            
        Returns:
            dict with guidance images:
                - normal_map: (H, W, 3) normal map
                - depth_map: (H, W) depth map
                - composed_param: 62-dim composed parameters
        """
        # Compose parameters
        composed_param = self.compose_parameters(source_params, target_params)
        
        # Reconstruct vertices
        vertices = self.reconstruct_vertices(composed_param)
        
        # Render guidance
        normal_map = self.render_normal_map(
            vertices, self.tri, output_size,
            roi_box=target_params['roi_box']
        )
        
        depth_map = self.render_depth_map(vertices, output_size)
        
        return {
            'normal_map': normal_map,
            'depth_map': depth_map,
            'composed_param': composed_param,
            'vertices': vertices
        }


def visualize_guidance(normal_map, depth_map, save_path):
    """Visualize and save guidance images"""
    import matplotlib.pyplot as plt
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    
    # Normal map (map to [0, 1] for visualization)
    axes[0].imshow((normal_map + 1) / 2)
    axes[0].set_title('Normal Map')
    axes[0].axis('off')
    
    # Depth map
    axes[1].imshow(depth_map, cmap='gray')
    axes[1].set_title('Depth Map')
    axes[1].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


if __name__ == '__main__':
    import pickle
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=str, required=True,
                       help='Source parameters pickle file')
    parser.add_argument('--target', type=str, required=True,
                       help='Target parameters pickle file')
    parser.add_argument('--output', type=str, default='./guidance_vis.png',
                       help='Output visualization path')
    
    args = parser.parse_args()
    
    # Load parameters
    with open(args.source, 'rb') as f:
        source_params = pickle.load(f)
    with open(args.target, 'rb') as f:
        target_params = pickle.load(f)
    
    # Create guidance
    composer = FaceComposer()
    guidance = composer.create_guidance(source_params, target_params)
    
    # Visualize
    visualize_guidance(
        guidance['normal_map'],
        guidance['depth_map'],
        args.output
    )
    
    print(f"Guidance visualization saved to {args.output}")