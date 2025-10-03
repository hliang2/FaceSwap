import numpy as np
import torch
import cv2
from pathlib import Path
import pickle

class FaceParams3D:
    """Wrapper for 3DDFA_V2 to extract and store 3D face parameters"""
    
    def __init__(self, tddfa_v2_path='3DDFA_V2'):
        """
        Args:
            tddfa_v2_path: Path to 3DDFA_V2 repository
        """
        import sys
        sys.path.insert(0, str(Path(tddfa_v2_path).resolve()))
        
        from TDDFA import TDDFA
        from FaceBoxes import FaceBoxes
        
        self.face_boxes = FaceBoxes()
        self.tddfa = TDDFA(gpu_mode=True)
        
    def extract(self, image_path):
        """
        Extract 3D face parameters from image
        
        Returns:
            dict with keys:
                - param: 3DMM parameters (62-dim: 12 pose + 40 shape + 10 expression)
                - roi_box: face bounding box [x1, y1, x2, y2]
                - vertices: 3D vertices in world space
                - pose_params: [pitch, yaw, roll, tx, ty, tz, scale]
                - shape_params: identity shape coefficients (40-dim)
                - exp_params: expression coefficients (10-dim)
        """
        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError(f"Cannot read image: {image_path}")
            
        # Detect face
        boxes = self.face_boxes(img)
        if len(boxes) == 0:
            raise ValueError(f"No face detected in {image_path}")
        
        # Use largest face
        roi_box = boxes[0]
        
        # Extract parameters
        param = self.tddfa(img, [roi_box])[0]
        
        # Decompose parameters (3DDFA_V2 format: 62-dim)
        # param[:12] - pose (rotation + translation + scale)
        # param[12:52] - shape (40-dim)
        # param[52:62] - expression (10-dim)
        
        # Get 3D vertices
        vertices = self.tddfa.recon_vers([param], [roi_box])[0]
        
        # Parse pose parameters
        pose_params = self._parse_pose(param[:12])
        
        return {
            'param': param,
            'roi_box': roi_box,
            'vertices': vertices,
            'pose_params': pose_params,  # [pitch, yaw, roll, tx, ty, tz, scale]
            'shape_params': param[12:52],  # identity
            'exp_params': param[52:62],     # expression
            'image_path': str(image_path),
            'image_size': img.shape[:2]  # (H, W)
        }
    
    def _parse_pose(self, pose_param):
        """Parse pose parameters from 3DDFA_V2 format"""
        # This is a simplified version - adjust based on actual 3DDFA_V2 format
        # Typically: rotation matrix (9 params) + translation (2) + scale (1)
        pitch, yaw, roll = self._rotation_matrix_to_euler(pose_param[:9].reshape(3, 3))
        tx, ty = pose_param[9:11]
        scale = pose_param[11]
        tz = 0  # Approximate, may need adjustment
        
        return np.array([pitch, yaw, roll, tx, ty, tz, scale])
    
    @staticmethod
    def _rotation_matrix_to_euler(R):
        """Convert rotation matrix to Euler angles (pitch, yaw, roll)"""
        sy = np.sqrt(R[0, 0]**2 + R[1, 0]**2)
        singular = sy < 1e-6
        
        if not singular:
            pitch = np.arctan2(R[2, 1], R[2, 2])
            yaw = np.arctan2(-R[2, 0], sy)
            roll = np.arctan2(R[1, 0], R[0, 0])
        else:
            pitch = np.arctan2(-R[1, 2], R[1, 1])
            yaw = np.arctan2(-R[2, 0], sy)
            roll = 0
            
        return np.degrees([pitch, yaw, roll])
    
    def save_params(self, params, save_path):
        """Save extracted parameters to file"""
        with open(save_path, 'wb') as f:
            pickle.dump(params, f)
    
    def load_params(self, load_path):
        """Load parameters from file"""
        with open(load_path, 'rb') as f:
            return pickle.load(f)


def batch_extract_3d(image_folder, output_folder, tddfa_v2_path='3DDFA_V2'):
    """
    Batch extract 3D parameters from all images in a folder
    
    Args:
        image_folder: Folder containing images
        output_folder: Folder to save extracted parameters
        tddfa_v2_path: Path to 3DDFA_V2 repository
    """
    image_folder = Path(image_folder)
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    
    extractor = FaceParams3D(tddfa_v2_path)
    
    image_exts = ['.jpg', '.jpeg', '.png', '.bmp']
    image_paths = [p for p in image_folder.iterdir() 
                   if p.suffix.lower() in image_exts]
    
    print(f"Found {len(image_paths)} images")
    
    for img_path in image_paths:
        try:
            print(f"Processing {img_path.name}...")
            params = extractor.extract(img_path)
            
            save_path = output_folder / f"{img_path.stem}_params.pkl"
            extractor.save_params(params, save_path)
            print(f"  Saved to {save_path}")
            
        except Exception as e:
            print(f"  Error processing {img_path.name}: {e}")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', type=str, help='Single image path')
    parser.add_argument('--folder', type=str, help='Folder with images')
    parser.add_argument('--output', type=str, default='./3d_params', 
                       help='Output folder')
    parser.add_argument('--tddfa_path', type=str, default='3DDFA_V2',
                       help='Path to 3DDFA_V2 repository')
    
    args = parser.parse_args()
    
    if args.image:
        extractor = FaceParams3D(args.tddfa_path)
        params = extractor.extract(args.image)
        print("Extracted parameters:")
        print(f"  Pose: {params['pose_params']}")
        print(f"  Shape dim: {params['shape_params'].shape}")
        print(f"  Expression dim: {params['exp_params'].shape}")
        
    elif args.folder:
        batch_extract_3d(args.folder, args.output, args.tddfa_path)
        
    else:
        print("Please specify --image or --folder")