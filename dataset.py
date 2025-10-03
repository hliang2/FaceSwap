import torch
from torch.utils.data import Dataset
from pathlib import Path
import pickle
import cv2
import numpy as np
from torchvision import transforms
from PIL import Image
import json


class FaceSwapPairDataset(Dataset):
    """
    Per-pair dataset for 3D-aware face swapping
    
    Each sample contains:
        - Source image (identity donor)
        - Target image (pose/size donor)
        - Source 3D parameters
        - Target 3D parameters
        - Rendered guidance (normal map)
    """
    
    def __init__(
        self,
        data_root,
        pairs_file,
        image_size=512,
        use_augmentation=True
    ):
        """
        Args:
            data_root: Root directory containing images and params
            pairs_file: JSON file with source-target pairs
                Format: [{"source": "path/to/src.jpg", "target": "path/to/tgt.jpg"}, ...]
            image_size: Image resolution
            use_augmentation: Whether to use data augmentation
        """
        self.data_root = Path(data_root)
        self.image_size = image_size
        self.use_augmentation = use_augmentation
        
        # Load pairs
        with open(pairs_file, 'r') as f:
            self.pairs = json.load(f)
        
        print(f"Loaded {len(self.pairs)} training pairs")
        
        # Image transforms
        self.image_transform = transforms.Compose([
            transforms.Resize(image_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])  # [-1, 1]
        ])
        
        # Augmentation
        if use_augmentation:
            self.augment = transforms.Compose([
                transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
                transforms.RandomHorizontalFlip(p=0.5),
            ])
        else:
            self.augment = None
        
        # Initialize composer for generating guidance
        from compose_and_render import FaceComposer
        self.composer = FaceComposer()
    
    def __len__(self):
        return len(self.pairs)
    
    def __getitem__(self, idx):
        pair = self.pairs[idx]
        
        # Load images
        source_img_path = self.data_root / pair['source']
        target_img_path = self.data_root / pair['target']
        
        source_img = Image.open(source_img_path).convert('RGB')
        target_img = Image.open(target_img_path).convert('RGB')
        
        # Load 3D parameters
        source_params_path = source_img_path.parent / f"{source_img_path.stem}_params.pkl"
        target_params_path = target_img_path.parent / f"{target_img_path.stem}_params.pkl"
        
        with open(source_params_path, 'rb') as f:
            source_params = pickle.load(f)
        with open(target_params_path, 'rb') as f:
            target_params = pickle.load(f)
        
        # Apply augmentation
        if self.augment is not None:
            source_img = self.augment(source_img)
            target_img = self.augment(target_img)
        
        # Transform images
        source_tensor = self.image_transform(source_img)
        target_tensor = self.image_transform(target_img)
        
        # Generate guidance (normal map)
        guidance = self.composer.create_guidance(
            source_params, target_params,
            output_size=(self.image_size, self.image_size)
        )
        
        # Convert normal map to tensor [-1, 1]
        normal_map = torch.from_numpy(guidance['normal_map']).permute(2, 0, 1).float()
        
        # Extract face crop from source for identity embedding
        source_crop = self._extract_face_crop(source_img, source_params)
        source_crop_tensor = self.image_transform(source_crop)
        
        return {
            'source_image': source_tensor,          # (3, H, W)
            'target_image': target_tensor,          # (3, H, W) - this is ground truth
            'source_crop': source_crop_tensor,      # (3, H, W) - for identity encoder
            'normal_map': normal_map,               # (3, H, W) - guidance
            'source_params': source_params,
            'target_params': target_params,
        }
    
    def _extract_face_crop(self, image, params, expand_ratio=0.3):
        """Extract and align face crop for identity encoding"""
        roi_box = params['roi_box']
        
        # Expand bounding box slightly
        x1, y1, x2, y2 = roi_box
        w, h = x2 - x1, y2 - y1
        x1 -= w * expand_ratio
        y1 -= h * expand_ratio
        x2 += w * expand_ratio
        y2 += h * expand_ratio
        
        # Ensure within image bounds
        img_array = np.array(image)
        img_h, img_w = img_array.shape[:2]
        x1 = max(0, int(x1))
        y1 = max(0, int(y1))
        x2 = min(img_w, int(x2))
        y2 = min(img_h, int(y2))
        
        # Crop
        crop = img_array[y1:y2, x1:x2]
        crop_pil = Image.fromarray(crop)
        
        return crop_pil


def create_pairs_file(data_root, output_file, pairs_per_source=5):
    """
    Helper function to create training pairs file
    
    Args:
        data_root: Directory with subdirectories per identity
            Structure:
                data_root/
                    identity_1/
                        img_001.jpg
                        img_002.jpg
                        ...
                    identity_2/
                        ...
        output_file: Output JSON file path
        pairs_per_source: Number of target images per source image
    """
    data_root = Path(data_root)
    pairs = []
    
    # Iterate through identities
    for identity_dir in data_root.iterdir():
        if not identity_dir.is_dir():
            continue
        
        # Get all images for this identity
        image_exts = ['.jpg', '.jpeg', '.png', '.bmp']
        images = [p for p in identity_dir.iterdir() 
                 if p.suffix.lower() in image_exts]
        
        if len(images) < 2:
            print(f"Skipping {identity_dir.name}: needs at least 2 images")
            continue
        
        # Create pairs within same identity (self-reenactment)
        # Each image is source, others are targets
        for i, source_img in enumerate(images):
            target_candidates = [img for j, img in enumerate(images) if j != i]
            
            # Sample targets
            num_targets = min(pairs_per_source, len(target_candidates))
            target_imgs = np.random.choice(target_candidates, num_targets, replace=False)
            
            for target_img in target_imgs:
                pair = {
                    'source': str(source_img.relative_to(data_root)),
                    'target': str(target_img.relative_to(data_root)),
                    'identity': identity_dir.name
                }
                pairs.append(pair)
    
    # Save pairs
    with open(output_file, 'w') as f:
        json.dump(pairs, f, indent=2)
    
    print(f"Created {len(pairs)} training pairs")
    print(f"Saved to {output_file}")
    
    return pairs


def collate_fn(batch):
    """Custom collate function for dataloader"""
    # Stack tensors
    return {
        'source_image': torch.stack([item['source_image'] for item in batch]),
        'target_image': torch.stack([item['target_image'] for item in batch]),
        'source_crop': torch.stack([item['source_crop'] for item in batch]),
        'normal_map': torch.stack([item['normal_map'] for item in batch]),
        'source_params': [item['source_params'] for item in batch],
        'target_params': [item['target_params'] for item in batch],
    }


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--create_pairs', action='store_true',
                       help='Create pairs file from data directory')
    parser.add_argument('--data_root', type=str, required=True,
                       help='Data root directory')
    parser.add_argument('--output', type=str, default='pairs.json',
                       help='Output pairs file')
    parser.add_argument('--test_dataset', action='store_true',
                       help='Test dataset loading')
    parser.add_argument('--pairs_file', type=str, default='pairs.json',
                       help='Pairs file for testing')
    
    args = parser.parse_args()
    
    if args.create_pairs:
        create_pairs_file(args.data_root, args.output)
    
    if args.test_dataset:
        print("Testing dataset loading...")
        dataset = FaceSwapPairDataset(
            data_root=args.data_root,
            pairs_file=args.pairs_file
        )
        
        print(f"Dataset size: {len(dataset)}")
        
        # Test loading one sample
        sample = dataset[0]
        print("\nSample keys:", sample.keys())
        print("Source image shape:", sample['source_image'].shape)
        print("Target image shape:", sample['target_image'].shape)
        print("Normal map shape:", sample['normal_map'].shape)
        print("Normal map range:", sample['normal_map'].min().item(), 
              sample['normal_map'].max().item())