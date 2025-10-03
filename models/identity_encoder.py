import torch
import torch.nn as nn
import torch.nn.functional as F


class IdentityEncoder(nn.Module):
    """
    Identity encoder using pre-trained face recognition model (ArcFace)
    Maps face crops to identity embeddings that are injected into UNet
    """
    
    def __init__(
        self,
        arcface_model_path=None,
        embedding_dim=512,
        num_tokens=4,  # Number of learnable query tokens
        hidden_dim=1024,
        unet_cross_attention_dim=768,
    ):
        """
        Args:
            arcface_model_path: Path to pre-trained ArcFace model
            embedding_dim: Dimension of ArcFace embeddings (512 for standard ArcFace)
            num_tokens: Number of learnable tokens for cross-attention
            hidden_dim: Hidden dimension for projection layers
            unet_cross_attention_dim: Cross-attention dimension in UNet (768 for SD1.5)
        """
        super().__init__()
        
        self.embedding_dim = embedding_dim
        self.num_tokens = num_tokens
        
        # Load pre-trained ArcFace model
        self.arcface = self._load_arcface(arcface_model_path)
        
        # Freeze ArcFace
        for param in self.arcface.parameters():
            param.requires_grad = False
        
        # Learnable query tokens
        self.id_tokens = nn.Parameter(torch.randn(1, num_tokens, hidden_dim))
        
        # Projection layers to map ArcFace features to query space
        self.feature_projection = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        
        # Cross-attention to align tokens with identity features
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=8,
            batch_first=True
        )
        
        # Final projection to UNet cross-attention dimension
        self.to_unet = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, unet_cross_attention_dim),
        )
        
        # Layer norm
        self.norm = nn.LayerNorm(hidden_dim)
    
    def _load_arcface(self, model_path):
        """
        Load pre-trained ArcFace model
        
        You can use models from:
        - insightface: https://github.com/deepinsight/insightface
        - face_recognition libraries
        """
        # Placeholder - replace with actual ArcFace loading
        # Example using a simple ResNet-style backbone:
        
        if model_path is None:
            print("Warning: Using placeholder ArcFace model. Please provide pre-trained weights.")
            return self._create_placeholder_arcface()
        
        # Load actual ArcFace model
        # Example for insightface:
        # from insightface.app import FaceAnalysis
        # app = FaceAnalysis(providers=['CUDAExecutionProvider'])
        # app.prepare(ctx_id=0)
        # return app.models['recognition']
        
        try:
            import insightface
            from insightface.model_zoo import model_zoo
            model = model_zoo.get_model(model_path)
            model.prepare(ctx_id=0)
            return model
        except:
            print("Could not load insightface model, using placeholder")
            return self._create_placeholder_arcface()
    
    def _create_placeholder_arcface(self):
        """Create a simple placeholder for ArcFace"""
        class PlaceholderArcFace(nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = nn.Sequential(
                    nn.Conv2d(3, 64, 7, stride=2, padding=3),
                    nn.BatchNorm2d(64),
                    nn.ReLU(),
                    nn.MaxPool2d(3, stride=2, padding=1),
                    nn.AdaptiveAvgPool2d((1, 1)),
                    nn.Flatten(),
                    nn.Linear(64, 512)
                )
            
            def forward(self, x):
                return F.normalize(self.backbone(x), p=2, dim=1)
        
        return PlaceholderArcFace()
    
    @torch.no_grad()
    def extract_arcface_features(self, face_crops):
        """
        Extract ArcFace features from face crops
        
        Args:
            face_crops: Face images (B, 3, H, W) in [-1, 1]
            
        Returns:
            ArcFace embeddings (B, 512)
        """
        # Normalize to [0, 1] if needed by ArcFace
        # Most ArcFace models expect specific input format
        
        # For placeholder:
        features = self.arcface(face_crops)
        
        return features
    
    def forward(self, face_crops):
        """
        Forward pass to generate identity tokens for cross-attention
        
        Args:
            face_crops: Face crops (B, 3, H, W) in [-1, 1]
            
        Returns:
            Identity tokens (B, num_tokens, unet_cross_attention_dim)
        """
        B = face_crops.shape[0]
        
        # Extract ArcFace features
        arcface_features = self.extract_arcface_features(face_crops)  # (B, 512)
        
        # Project to hidden dimension
        projected_features = self.feature_projection(arcface_features)  # (B, hidden_dim)
        projected_features = projected_features.unsqueeze(1)  # (B, 1, hidden_dim)
        
        # Expand learnable tokens for batch
        id_tokens = self.id_tokens.expand(B, -1, -1)  # (B, num_tokens, hidden_dim)
        
        # Cross-attention: tokens attend to identity features
        attended_tokens, _ = self.cross_attn(
            query=id_tokens,
            key=projected_features,
            value=projected_features
        )
        
        # Residual connection and norm
        attended_tokens = self.norm(attended_tokens + id_tokens)
        
        # Project to UNet dimension
        output_tokens = self.to_unet(attended_tokens)  # (B, num_tokens, 768)
        
        return output_tokens


class IPAdapter(nn.Module):
    """
    IP-Adapter style module to inject identity into UNet cross-attention
    Based on: https://arxiv.org/abs/2308.06721
    """
    
    def __init__(
        self,
        unet,
        identity_encoder: IdentityEncoder,
        scale=1.0,
    ):
        """
        Args:
            unet: SD1.5 UNet model
            identity_encoder: Identity encoder
            scale: Scaling factor for identity injection
        """
        super().__init__()
        
        self.unet = unet
        self.identity_encoder = identity_encoder
        self.scale = scale
        
        # Get cross-attention layers from UNet
        self.cross_attn_layers = self._get_cross_attention_layers()
        
        # Create adapter layers for each cross-attention layer
        self.adapter_modules = nn.ModuleDict()
        
        for name, layer in self.cross_attn_layers.items():
            # Add linear projection for identity tokens
            hidden_dim = layer.to_k.in_features
            self.adapter_modules[name] = nn.Linear(hidden_dim, hidden_dim)
    
    def _get_cross_attention_layers(self):
        """Extract all cross-attention layers from UNet"""
        cross_attn_layers = {}
        
        # Iterate through down_blocks, mid_block, up_blocks
        for name, module in self.unet.named_modules():
            if 'attn2' in name and hasattr(module, 'to_k'):
                cross_attn_layers[name] = module
        
        return cross_attn_layers
    
    def set_scale(self, scale):
        """Set the scale for identity injection"""
        self.scale = scale
    
    def forward(
        self,
        sample,
        timestep,
        encoder_hidden_states,
        face_crops,
        **kwargs
    ):
        """
        Forward pass with identity injection
        
        Args:
            sample: Noisy latent
            timestep: Timestep
            encoder_hidden_states: Text embeddings
            face_crops: Source face crops for identity
        """
        # Get identity tokens
        identity_tokens = self.identity_encoder(face_crops)  # (B, num_tokens, 768)
        
        # Concatenate with text embeddings
        # Text: (B, 77, 768), Identity: (B, num_tokens, 768)
        combined_embeddings = torch.cat([encoder_hidden_states, identity_tokens], dim=1)
        
        # Forward through UNet with combined embeddings
        return self.unet(
            sample=sample,
            timestep=timestep,
            encoder_hidden_states=combined_embeddings,
            **kwargs
        )


if __name__ == '__main__':
    # Test identity encoder
    print("Testing Identity Encoder...")
    
    identity_encoder = IdentityEncoder(
        embedding_dim=512,
        num_tokens=4,
        unet_cross_attention_dim=768
    )
    
    # Test forward pass
    B = 2
    face_crops = torch.randn(B, 3, 112, 112)  # Standard face crop size
    
    identity_tokens = identity_encoder(face_crops)
    print(f"Identity tokens shape: {identity_tokens.shape}")
    print(f"Expected: ({B}, 4, 768)")
    
    assert identity_tokens.shape == (B, 4, 768), "Identity encoder output shape mismatch"
    
    print("Identity Encoder test passed!")