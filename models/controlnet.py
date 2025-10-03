import torch
import torch.nn as nn
from diffusers.models.unets.unet_2d_condition import UNet2DConditionModel
from diffusers.models.embeddings import TimestepEmbedding, Timesteps


class ControlNetConditioningEmbedding(nn.Module):
    """
    Embedding for conditioning input (normal maps, depth, etc.)
    Maps conditioning image to match UNet channel dimensions
    """
    
    def __init__(
        self,
        conditioning_channels: int = 3,
        block_out_channels: tuple = (320, 640, 1280, 1280),
        conditioning_embedding_out_channels: tuple = (16, 32, 96, 256),
    ):
        super().__init__()
        
        self.conv_in = nn.Conv2d(
            conditioning_channels, block_out_channels[0], 
            kernel_size=3, padding=1
        )
        
        self.blocks = nn.ModuleList([])
        
        for i in range(len(block_out_channels)):
            channel_in = block_out_channels[i]
            channel_out = block_out_channels[i + 1] if i < len(block_out_channels) - 1 else block_out_channels[i]
            
            self.blocks.append(
                nn.Conv2d(channel_in, channel_out, kernel_size=3, padding=1)
            )
        
        self.conv_out = zero_module(
            nn.Conv2d(
                block_out_channels[-1],
                conditioning_embedding_out_channels[-1],
                kernel_size=3,
                padding=1
            )
        )
    
    def forward(self, conditioning):
        embedding = self.conv_in(conditioning)
        embedding = nn.functional.silu(embedding)
        
        for block in self.blocks:
            embedding = block(embedding)
            embedding = nn.functional.silu(embedding)
        
        embedding = self.conv_out(embedding)
        
        return embedding


def zero_module(module):
    """Zero out the parameters of a module and return it."""
    for p in module.parameters():
        p.detach().zero_()
    return module


class ControlNetModel(nn.Module):
    """
    ControlNet model for structural guidance (normal maps, depth, etc.)
    Based on the ControlNet paper: https://arxiv.org/abs/2302.05543
    """
    
    def __init__(
        self,
        unet: UNet2DConditionModel,
        conditioning_channels: int = 3,
    ):
        """
        Args:
            unet: Pre-trained SD1.5 UNet to copy structure from
            conditioning_channels: Number of channels in conditioning input (3 for normal maps)
        """
        super().__init__()
        
        # Copy UNet architecture
        self.in_channels = unet.config.in_channels
        self.model_channels = unet.config.block_out_channels[0]
        
        # Conditioning embedding
        self.controlnet_cond_embedding = ControlNetConditioningEmbedding(
            conditioning_channels=conditioning_channels,
            block_out_channels=unet.config.block_out_channels,
        )
        
        # Copy and freeze UNet encoder (down blocks)
        self.down_blocks = nn.ModuleList()
        for down_block in unet.down_blocks:
            self.down_blocks.append(self._copy_block(down_block))
        
        self.mid_block = self._copy_block(unet.mid_block)
        
        # Zero convolution layers for adding to UNet
        self.controlnet_down_blocks = nn.ModuleList()
        
        for i, down_block in enumerate(unet.down_blocks):
            out_channels = unet.config.block_out_channels[i]
            controlnet_block = zero_module(
                nn.Conv2d(out_channels, out_channels, kernel_size=1)
            )
            self.controlnet_down_blocks.append(controlnet_block)
        
        self.controlnet_mid_block = zero_module(
            nn.Conv2d(
                unet.config.block_out_channels[-1],
                unet.config.block_out_channels[-1],
                kernel_size=1
            )
        )
    
    def _copy_block(self, block):
        """Create a copy of a UNet block"""
        import copy
        return copy.deepcopy(block)
    
    def forward(
        self,
        sample: torch.FloatTensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        controlnet_cond: torch.FloatTensor,
        return_dict: bool = True,
    ):
        """
        Args:
            sample: Noisy latent (B, 4, H/8, W/8)
            timestep: Timestep (B,)
            encoder_hidden_states: Text embeddings (B, 77, 768)
            controlnet_cond: Conditioning input, e.g. normal map (B, 3, H, W)
            
        Returns:
            Dictionary with:
                - down_block_res_samples: List of features from down blocks
                - mid_block_res_sample: Feature from mid block
        """
        # Embed conditioning
        cond_embedding = self.controlnet_cond_embedding(controlnet_cond)
        
        # Add to sample
        sample = sample + cond_embedding
        
        # Process through UNet encoder
        down_block_res_samples = []
        
        for i, down_block in enumerate(self.down_blocks):
            sample = down_block(
                sample,
                timestep,
                encoder_hidden_states
            )
            
            # Apply zero convolution
            down_block_res_samples.append(
                self.controlnet_down_blocks[i](sample)
            )
        
        # Mid block
        sample = self.mid_block(sample, timestep, encoder_hidden_states)
        mid_block_res_sample = self.controlnet_mid_block(sample)
        
        if return_dict:
            return {
                'down_block_res_samples': down_block_res_samples,
                'mid_block_res_sample': mid_block_res_sample,
            }
        
        return (down_block_res_samples, mid_block_res_sample)


def create_controlnet_from_unet(unet_path, conditioning_channels=3):
    """
    Create ControlNet from a pre-trained SD1.5 UNet
    
    Args:
        unet_path: Path to pre-trained UNet or model ID
        conditioning_channels: Number of conditioning channels
        
    Returns:
        ControlNetModel
    """
    # Load pre-trained UNet
    if isinstance(unet_path, str):
        unet = UNet2DConditionModel.from_pretrained(unet_path)
    else:
        unet = unet_path
    
    # Create ControlNet
    controlnet = ControlNetModel(
        unet=unet,
        conditioning_channels=conditioning_channels
    )
    
    return controlnet


if __name__ == '__main__':
    # Test ControlNet creation
    print("Testing ControlNet creation...")
    
    # Create dummy UNet config
    from diffusers import UNet2DConditionModel
    
    unet = UNet2DConditionModel(
        in_channels=4,
        out_channels=4,
        down_block_types=(
            "CrossAttnDownBlock2D",
            "CrossAttnDownBlock2D",
            "CrossAttnDownBlock2D",
            "DownBlock2D",
        ),
        up_block_types=(
            "UpBlock2D",
            "CrossAttnUpBlock2D",
            "CrossAttnUpBlock2D",
            "CrossAttnUpBlock2D",
        ),
        block_out_channels=(320, 640, 1280, 1280),
        layers_per_block=2,
        cross_attention_dim=768,
    )
    
    controlnet = ControlNetModel(unet, conditioning_channels=3)
    
    # Test forward pass
    B, H, W = 2, 64, 64
    sample = torch.randn(B, 4, H // 8, W // 8)
    timestep = torch.randint(0, 1000, (B,))
    encoder_hidden_states = torch.randn(B, 77, 768)
    controlnet_cond = torch.randn(B, 3, H, W)
    
    output = controlnet(
        sample=sample,
        timestep=timestep,
        encoder_hidden_states=encoder_hidden_states,
        controlnet_cond=controlnet_cond
    )
    
    print(f"Number of down block outputs: {len(output['down_block_res_samples'])}")
    print(f"Mid block output shape: {output['mid_block_res_sample'].shape}")
    print("ControlNet test passed!")