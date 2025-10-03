import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from transformers import CLIPTextModel, CLIPTokenizer
from tqdm import tqdm
import argparse
from pathlib import Path
import wandb
from accelerate import Accelerator
from accelerate.utils import set_seed

from dataset import FaceSwapPairDataset, collate_fn
from models.controlnet import ControlNetModel
from models.identity_encoder import IdentityEncoder


class FaceSwapTrainer:
    """
    Trainer for 3D-aware face swapping with ControlNet + Identity Encoder
    """
    
    def __init__(self, args):
        self.args = args
        
        # Setup accelerator
        self.accelerator = Accelerator(
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            mixed_precision=args.mixed_precision,
        )
        
        # Set seed
        if args.seed is not None:
            set_seed(args.seed)
        
        # Load models
        self.load_models()
        
        # Setup dataset
        self.setup_dataset()
        
        # Setup optimizer
        self.setup_optimizer()
        
        # Setup wandb
        if self.accelerator.is_main_process and args.use_wandb:
            wandb.init(project=args.wandb_project, name=args.run_name, config=vars(args))
    
    def load_models(self):
        """Load all required models"""
        args = self.args
        
        print("Loading models...")
        
        # VAE (freeze)
        self.vae = AutoencoderKL.from_pretrained(
            args.pretrained_model_name_or_path,
            subfolder="vae"
        )
        self.vae.requires_grad_(False)
        self.vae.eval()
        
        # Text encoder (freeze)
        self.text_encoder = CLIPTextModel.from_pretrained(
            args.pretrained_model_name_or_path,
            subfolder="text_encoder"
        )
        self.text_encoder.requires_grad_(False)
        self.text_encoder.eval()
        
        self.tokenizer = CLIPTokenizer.from_pretrained(
            args.pretrained_model_name_or_path,
            subfolder="tokenizer"
        )
        
        # UNet (freeze or trainable based on args)
        self.unet = UNet2DConditionModel.from_pretrained(
            args.pretrained_model_name_or_path,
            subfolder="unet"
        )
        
        if args.freeze_unet:
            self.unet.requires_grad_(False)
            self.unet.eval()
        
        # ControlNet (trainable)
        self.controlnet = ControlNetModel(
            unet=self.unet,
            conditioning_channels=3  # Normal maps RGB
        )
        
        # Identity Encoder (trainable)
        self.identity_encoder = IdentityEncoder(
            arcface_model_path=args.arcface_model_path,
            embedding_dim=512,
            num_tokens=args.num_identity_tokens,
            unet_cross_attention_dim=768
        )
        
        # Noise scheduler
        self.noise_scheduler = DDPMScheduler.from_pretrained(
            args.pretrained_model_name_or_path,
            subfolder="scheduler"
        )
        
        print("Models loaded successfully!")
    
    def setup_dataset(self):
        """Setup training dataset and dataloader"""
        args = self.args
        
        print("Setting up dataset...")
        
        self.train_dataset = FaceSwapPairDataset(
            data_root=args.data_root,
            pairs_file=args.pairs_file,
            image_size=args.resolution,
            use_augmentation=args.use_augmentation
        )
        
        self.train_dataloader = DataLoader(
            self.train_dataset,
            batch_size=args.train_batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            collate_fn=collate_fn,
            pin_memory=True
        )
        
        print(f"Dataset size: {len(self.train_dataset)}")
    
    def setup_optimizer(self):
        """Setup optimizer and lr scheduler"""
        args = self.args
        
        # Collect trainable parameters
        params_to_optimize = []
        
        # ControlNet parameters
        params_to_optimize.append({
            'params': self.controlnet.parameters(),
            'lr': args.learning_rate
        })
        
        # Identity encoder parameters
        params_to_optimize.append({
            'params': self.identity_encoder.parameters(),
            'lr': args.learning_rate
        })
        
        # UNet parameters (if not frozen)
        if not args.freeze_unet:
            params_to_optimize.append({
                'params': self.unet.parameters(),
                'lr': args.learning_rate * 0.5  # Lower LR for UNet
            })
        
        # Optimizer
        self.optimizer = torch.optim.AdamW(
            params_to_optimize,
            betas=(args.adam_beta1, args.adam_beta2),
            weight_decay=args.adam_weight_decay,
            eps=args.adam_epsilon,
        )
        
        # LR scheduler
        from diffusers.optimization import get_scheduler
        self.lr_scheduler = get_scheduler(
            args.lr_scheduler,
            optimizer=self.optimizer,
            num_warmup_steps=args.lr_warmup_steps,
            num_training_steps=args.max_train_steps,
        )
    
    def prepare_models(self):
        """Prepare models with accelerator"""
        (
            self.controlnet,
            self.identity_encoder,
            self.unet,
            self.optimizer,
            self.train_dataloader,
            self.lr_scheduler
        ) = self.accelerator.prepare(
            self.controlnet,
            self.identity_encoder,
            self.unet,
            self.optimizer,
            self.train_dataloader,
            self.lr_scheduler
        )
        
        # Move frozen models to device
        self.vae.to(self.accelerator.device)
        self.text_encoder.to(self.accelerator.device)
    
    @torch.no_grad()
    def encode_images(self, images):
        """Encode images to latent space"""
        latents = self.vae.encode(images).latent_dist.sample()
        latents = latents * self.vae.config.scaling_factor
        return latents
    
    @torch.no_grad()
    def get_text_embeddings(self, prompts):
        """Get text embeddings from prompts"""
        text_inputs = self.tokenizer(
            prompts,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        text_embeddings = self.text_encoder(
            text_inputs.input_ids.to(self.accelerator.device)
        )[0]
        return text_embeddings
    
    def compute_loss(self, batch):
        """Compute training loss"""
        args = self.args
        
        # Unpack batch
        source_image = batch['source_image']
        target_image = batch['target_image']
        source_crop = batch['source_crop']
        normal_map = batch['normal_map']
        
        B = source_image.shape[0]
        
        # Encode target images to latents (ground truth)
        target_latents = self.encode_images(target_image)
        
        # Sample noise
        noise = torch.randn_like(target_latents)
        
        # Sample timesteps
        timesteps = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps,
            (B,), device=target_latents.device
        ).long()
        
        # Add noise to latents
        noisy_latents = self.noise_scheduler.add_noise(
            target_latents, noise, timesteps
        )
        
        # Get text embeddings (simple prompt for now)
        prompts = ["a high quality photo of a face"] * B
        text_embeddings = self.get_text_embeddings(prompts)
        
        # Get identity tokens
        identity_tokens = self.identity_encoder(source_crop)
        
        # Concatenate text and identity embeddings
        combined_embeddings = torch.cat([text_embeddings, identity_tokens], dim=1)
        
        # Get ControlNet outputs
        controlnet_outputs = self.controlnet(
            sample=noisy_latents,
            timestep=timesteps,
            encoder_hidden_states=combined_embeddings,
            controlnet_cond=normal_map,
        )
        
        down_block_res_samples = controlnet_outputs['down_block_res_samples']
        mid_block_res_sample = controlnet_outputs['mid_block_res_sample']
        
        # Predict noise with UNet + ControlNet guidance
        noise_pred = self.unet(
            sample=noisy_latents,
            timestep=timesteps,
            encoder_hidden_states=combined_embeddings,
            down_block_additional_residuals=down_block_res_samples,
            mid_block_additional_residual=mid_block_res_sample,
        ).sample
        
        # Compute loss
        loss = F.mse_loss(noise_pred, noise, reduction="mean")
        
        return loss
    
    def train_step(self, batch):
        """Single training step"""
        with self.accelerator.accumulate(self.controlnet, self.identity_encoder):
            loss = self.compute_loss(batch)
            
            self.accelerator.backward(loss)
            
            if self.accelerator.sync_gradients:
                self.accelerator.clip_grad_norm_(
                    list(self.controlnet.parameters()) + 
                    list(self.identity_encoder.parameters()),
                    self.args.max_grad_norm
                )
            
            self.optimizer.step()
            self.lr_scheduler.step()
            self.optimizer.zero_grad()
        
        return loss.item()
    
    def train(self):
        """Main training loop"""
        args = self.args
        
        # Prepare models
        self.prepare_models()
        
        # Training loop
        global_step = 0
        progress_bar = tqdm(
            range(args.max_train_steps),
            disable=not self.accelerator.is_local_main_process
        )
        
        for epoch in range(args.num_epochs):
            self.controlnet.train()
            self.identity_encoder.train()
            
            for batch in self.train_dataloader:
                loss = self.train_step(batch)
                
                # Logging
                if global_step % args.log_interval == 0:
                    logs = {
                        "loss": loss,
                        "lr": self.lr_scheduler.get_last_lr()[0],
                        "epoch": epoch,
                    }
                    
                    progress_bar.set_postfix(logs)
                    
                    if self.accelerator.is_main_process and args.use_wandb:
                        wandb.log(logs, step=global_step)
                
                # Save checkpoint
                if global_step % args.save_interval == 0 and global_step > 0:
                    self.save_checkpoint(global_step)
                
                global_step += 1
                progress_bar.update(1)
                
                if global_step >= args.max_train_steps:
                    break
            
            if global_step >= args.max_train_steps:
                break
        
        # Final save
        self.save_checkpoint(global_step, is_final=True)
        
        progress_bar.close()
        
        if self.accelerator.is_main_process and args.use_wandb:
            wandb.finish()
    
    def save_checkpoint(self, step, is_final=False):
        """Save model checkpoint"""
        if not self.accelerator.is_main_process:
            return
        
        save_dir = Path(self.args.output_dir) / f"checkpoint-{step}"
        if is_final:
            save_dir = Path(self.args.output_dir) / "final"
        
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Unwrap models
        controlnet = self.accelerator.unwrap_model(self.controlnet)
        identity_encoder = self.accelerator.unwrap_model(self.identity_encoder)
        
        # Save models
        torch.save(controlnet.state_dict(), save_dir / "controlnet.pth")
        torch.save(identity_encoder.state_dict(), save_dir / "identity_encoder.pth")
        
        if not self.args.freeze_unet:
            unet = self.accelerator.unwrap_model(self.unet)
            torch.save(unet.state_dict(), save_dir / "unet.pth")
        
        print(f"Checkpoint saved to {save_dir}")


def parse_args():
    parser = argparse.ArgumentParser()
    
    # Data
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--pairs_file", type=str, default="pairs.json")
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--use_augmentation", action="store_true")
    
    # Model
    parser.add_argument("--pretrained_model_name_or_path", type=str, 
                       default="runwayml/stable-diffusion-v1-5")
    parser.add_argument("--arcface_model_path", type=str, default=None)
    parser.add_argument("--num_identity_tokens", type=int, default=4)
    parser.add_argument("--freeze_unet", action="store_true")
    
    # Training
    parser.add_argument("--num_epochs", type=int, default=100)
    parser.add_argument("--max_train_steps", type=int, default=100000)
    parser.add_argument("--train_batch_size", type=int, default=4)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=4)
    
    # Optimizer
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--lr_scheduler", type=str, default="constant")
    parser.add_argument("--lr_warmup_steps", type=int, default=500)
    parser.add_argument("--adam_beta1", type=float, default=0.9)
    parser.add_argument("--adam_beta2", type=float, default=0.999)
    parser.add_argument("--adam_weight_decay", type=float, default=1e-2)
    parser.add_argument("--adam_epsilon", type=float, default=1e-8)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    
    # Logging & Saving
    parser.add_argument("--output_dir", type=str, default="./outputs")
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--save_interval", type=int, default=5000)
    parser.add_argument("--use_wandb", action="store_true")
    parser.add_argument("--wandb_project", type=str, default="face-swap-3d")
    parser.add_argument("--run_name", type=str, default="experiment")
    
    # Misc
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mixed_precision", type=str, default="fp16",
                       choices=["no", "fp16", "bf16"])
    
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    
    trainer = FaceSwapTrainer(args)
    trainer.train()