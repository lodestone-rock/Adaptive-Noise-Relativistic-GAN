import os
import wandb
from tqdm import tqdm
import argparse

import torch
import torch.distributed as dist
import torchvision
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.autograd import grad
import torchvision.transforms as transforms
from torch.optim import RMSprop
from torchvision.utils import save_image, make_grid

# Helper functions from the gist
def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

def apply_rotary_pos_emb(q, k, cos, sin, offset=0):
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed

class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, dim, max_seq_len=2048):
        super().__init__()
        inv_freq = 1.0 / (max_seq_len ** (torch.arange(0, dim, 2).float() / dim))
        t = torch.arange(max_seq_len).type_as(inv_freq)
        freqs = torch.einsum("i,j->ij", t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :], persistent=False)
    def forward(self, x, seq_dim=1):
        return (self.cos_cached[:, :, : x.shape[seq_dim], :], self.sin_cached[:, :, : x.shape[seq_dim], :])

class SoftClamp(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1) * 0.5)
        self.scale = nn.Parameter(torch.ones(dim))
        self.shift = nn.Parameter(torch.zeros(dim))
    def forward(self, x):
        return self.scale * F.tanh(x * self.alpha) + self.shift

class AttentionBlock(nn.Module):
    def __init__(self, dim, num_heads=8, max_seq_len=2048, use_rope=True):
        super(AttentionBlock, self).__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.wo = nn.Linear(dim, dim, bias=True)
        self.layer_norm = SoftClamp(dim)
        self.rope = RotaryPositionalEmbedding(self.head_dim, max_seq_len)
        self.q_norm = SoftClamp(dim)
        self.k_norm = SoftClamp(dim)
        nn.init.zeros_(self.wo.weight)
        self.use_rope = use_rope

    def forward(self, x, attention_mask=None):
        residual = x
        x = self.layer_norm(x)
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q, k = self.q_norm(q), self.k_norm(k)
        q = q.view(q.shape[0], q.shape[1], self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(k.shape[0], k.shape[1], self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(v.shape[0], v.shape[1], self.num_heads, self.head_dim).transpose(1, 2)
        cos, sin = self.rope(x, seq_dim=1)
        if self.use_rope:
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
        out = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask)
        out = out.transpose(1, 2).contiguous().view(x.shape[0], x.shape[1], -1)
        out = self.wo(out)
        return out + residual

class GLU(nn.Module):
    def __init__(self, dim, exp_fac=4):
        super(GLU, self).__init__()
        self.wi_0 = nn.Linear(dim, dim * exp_fac, bias=False)
        self.wi_1 = nn.Linear(dim, dim * exp_fac, bias=False)
        self.wo = nn.Linear(dim * exp_fac, dim, bias=True)
        self.layer_norm = nn.LayerNorm(dim, elementwise_affine=False)
        nn.init.zeros_(self.wo.weight)

    def forward(self, x):
        residual = x
        x = self.layer_norm(x)
        return self.wo(F.silu(self.wi_0(x)) * self.wi_1(x)) + residual

class Transformer(nn.Module):
    def __init__(
        self, input_dim, output_dim, dim, num_layers, num_heads=8, exp_fac=4,
        rope_seq_length=784, class_count=1000, cond_seq_len=1000,
        use_noise_cond=False
    ):
        super().__init__()
        self.dim = dim
        self.class_count = class_count
        self.input_layer = nn.Linear(input_dim, dim)
        self.class_embed = nn.Embedding(class_count, dim)
        self.class_norm = SoftClamp(dim=dim)
        
        self.use_noise_cond = use_noise_cond
        if self.use_noise_cond:
            self.noise_embed = nn.Linear(2, dim) 
        
        self.blocks = nn.ModuleList([
            nn.ModuleDict({"attn": AttentionBlock(dim, num_heads, rope_seq_length, use_rope=True), "glu": GLU(dim, exp_fac)})
            for _ in range(num_layers)
        ])
        self.out_norm = SoftClamp(dim)
        self.output_layer = nn.Linear(dim, output_dim)

    def forward(self, x, condition, noise_level=None):
        x_proj = self.input_layer(x)
        
        class_vec = self.class_embed(condition.to(self.class_embed.weight.device))[
            :, None, :
        ]
        
        if self.use_noise_cond and noise_level is not None:
            if noise_level.dim() == 0:
                noise_level = noise_level.repeat(x.shape[0])
            
            noise_sin = torch.sin(noise_level * 3.14159).unsqueeze(1)
            noise_cos = torch.cos(noise_level * 3.14159).unsqueeze(1)
            noise_input = torch.cat([noise_sin, noise_cos], dim=1).to(x_proj.dtype)
            
            noise_vec = self.noise_embed(noise_input)[:, None, :]
            class_vec = class_vec + noise_vec

        class_vec = self.class_norm(class_vec)
        tokens = torch.cat((class_vec, x_proj), dim=1)
        
        for block in self.blocks:
            tokens = block["attn"](tokens)
            tokens = block["glu"](tokens)
        output_tokens = self.out_norm(tokens)
        output = self.output_layer(output_tokens[:, 1:, ...])
        return output


from einops import rearrange
def image_flatten(latents, shuffle_size=16):
    return (rearrange(latents, "n c (h dh) (w dw) -> n (h w) (c dh dw)", dh=shuffle_size, dw=shuffle_size), latents.shape)

def image_unflatten(latents, shape, shuffle_size=16):
    n, c, h, w = shape
    return rearrange(latents, "n (h w) (c dh dw) -> n c (h dh) (w dw)", dh=shuffle_size, dw=shuffle_size, c=c, h=h // shuffle_size, w=w // shuffle_size)


class ReplayBuffer:
    def __init__(self, max_size=50, prob=0.5):
        assert max_size > 0, "Replay buffer size must be positive"
        self.max_size = max_size
        self.buffer = []
        self.prob = prob

    def push_and_pop(self, data):
        to_return = []
        for element in data.data:
            element = torch.unsqueeze(element, 0)
            if len(self.buffer) < self.max_size:
                self.buffer.append(element)
                to_return.append(element)
            else:
                if torch.rand(1).item() > self.prob:
                    i = torch.randint(0, self.max_size - 1, (1,)).item()
                    to_return.append(self.buffer[i].clone())
                    self.buffer[i] = element
                else:
                    to_return.append(element)
        return torch.cat(to_return)


def save_checkpoint(path, epoch, G, D, optimizer_G, optimizer_D, noise_lerp_val, prev_d_loss_metric):
    """Save a training checkpoint with all state needed for resuming."""
    checkpoint = {
        'epoch': epoch,
        'G_state_dict': G.state_dict(),
        'D_state_dict': D.state_dict(),
        'optimizer_G_state_dict': optimizer_G.state_dict(),
        'optimizer_D_state_dict': optimizer_D.state_dict(),
        'noise_lerp_val': noise_lerp_val,
        'prev_d_loss_metric': prev_d_loss_metric,
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(checkpoint, path)
    print(f"Checkpoint saved to {path}")


def load_checkpoint(path, G, D, optimizer_G, optimizer_D, device):
    """Load a training checkpoint and return the training state."""
    if not os.path.exists(path):
        print(f"No checkpoint found at {path}, starting from scratch")
        return 0, 1.0, 0.693147
    
    checkpoint = torch.load(path, map_location=device)
    G.load_state_dict(checkpoint['G_state_dict'])
    D.load_state_dict(checkpoint['D_state_dict'])
    optimizer_G.load_state_dict(checkpoint['optimizer_G_state_dict'])
    optimizer_D.load_state_dict(checkpoint['optimizer_D_state_dict'])
    
    epoch = checkpoint['epoch']
    noise_lerp_val = checkpoint['noise_lerp_val']
    prev_d_loss_metric = checkpoint['prev_d_loss_metric']
    
    print(f"Checkpoint loaded from {path}")
    print(f"Resuming from epoch {epoch}, noise_lerp_val={noise_lerp_val:.4f}")
    return epoch, noise_lerp_val, prev_d_loss_metric


def setup_distributed():
    """Initialize distributed training."""
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ['LOCAL_RANK'])
    else:
        rank = 0
        world_size = 1
        local_rank = 0
    
    if world_size > 1:
        dist.init_process_group(backend='nccl')
        torch.cuda.set_device(local_rank)
    
    return rank, world_size, local_rank


def cleanup_distributed():
    """Clean up distributed training."""
    if dist.is_initialized():
        dist.destroy_process_group()


def sync_gradients(model, world_size):
    """Manually synchronize gradients across all processes."""
    if world_size == 1:
        return
    
    for param in model.parameters():
        if param.grad is not None:
            dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
            param.grad /= world_size


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume from')
    args = parser.parse_args()
    
    # Setup distributed training
    rank, world_size, local_rank = setup_distributed()
    is_main_process = rank == 0
    
    training_config = {
        "batch_size": 128, 
        "gradient_accumulation_steps": 128//32,
        "lr": 5e-5, "num_epochs": 1000, "eval_interval": 5,
        "preview_path": "/mnt/sata-4tb/imagenet_gan_training", 
        "wandb_project": "Feedback-Loop-GAN",
        "ckpt_path": "/mnt/sata-4tb/imagenet_gan_training", 
        "model_config": {
            "input_dim": 3 * 256, "output_dim": 3 * 256, "dim": 768, "num_layers": 12, "num_heads": 12,
            "rope_seq_length": 32**2 + 30, "cond_seq_len": 1000, "class_count": 1000,
            "use_noise_cond": False
        },
        "d_model_config": {
            "input_dim": 3 * 256, "output_dim": 3 * 256, "dim": 768, "num_layers": 12, "num_heads": 12,
            "rope_seq_length": 32**2 + 30, "cond_seq_len": 1000, "class_count": 1000,
            "use_noise_cond": True
        },
        "replay_buffer_size": 50, "replay_buffer_prob": 0.8
    }
    
    DEVICE = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0 + rank)  # Different seed per rank for data loading

    # ImageNet preprocessing
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(256),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    # Load ImageNet dataset from Hugging Face
    from datasets import load_dataset
    
    if is_main_process:
        print("Loading ImageNet from Hugging Face...")
    
    hf_dataset = load_dataset("ILSVRC/imagenet-1k", split="train", streaming=False)
    
    # Convert to PyTorch dataset with transforms
    def transform_hf_dataset(example):
        image = example['image'][0].convert('RGB')
        image = transform(image)
        return {'image': [image], 'label': example['label']}
    
    hf_dataset.set_transform(transform_hf_dataset)
    
    # Wrapper to make it compatible with DataLoader
    class HFDatasetWrapper(torch.utils.data.Dataset):
        def __init__(self, hf_dataset):
            self.dataset = hf_dataset
        
        def __len__(self):
            return len(self.dataset)
        
        def __getitem__(self, idx):
            item = self.dataset[idx]
            return item['image'], item['label']
    
    dataset = HFDatasetWrapper(hf_dataset)
    
    # Use DistributedSampler for distributed training
    sampler = DistributedSampler(
        dataset, 
        num_replicas=world_size, 
        rank=rank, 
        shuffle=True,
        seed=0
    ) if world_size > 1 else None
    
    loader = DataLoader(
        dataset, 
        batch_size=training_config["batch_size"], 
        sampler=sampler,
        shuffle=(sampler is None),  # Only shuffle if not using sampler
        pin_memory=True, 
        num_workers=4
    )

    replay_buffer = ReplayBuffer(
        max_size=training_config["replay_buffer_size"] * training_config["batch_size"], 
        prob=training_config["replay_buffer_prob"]
    )

    # Initialize models
    G = Transformer(**training_config["model_config"]).to(DEVICE)
    D = Transformer(**training_config["d_model_config"]).to(DEVICE)
    
    optimizer_G = RMSprop(G.parameters(), lr=training_config["lr"])
    optimizer_D = RMSprop(D.parameters(), lr=training_config["lr"])

    # Initialize training state
    start_epoch = 0
    target_d_loss = 0.693147
    noise_lerp_val = 1.0
    prev_d_loss_metric = target_d_loss
    
    # Load checkpoint if resuming (only on main process, then broadcast)
    if args.resume and is_main_process:
        start_epoch, noise_lerp_val, prev_d_loss_metric = load_checkpoint(
            args.resume, G, D, optimizer_G, optimizer_D, DEVICE
        )
        start_epoch += 1
    
    # Broadcast state to all processes
    if world_size > 1:
        state_tensor = torch.tensor([start_epoch, noise_lerp_val, prev_d_loss_metric], device=DEVICE)
        dist.broadcast(state_tensor, src=0)
        start_epoch, noise_lerp_val, prev_d_loss_metric = state_tensor.tolist()
        
        # Broadcast model weights
        for model in [G, D]:
            for param in model.parameters():
                dist.broadcast(param.data, src=0)

    noise_ema_decay = 0.95
    natural_decay = 0.98
    avg_d_logits = 0.0
    
    d_total_loss = torch.tensor(0)
    g_relativistic_loss = torch.tensor(0)
    fake_grad = torch.tensor([0.0])

    if training_config["wandb_project"] and is_main_process:
        wandb.init(project=training_config["wandb_project"], name=training_config["preview_path"], resume="allow")

    for epoch in range(start_epoch, training_config["num_epochs"]):
        # Set epoch for sampler (ensures different shuffle each epoch)
        if sampler is not None:
            sampler.set_epoch(epoch)
        
        if is_main_process:
            progress_bar = tqdm(total=len(loader), desc=f"Epoch {epoch}")
        
        for batch_idx, (real_full, label_full) in enumerate(loader):
            if label_full.shape[0] != training_config["batch_size"]:
                continue

            # Update Dynamic Noise Scale
            raw_scale = 1.0 - (prev_d_loss_metric / target_d_loss)
            raw_scale = max(0.0, min(1.0, raw_scale))
            noise_lerp_val = (noise_ema_decay * noise_lerp_val) + ((1 - noise_ema_decay) * raw_scale)

            noise_level_tensor = torch.tensor(noise_lerp_val, device=DEVICE)

            # Train Discriminator
            optimizer_D.zero_grad(set_to_none=True)
            d_logits_list = []
            
            for i in range(training_config["gradient_accumulation_steps"]):
                if i > 5: break
                
                start = i * (training_config["batch_size"] // training_config["gradient_accumulation_steps"])
                end = start + (training_config["batch_size"] // training_config["gradient_accumulation_steps"])
                real = real_full[start:end].to(DEVICE)
                label = label_full[start:end].to(DEVICE)

                x1, image_shape = image_flatten(real)
                noise = torch.randn_like(x1)

                with torch.autocast("cuda", torch.bfloat16):
                    fake = G(noise, label).detach()
                    fake_from_buffer = replay_buffer.push_and_pop(fake)

                    x1.requires_grad = True
                    fake_from_buffer.requires_grad = True

                    real_noise_proxy = torch.randn_like(x1)
                    fake_noise_proxy = torch.randn_like(fake_from_buffer)
                    
                    real_noisy = torch.lerp(x1, real_noise_proxy, noise_lerp_val)
                    fake_noisy = torch.lerp(fake_from_buffer, fake_noise_proxy, noise_lerp_val)

                    d_real_scores = D(real_noisy, label, noise_level=noise_level_tensor)
                    d_fake_scores = D(fake_noisy, label, noise_level=noise_level_tensor)

                    d_relativistic_logits = F.softplus(d_real_scores - d_fake_scores)
                    d_relativistic_loss = d_relativistic_logits.mean()
                    
                    d_logits_list.append(d_relativistic_loss.item())

                    # Scale loss for gradient accumulation
                    loss_d_normalized = d_relativistic_loss / training_config["gradient_accumulation_steps"]

                loss_d_normalized.backward()

            # Synchronize gradients across all processes
            sync_gradients(D, world_size)
            
            avg_d_logits = sum(d_logits_list) / len(d_logits_list) if d_logits_list else 0
            
            # Average metrics across all processes
            if world_size > 1:
                avg_d_logits_tensor = torch.tensor(avg_d_logits, device=DEVICE)
                dist.all_reduce(avg_d_logits_tensor, op=dist.ReduceOp.SUM)
                avg_d_logits = (avg_d_logits_tensor / world_size).item()
            
            prev_d_loss_metric = avg_d_logits
            optimizer_D.step()

            # Train Generator
            if avg_d_logits < target_d_loss:
                optimizer_G.zero_grad(set_to_none=True)
                for i in range(training_config["gradient_accumulation_steps"]):
                    start = i * (training_config["batch_size"] // training_config["gradient_accumulation_steps"])
                    end = start + (training_config["batch_size"] // training_config["gradient_accumulation_steps"])
                    real = real_full[start:end].to(DEVICE)
                    label = label_full[start:end].to(DEVICE)

                    x1, _ = image_flatten(real)
                    noise = torch.randn_like(x1)

                    with torch.autocast("cuda", torch.bfloat16):
                        fake_for_g = G(noise, label)
                        
                        real_noise_proxy = torch.randn_like(x1)
                        fake_noise_proxy = torch.randn_like(fake_for_g)
                        
                        real_noisy = torch.lerp(x1, real_noise_proxy, noise_lerp_val)
                        fake_noisy = torch.lerp(fake_for_g, fake_noise_proxy, noise_lerp_val)

                        d_real_scores_for_g = D(real_noisy.detach(), label, noise_level=noise_level_tensor)
                        d_fake_scores_for_g = D(fake_noisy, label, noise_level=noise_level_tensor)

                        g_relativistic_logits = F.softplus(d_fake_scores_for_g - d_real_scores_for_g)
                        g_relativistic_loss = g_relativistic_logits.mean()
                        
                        # Scale loss for gradient accumulation
                        g_loss_for_backward = g_relativistic_loss / training_config["gradient_accumulation_steps"]

                    fake_grad = grad(
                        outputs=g_loss_for_backward, inputs=fake_for_g,
                        create_graph=True, retain_graph=True, only_inputs=True
                    )[0]
                    fake_for_g.backward(fake_grad.detach())
                
                # Synchronize gradients across all processes
                sync_gradients(G, world_size)
                optimizer_G.step()
            
            # Logging (only on main process)
            if is_main_process:
                with torch.no_grad():
                    progress_bar.set_description(
                        f"D: {d_relativistic_loss.item():.3f} | "
                        f"Noise: {noise_lerp_val:.3f} | "
                        f"AvgLogit: {avg_d_logits:.3f}"
                    )
                    progress_bar.update(1)
                    
                    if training_config["wandb_project"]:
                        wandb.log({
                            "D Loss": d_relativistic_loss.item(), 
                            "G Loss": g_relativistic_loss.item(), 
                            "Noise Scale": noise_lerp_val,
                            "Avg D Logits": avg_d_logits,
                        })

                    if batch_idx > 0 and batch_idx % training_config["eval_interval"] == 0:
                        with torch.no_grad():
                            G.eval()
                            with torch.autocast("cuda", torch.bfloat16):
                                fixed_noise = torch.randn(8, x1.shape[1], x1.shape[2], device=DEVICE)
                                fixed_labels = label_full[:8].to(DEVICE)
                                fake_samples = G(fixed_noise, fixed_labels)
                            G.train()
                            fake_unflattened = image_unflatten(fake_samples, (8, *image_shape[1:]))
                            
                            # Denormalize ImageNet images for visualization
                            mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(DEVICE)
                            std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(DEVICE)
                            fake_denorm = fake_unflattened * std + mean
                            
                            os.makedirs(training_config["preview_path"], exist_ok=True)
                            img_path = f"{training_config['preview_path']}/epoch_{epoch}_{batch_idx}.jpg"
                            save_image(make_grid(fake_denorm.clip(0, 1), nrow=4), img_path)
                            if training_config["wandb_project"]:
                                wandb.log({"example_image": wandb.Image(img_path)})

        if is_main_process:
            progress_bar.close()
        
        # Save checkpoint at end of epoch (only on main process)
        if is_main_process:
            checkpoint_path = f"{training_config['ckpt_path']}/checkpoint_epoch_{epoch}.pth"
            save_checkpoint(checkpoint_path, epoch, G, D, optimizer_G, optimizer_D, 
                           noise_lerp_val, prev_d_loss_metric)
            
            # Also save latest checkpoint for easy resuming
            latest_path = f"{training_config['ckpt_path']}/checkpoint_latest.pth"
            save_checkpoint(latest_path, epoch, G, D, optimizer_G, optimizer_D,
                           noise_lerp_val, prev_d_loss_metric)
        
        # Synchronize all processes before next epoch
        if world_size > 1:
            dist.barrier()

    cleanup_distributed()

if __name__ == "__main__":
    main()