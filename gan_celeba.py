import os
import wandb
from tqdm import tqdm
import argparse

import torch
import torchvision
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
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
        self.register_buffer(
            "cos_cached", emb.cos()[None, None, :, :], persistent=False
        )
        self.register_buffer(
            "sin_cached", emb.sin()[None, None, :, :], persistent=False
        )

    def forward(self, x, seq_dim=1):
        return (
            self.cos_cached[:, :, : x.shape[seq_dim], :],
            self.sin_cached[:, :, : x.shape[seq_dim], :],
        )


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
        q = q.view(q.shape[0], q.shape[1], self.num_heads, self.head_dim).transpose(
            1, 2
        )
        k = k.view(k.shape[0], k.shape[1], self.num_heads, self.head_dim).transpose(
            1, 2
        )
        v = v.view(v.shape[0], v.shape[1], self.num_heads, self.head_dim).transpose(
            1, 2
        )
        cos, sin = self.rope(x, seq_dim=1)
        if self.use_rope:
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
        out = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=attention_mask
        )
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
        self,
        input_dim,
        output_dim,
        dim,
        num_layers,
        num_heads=8,
        exp_fac=4,
        rope_seq_length=784,
        class_count=10,
        cond_seq_len=40,
    ):
        super().__init__()
        self.dim = dim
        self.class_count = class_count
        self.input_layer = nn.Linear(input_dim, dim)
        self.class_embed = nn.Linear(cond_seq_len, dim)
        self.class_norm = SoftClamp(dim=dim)
        self.blocks = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "attn": AttentionBlock(
                            dim, num_heads, rope_seq_length, use_rope=True
                        ),
                        "glu": GLU(dim, exp_fac),
                    }
                )
                for _ in range(num_layers)
            ]
        )
        self.out_norm = SoftClamp(dim)
        self.output_layer = nn.Linear(dim, output_dim)

    def forward(self, x, condition):
        x_proj = self.input_layer(x)
        class_vec = self.class_embed(
            condition[..., None].to(self.class_embed.weight.dtype)
        )[:, None, :]
        class_vec = self.class_norm(class_vec)
        tokens = torch.cat((class_vec, x_proj), dim=1)
        for block in self.blocks:
            tokens = block["attn"](tokens)
            tokens = block["glu"](tokens)
        output_tokens = self.out_norm(tokens)
        output = self.output_layer(output_tokens[:, 1:, ...])
        return output


class Transformer(nn.Module):
    def __init__(
        self,
        input_dim,
        output_dim,
        dim,
        num_layers,
        num_heads=8,
        exp_fac=4,
        rope_seq_length=784,
        class_count=10,
        cond_seq_len=40,
        use_noise_cond=False,  # <--- NEW FLAG
    ):
        super().__init__()
        self.dim = dim
        self.class_count = class_count
        self.input_layer = nn.Linear(input_dim, dim)
        self.class_embed = nn.Linear(cond_seq_len, dim)
        self.class_norm = SoftClamp(dim=dim)

        # <--- NEW: Noise Embedding
        self.use_noise_cond = use_noise_cond
        if self.use_noise_cond:
            # We map a single scalar (noise level) to the dimension
            # We will map sin/cos of the noise to the embedding for better stability
            self.noise_embed = nn.Linear(2, dim)

        self.blocks = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "attn": AttentionBlock(
                            dim, num_heads, rope_seq_length, use_rope=True
                        ),
                        "glu": GLU(dim, exp_fac),
                    }
                )
                for _ in range(num_layers)
            ]
        )
        self.out_norm = SoftClamp(dim)
        self.output_layer = nn.Linear(dim, output_dim)

    def forward(self, x, condition, noise_level=None):
        x_proj = self.input_layer(x)

        # Standard Class Conditioning
        class_vec = self.class_embed(condition.to(self.class_embed.weight.dtype))[
            :, None, :
        ]
        # <--- NEW: Add Noise Embedding to the Conditioning
        if self.use_noise_cond and noise_level is not None:
            # Expect noise_level to be shape [Batch] or Scalar
            if noise_level.dim() == 0:
                noise_level = noise_level.repeat(x.shape[0])

            # Create Sinusoidal Features for the scalar [B, 1]
            # This helps the network understand the continuous magnitude better than a raw float
            noise_sin = torch.sin(noise_level * 3.14159).unsqueeze(1)
            noise_cos = torch.cos(noise_level * 3.14159).unsqueeze(1)
            noise_input = torch.cat([noise_sin, noise_cos], dim=1).to(
                x_proj.dtype
            )  # [B, 2]

            noise_vec = self.noise_embed(noise_input)[:, None, :]  # [B, 1, Dim]

            # Add to class vector (Conditioning composition)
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
    return (
        rearrange(
            latents,
            "n c (h dh) (w dw) -> n (h w) (c dh dw)",
            dh=shuffle_size,
            dw=shuffle_size,
        ),
        latents.shape,
    )


def image_unflatten(latents, shape, shuffle_size=16):
    n, c, h, w = shape
    return rearrange(
        latents,
        "n (h w) (c dh dw) -> n c (h dh) (w dw)",
        dh=shuffle_size,
        dw=shuffle_size,
        c=c,
        h=h // shuffle_size,
        w=w // shuffle_size,
    )


class ReplayBuffer:
    """
    A simple replay buffer for storing past generated images, using torch for
    reproducible random number generation.
    """

    def __init__(self, max_size=50, prob=0.5):
        assert max_size > 0, "Replay buffer size must be positive"
        self.max_size = max_size
        self.buffer = []
        self.prob = prob

    def push_and_pop(self, data):
        """
        Pushes new data into the buffer and returns a mix of old and new data.
        For each new image, with 50% probability, it is swapped with a random
        image from the buffer. This uses torch's random functions for reproducibility.
        """
        to_return = []
        for element in data.data:
            element = torch.unsqueeze(element, 0)
            if len(self.buffer) < self.max_size:
                self.buffer.append(element)
                to_return.append(element)
            else:
                # Use torch.rand for a random float between 0 and 1
                if torch.rand(1).item() > self.prob:
                    # Use torch.randint for a random integer
                    i = torch.randint(0, self.max_size - 1, (1,)).item()
                    to_return.append(self.buffer[i].clone())
                    self.buffer[i] = element
                else:
                    to_return.append(element)
        return torch.cat(to_return)


def rescale_gradients(model, scale: float):
    """
    Rescales the gradients of all parameters in a model by a constant factor.

    Args:
        model (torch.nn.Module): The model whose gradients will be rescaled.
        scale (float): The scaling factor to apply to each gradient.
    """
    for p in model.parameters():
        if p.grad is not None:
            p.grad.data.mul_(scale)


def main():
    training_config = {
        "batch_size": 32,
        "gradient_accumulation_steps": 32 // 8,
        "lr": 1e-5,
        "num_epochs": 100000,
        "eval_interval": 5,
        "preview_path": "/mnt/nvme-3.5tb/lodestone/celeba",
        "wandb_project": "r3gan_celeba_transformer",
        "ckpt_path": "/mnt/nvme-3.5tb/lodestone/celeba",
        "model_config": {
            "input_dim": 3 * 256,
            "output_dim": 3 * 256,
            "dim": 768,
            "num_layers": 12,
            "num_heads": 12,
            "rope_seq_length": 32**2 + 30,
            "cond_seq_len": 40,
            "use_noise_cond": False,  # Generator doesn't need noise cond
        },
        "d_model_config": {
            "input_dim": 3 * 256,
            "output_dim": 3 * 256,
            "dim": 768,
            "num_layers": 12,
            "num_heads": 12,
            "rope_seq_length": 32**2 + 30,
            "cond_seq_len": 40,
            "use_noise_cond": True,  # <--- Discriminator needs noise cond
        },
        "replay_buffer_size": 50,
        "replay_buffer_prob": 0.8,
    }
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)

    # The DataLoader loads the full effective batch
    micro_batch_size = (
        training_config["batch_size"] // training_config["gradient_accumulation_steps"]
    )

    transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(256),
            transforms.ToTensor(),
            transforms.Normalize(
                (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)
            ),  # Normalize to [-1, 1]
        ]
    )
    dataset = torchvision.datasets.CelebA(
        root="celeba/", split="train", transform=transform, download=True
    )

    # Data Loader
    # transform = transforms.Compose([
    #     transforms.ToTensor(),
    #     transforms.Normalize([0.5], [0.5]),
    # ])

    # dataset = torchvision.datasets.MNIST(root="mnist/", train=True, transform=transform, download=True)
    loader = DataLoader(
        dataset,
        batch_size=training_config["batch_size"],
        shuffle=True,
        pin_memory=True,
        num_workers=4,
    )

    replay_buffer = ReplayBuffer(
        max_size=training_config["replay_buffer_size"] * training_config["batch_size"],
        prob=training_config["replay_buffer_prob"],
    )

    G = Transformer(**training_config["model_config"]).to(DEVICE)
    D = Transformer(**training_config["d_model_config"]).to(DEVICE)
    optimizer_G = RMSprop(
        G.parameters(), lr=training_config["lr"]
    )  # , betas=(0.5, 0.9))
    optimizer_D = RMSprop(
        D.parameters(), lr=training_config["lr"]
    )  # , betas=(0.5, 0.9))

    # --- Dynamic Noise Variables ---
    target_d_loss = 0.693147
    noise_lerp_val = 0.0
    noise_ema_decay = 0.95  # Slower decay for stability
    prev_d_loss_metric = target_d_loss
    avg_d_logits = 0.0

    d_total_loss = torch.tensor(0)
    g_relativistic_loss = torch.tensor(0)
    fake_grad = torch.tensor([0.0])

    if training_config["wandb_project"]:
        wandb.init(
            project=training_config["wandb_project"],
            name=training_config["preview_path"],
        )

    for epoch in range(training_config["num_epochs"]):
        progress_bar = tqdm(total=len(loader), desc=f"Epoch {epoch}")

        for batch_idx, (real_full, label_full) in enumerate(loader):
            if label_full.shape[0] != training_config["batch_size"]:
                continue

            # --- Update Dynamic Noise Scale ---
            # If D is winning (loss near 0), scale -> 1.0 (High noise).
            # If D is losing (loss near target), scale -> 0.0 (Low noise).
            raw_scale = 1.0 - (prev_d_loss_metric / target_d_loss)
            raw_scale = max(0.0, min(1.0, raw_scale))
            noise_lerp_val = (noise_ema_decay * noise_lerp_val) + (
                (1 - noise_ema_decay) * raw_scale
            )

            # Create a tensor for the noise level to pass to D
            noise_level_tensor = torch.tensor(noise_lerp_val, device=DEVICE)

            # ---------------------------------------------
            # 1. Train the Discriminator (Single Pass)
            # ---------------------------------------------
            optimizer_D.zero_grad(set_to_none=True)
            d_logits_list = []

            for i in range(training_config["gradient_accumulation_steps"]):
                if i > 5:
                    break  # Optimization from gist

                start = i * micro_batch_size
                end = start + micro_batch_size
                real = real_full[start:end].to(DEVICE)
                label = label_full[start:end].to(DEVICE).float()

                x1, image_shape = image_flatten(real)
                noise = torch.randn_like(x1)

                with torch.autocast("cuda", torch.bfloat16):
                    # Generate Fake
                    fake = G(noise, label).detach()
                    fake_from_buffer = replay_buffer.push_and_pop(fake)

                    x1.requires_grad = True
                    fake_from_buffer.requires_grad = True

                    # --- Apply Noise via LERP ---
                    # We create one noisy view for real and fake
                    real_noise_proxy = torch.randn_like(x1)
                    fake_noise_proxy = torch.randn_like(fake_from_buffer)

                    real_noisy = torch.lerp(x1, real_noise_proxy, noise_lerp_val)
                    fake_noisy = torch.lerp(
                        fake_from_buffer, fake_noise_proxy, noise_lerp_val
                    )

                    # --- Forward Pass (Conditioned on Noise Level) ---
                    # D knows how noisy the image is, so it focuses on structure, not high-freq noise
                    d_real_scores = D(real_noisy, label, noise_level=noise_level_tensor)
                    d_fake_scores = D(fake_noisy, label, noise_level=noise_level_tensor)

                    # --- Relativistic Loss ---
                    # We compute loss directly on the noisy outputs
                    d_relativistic_logits = F.softplus(d_real_scores - d_fake_scores)
                    d_relativistic_loss = d_relativistic_logits.mean()

                    d_logits_list.append(d_relativistic_loss.item())

                    # No separate R1 calculation needed! The noise injection IS the regularization.
                    loss_d_normalized = (
                        d_relativistic_loss
                        / training_config["gradient_accumulation_steps"]
                    )

                loss_d_normalized.backward()

            avg_d_logits = (
                sum(d_logits_list) / len(d_logits_list) if d_logits_list else 0
            )
            prev_d_loss_metric = avg_d_logits  # Update metric for next noise calc
            optimizer_D.step()

            # -----------------------------------------
            # 2. Train the Generator
            # -----------------------------------------
            # We also noise the inputs for G's update so D provides consistent gradients

            if avg_d_logits < (target_d_loss - 0.1):
                optimizer_G.zero_grad(set_to_none=True)
                for i in range(training_config["gradient_accumulation_steps"]):
                    start = i * micro_batch_size
                    end = start + micro_batch_size
                    real = real_full[start:end].to(DEVICE)
                    label = label_full[start:end].to(DEVICE).float()

                    x1, _ = image_flatten(real)
                    noise = torch.randn_like(x1)

                    with torch.autocast("cuda", torch.bfloat16):
                        fake_for_g = G(noise, label)

                        # Apply same noise logic for G training
                        real_noise_proxy = torch.randn_like(x1)
                        fake_noise_proxy = torch.randn_like(fake_for_g)

                        real_noisy = torch.lerp(x1, real_noise_proxy, noise_lerp_val)
                        fake_noisy = torch.lerp(
                            fake_for_g, fake_noise_proxy, noise_lerp_val
                        )

                        # D is still conditioned on the noise level
                        d_real_scores_for_g = D(
                            real_noisy.detach(), label, noise_level=noise_level_tensor
                        )
                        d_fake_scores_for_g = D(
                            fake_noisy, label, noise_level=noise_level_tensor
                        )

                        g_relativistic_logits = F.softplus(
                            d_fake_scores_for_g - d_real_scores_for_g
                        )
                        g_relativistic_loss = g_relativistic_logits.mean()

                        g_loss_for_backward = (
                            g_relativistic_loss
                            / training_config["gradient_accumulation_steps"]
                        )

                    # Compute grads
                    fake_grad = grad(
                        outputs=g_loss_for_backward,
                        inputs=fake_for_g,
                        create_graph=True,
                        retain_graph=True,
                        only_inputs=True,
                    )[0]
                    fake_for_g.backward(
                        fake_grad.detach().div_(
                            fake_grad.detach().std(correction=0).add(1e-5)
                        )
                    )

                optimizer_G.step()

            # --- Logging ---
            with torch.no_grad():
                progress_bar.set_description(
                    f"D: {d_relativistic_loss.item():.3f} | "
                    f"Noise: {noise_lerp_val:.3f} | "
                    f"AvgLogit: {avg_d_logits:.3f}"
                )
                progress_bar.update(1)

                if training_config["wandb_project"]:
                    wandb.log(
                        {
                            "D Loss": d_relativistic_loss.item(),
                            "G Loss": g_relativistic_loss.item(),
                            "Noise Scale": noise_lerp_val,
                            "Avg D Logits": avg_d_logits,
                        }
                    )

                if batch_idx > 0 and batch_idx % training_config["eval_interval"] == 0:
                    with torch.no_grad():
                        G.eval()
                        with torch.autocast("cuda", torch.bfloat16):
                            fixed_noise = torch.randn(
                                8, x1.shape[1], x1.shape[2], device=DEVICE
                            )
                            fixed_labels = label_full[:8].to(DEVICE).float()
                            fake_samples = G(fixed_noise, fixed_labels)
                        G.train()
                        fake_unflattened = image_unflatten(
                            fake_samples, (8, *image_shape[1:])
                        )
                        os.makedirs(training_config["preview_path"], exist_ok=True)
                        img_path = f"{training_config['preview_path']}/epoch_{epoch}_{batch_idx}.jpg"
                        save_image(
                            make_grid((fake_unflattened.clip(-1, 1) + 1) / 2, nrow=4),
                            img_path,
                        )
                        if training_config["wandb_project"]:
                            wandb.log({"example_image": wandb.Image(img_path)})

        progress_bar.close()
        os.makedirs(training_config["ckpt_path"], exist_ok=True)
        torch.save(G.state_dict(), f"{training_config['ckpt_path']}/G_{epoch}.pth")
        torch.save(D.state_dict(), f"{training_config['ckpt_path']}/D_{epoch}.pth")


if __name__ == "__main__":
    main()
