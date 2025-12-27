"""
Modal deployment for TurboDiffusion with Wan 2.2 Image-to-Video generation.
PERSISTENT VRAM VERSION - Models stay loaded between calls, no cold boot penalty.

TurboDiffusion accelerates video generation by 100-200x using:
- SageAttention/SLA (Sparse-Linear Attention) for attention acceleration
- rCM for timestep distillation

Available models:
- Wan2.2-A14B (720p) - High quality I2V with dual noise model architecture

Wan 2.2 I2V uses a two-model approach:
- High noise model: Handles initial denoising steps (high noise levels)
- Low noise model: Handles final refinement steps (low noise levels)
- Boundary at 0.9 timestep switches between models

Usage:
    modal deploy modal_wan22_turbodiffusion_persistent.py
    modal serve modal_wan22_turbodiffusion_persistent.py  # For development
"""

from io import BytesIO
from pathlib import Path
from typing import Optional
import base64
import tempfile
import os

import modal

# Create the Modal image with all necessary dependencies
image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-devel-ubuntu22.04",
        add_python="3.12",
    )
    .entrypoint([])
    .apt_install(
        "git",
        "libgl1-mesa-glx",
        "libglib2.0-0",
        "libsm6",
        "libxext6",
        "libxrender-dev",
        "libgomp1",
        "ffmpeg",
        "build-essential",
        "ninja-build",
        "wget",
        "curl",
        "g++",
    )
    .pip_install("uv", "packaging", "ninja", "wheel", "setuptools")
    .run_commands(
        # Install PyTorch with CUDA 12.8
        "uv pip install --system --compile-bytecode torch==2.7.1 torchvision torchaudio --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu128",
    )
    .run_commands(
        # Install flash-attn from prebuilt wheel
        "pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.7cxx11abiTRUE-cp312-cp312-linux_x86_64.whl",
    )
    .run_commands(
        # Clone TurboDiffusion repository with submodules
        "cd /root && git clone https://github.com/thu-ml/TurboDiffusion.git",
        "cd /root/TurboDiffusion && git submodule update --init --recursive",
    )
    .env(
        {
            "TORCH_CUDA_ARCH_LIST": "8.0;8.6;8.9;9.0",
            "CXX": "g++",
            "CC": "gcc",
        }
    )
    .run_commands(
        # Install TurboDiffusion from source
        "cd /root/TurboDiffusion && pip install -e . --no-build-isolation",
    )
    .run_commands(
        # Install SpargeAttn for SageSLA
        "pip install git+https://github.com/thu-ml/SpargeAttn.git --no-build-isolation",
    )
    .run_commands(
        # Install additional dependencies
        "uv pip install --system fastapi[standard]==0.115.4 python-multipart==0.0.12 huggingface_hub hf_transfer imageio imageio-ffmpeg 'numpy>=1.23.5,<2' Pillow",
    )
    .run_commands(
        # Download checkpoints during image build (using quantized models to fit both in VRAM)
        "mkdir -p /root/checkpoints",
        "wget -q --show-progress -O /root/checkpoints/Wan2.1_VAE.pth https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B/resolve/main/Wan2.1_VAE.pth",
        "wget -q --show-progress -O /root/checkpoints/models_t5_umt5-xxl-enc-bf16.pth https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B/resolve/main/models_t5_umt5-xxl-enc-bf16.pth",
        "wget -q --show-progress -O /root/checkpoints/TurboWan2.2-I2V-A14B-high-720P-quant.pth https://huggingface.co/TurboDiffusion/TurboWan2.2-I2V-A14B-720P/resolve/main/TurboWan2.2-I2V-A14B-high-720P-quant.pth",
        "wget -q --show-progress -O /root/checkpoints/TurboWan2.2-I2V-A14B-low-720P-quant.pth https://huggingface.co/TurboDiffusion/TurboWan2.2-I2V-A14B-720P/resolve/main/TurboWan2.2-I2V-A14B-low-720P-quant.pth",
    )
)

# Checkpoint directory (baked into image)
CHECKPOINT_DIR = Path("/root/checkpoints")

# Secrets for Hugging Face token (optional, not needed since we download during build)
secrets = [modal.Secret.from_name("wan22-secrets", required_keys=["HF_TOKEN"])]

# Set environment variables
image = image.env(
    {
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "HF_HOME": "/tmp/hf_cache",
        "TOKENIZERS_PARALLELISM": "false",
        "CUDA_VISIBLE_DEVICES": "0",
        "PYTHONPATH": "/root/TurboDiffusion/turbodiffusion",
    }
)

app = modal.App("turbodiffusion-wan22")

with image.imports():
    import sys
    import warnings
    import math
    from io import BytesIO
    from pathlib import Path

    warnings.filterwarnings("ignore")

    sys.path.insert(0, "/root/TurboDiffusion")
    sys.path.insert(0, "/root/TurboDiffusion/turbodiffusion")
    sys.path.insert(0, "/root/TurboDiffusion/turbodiffusion/inference")

    from fastapi import FastAPI, HTTPException, Depends, File, UploadFile, Form
    from fastapi.responses import Response
    from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
    from pydantic import BaseModel

    import numpy as np
    from PIL import Image
    from tqdm import tqdm


class ModelArgs:
    """Mock args object for create_model compatibility."""

    def __init__(
        self,
        model: str = "Wan2.2-A14B",
        attention_type: str = "sla",
        sla_topk: float = 0.1,
        quant_linear: bool = False,
        default_norm: bool = False,
    ):
        self.model = model
        self.attention_type = attention_type
        self.sla_topk = sla_topk
        self.quant_linear = quant_linear
        self.default_norm = default_norm


@app.cls(
    image=image,
    gpu="H100",  # 80GB VRAM - fits both models + text encoder + VAE
    secrets=secrets,
    scaledown_window=300,
    timeout=30 * 60,
    cpu="8",
    memory="60GiB",
)
class TurboDiffusionWan22:
    """
    TurboDiffusion Wan 2.2 Image-to-Video model class.
    PERSISTENT VERSION: Models stay loaded in VRAM between calls.

    Uses dual noise model architecture for high quality I2V generation.
    """

    @modal.enter()
    def enter(self):
        """Initialize and load ALL models on container start. They stay in VRAM."""
        print("=" * 60)
        print("Initializing TurboDiffusion Wan 2.2 I2V model (PERSISTENT)...")
        print("Loading models into VRAM - they will stay loaded between calls!")
        print("=" * 60)

        import torch
        import torchvision.transforms.v2 as T
        from einops import rearrange, repeat

        # TurboDiffusion imports (must be done here when GPU is available)
        from imaginaire.utils.io import save_image_or_video
        from rcm.datasets.utils import VIDEO_RES_SIZE_INFO
        from rcm.utils.umt5 import get_umt5_embedding, clear_umt5_memory
        from rcm.tokenizers.wan2pt1 import Wan2pt1VAEInterface
        from modify_model import create_model

        # Store imports as instance attributes for use in methods
        self.T = T
        self.rearrange = rearrange
        self.repeat = repeat
        self.save_image_or_video = save_image_or_video
        self.VIDEO_RES_SIZE_INFO = VIDEO_RES_SIZE_INFO
        self.get_umt5_embedding = get_umt5_embedding
        self.clear_umt5_memory = clear_umt5_memory
        self.Wan2pt1VAEInterface = Wan2pt1VAEInterface
        self.create_model = create_model

        torch._dynamo.config.suppress_errors = True

        self.torch = torch
        self.device = "cuda"
        self.checkpoint_dir = CHECKPOINT_DIR
        self.tensor_kwargs = {"device": "cuda", "dtype": torch.bfloat16}

        # Load VAE tokenizer
        print("Loading VAE tokenizer...")
        vae_path = str(self.checkpoint_dir / "Wan2.1_VAE.pth")
        self.tokenizer = self.Wan2pt1VAEInterface(vae_pth=vae_path)
        print("✓ VAE loaded")

        # Load text encoder path (we load embeddings on-demand but cache the path)
        self.text_encoder_path = str(
            self.checkpoint_dir / "models_t5_umt5-xxl-enc-bf16.pth"
        )
        print(f"✓ Text encoder path set: {self.text_encoder_path}")

        # Create args for model loading (using quantized models)
        args = ModelArgs(
            model="Wan2.2-A14B",
            attention_type="sla",
            sla_topk=0.1,
            quant_linear=True,  # Enable for quantized models
            default_norm=False,
        )

        # Load high noise model to GPU (H100 has enough VRAM for both)
        print("Loading high noise DiT model (quantized)...")
        high_noise_path = str(
            self.checkpoint_dir / "TurboWan2.2-I2V-A14B-high-720P-quant.pth"
        )
        self.high_noise_model = self.create_model(dit_path=high_noise_path, args=args)
        self.high_noise_model = self.high_noise_model.cuda().eval()
        print("✓ High noise model loaded to VRAM")

        torch.cuda.empty_cache()

        # Load low noise model to GPU (H100 has enough VRAM for both)
        print("Loading low noise DiT model (quantized)...")
        low_noise_path = str(
            self.checkpoint_dir / "TurboWan2.2-I2V-A14B-low-720P-quant.pth"
        )
        self.low_noise_model = self.create_model(dit_path=low_noise_path, args=args)
        self.low_noise_model = self.low_noise_model.cuda().eval()
        print("✓ Low noise model loaded to VRAM")

        torch.cuda.empty_cache()

        print("=" * 60)
        print("TurboDiffusion initialization complete!")
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(
            f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB"
        )
        allocated = torch.cuda.memory_allocated() / 1e9
        print(f"GPU Memory Allocated: {allocated:.2f} GB")
        print("Both models loaded to VRAM - true persistent inference!")
        print("=" * 60)

    @modal.method()
    def image_to_video(
        self,
        image_bytes: bytes,
        prompt: str,
        resolution: str = "720p",
        num_frames: int = 81,
        num_steps: int = 4,
        seed: Optional[int] = None,
        attention_type: str = "sagesla",
        sla_topk: float = 0.1,
        aspect_ratio: str = "16:9",
        sigma_max: float = 200.0,
        boundary: float = 0.9,
        use_ode: bool = True,
        adaptive_resolution: bool = True,
    ) -> bytes:
        """
        Generate a video from an image + text prompt using TurboDiffusion Wan 2.2.
        Models are already loaded in VRAM - no cold boot!

        Args:
            image_bytes: Input image as bytes (PNG/JPG)
            prompt: Text description for the video motion/content
            resolution: "480p" or "720p" (default "720p")
            num_frames: Number of frames (default 81 = ~5 seconds at 16fps)
            num_steps: Sampling steps 1-4 (default 4)
            seed: Random seed for reproducibility
            attention_type: "sla" or "sagesla" (default 'sla')
            sla_topk: Top-k ratio for SLA attention (default 0.1)
            aspect_ratio: Aspect ratio W:H (default "16:9")
            sigma_max: Initial sigma for rCM (default 200)
            boundary: Timestep boundary for model switching (default 0.9)
            use_ode: Use ODE sampling (sharper but less robust than SDE)
            adaptive_resolution: Adapt resolution to input image aspect ratio

        Returns:
            MP4 video as bytes
        """
        import uuid
        import os

        print("=" * 60)
        print(f"TurboDiffusion Wan 2.2 I2V Generation (PERSISTENT VRAM)")
        print(f"Prompt: {prompt[:100]}...")
        print(f"Resolution: {resolution}, Frames: {num_frames}, Steps: {num_steps}")
        print(f"Attention: {attention_type}, SLA TopK: {sla_topk}")
        print(f"Boundary: {boundary}, ODE: {use_ode}")
        print("=" * 60)

        torch = self.torch

        # Set seed
        if seed is None:
            seed = torch.randint(0, 2**31, (1,)).item()
        print(f"Using seed: {seed}")

        # Load and preprocess input image
        print("Processing input image...")
        input_image = Image.open(BytesIO(image_bytes)).convert("RGB")
        print(f"Input image size: {input_image.size}")

        # Calculate output resolution
        if adaptive_resolution:
            print("Adaptive resolution mode enabled.")
            base_w, base_h = self.VIDEO_RES_SIZE_INFO[resolution][aspect_ratio]
            max_resolution_area = base_w * base_h
            print(
                f"Target area based on {resolution} {aspect_ratio} (~{max_resolution_area} pixels)"
            )

            orig_w, orig_h = input_image.size
            image_aspect_ratio = orig_h / orig_w

            ideal_w = np.sqrt(max_resolution_area / image_aspect_ratio)
            ideal_h = np.sqrt(max_resolution_area * image_aspect_ratio)

            stride = self.tokenizer.spatial_compression_factor * 2
            lat_h = round(ideal_h / stride)
            lat_w = round(ideal_w / stride)
            h = lat_h * stride
            w = lat_w * stride

            print(
                f"Input aspect ratio: {image_aspect_ratio:.4f}. Adaptive resolution: {w}x{h}"
            )
        else:
            print("Fixed resolution mode.")
            w, h = self.VIDEO_RES_SIZE_INFO[resolution][aspect_ratio]
            print(f"Resolution set to: {w}x{h}")

        F = num_frames
        lat_h = h // self.tokenizer.spatial_compression_factor
        lat_w = w // self.tokenizer.spatial_compression_factor
        lat_t = self.tokenizer.get_latent_num_frames(F)

        # Preprocess image
        print(f"Preprocessing image to {w}x{h}...")
        T = self.T
        image_transforms = T.Compose(
            [
                T.ToImage(),
                T.Resize(size=(h, w), antialias=True),
                T.ToDtype(torch.float32, scale=True),
                T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )
        image_tensor = (
            image_transforms(input_image)
            .unsqueeze(0)
            .to(device=self.tensor_kwargs["device"], dtype=torch.float32)
        )

        # Encode image with VAE
        print("Encoding image with VAE...")
        with torch.no_grad():
            frames_to_encode = torch.cat(
                [
                    image_tensor.unsqueeze(2),
                    torch.zeros(1, 3, F - 1, h, w, device=image_tensor.device),
                ],
                dim=2,
            )  # -> B, C, T, H, W
            encoded_latents = self.tokenizer.encode(
                frames_to_encode
            )  # -> B, C_lat, T_lat, H_lat, W_lat

            del frames_to_encode
            torch.cuda.empty_cache()

        # Create mask for I2V conditioning
        msk = torch.zeros(
            1,
            4,
            lat_t,
            lat_h,
            lat_w,
            device=self.tensor_kwargs["device"],
            dtype=self.tensor_kwargs["dtype"],
        )
        msk[:, :, 0, :, :] = 1.0

        y = torch.cat([msk, encoded_latents.to(**self.tensor_kwargs)], dim=1)

        # Get text embeddings
        print(f"Computing text embedding for prompt: {prompt[:50]}...")
        with torch.no_grad():
            text_emb = self.get_umt5_embedding(
                checkpoint_path=self.text_encoder_path, prompts=prompt
            ).to(**self.tensor_kwargs)
        print("✓ Text embedding computed")

        # Prepare conditioning
        condition = {
            "crossattn_emb": text_emb,
            "y_B_C_T_H_W": y,
        }

        # Setup sampling
        state_shape = [self.tokenizer.latent_ch, lat_t, lat_h, lat_w]

        generator = torch.Generator(device=self.tensor_kwargs["device"])
        generator.manual_seed(seed)

        init_noise = torch.randn(
            1,
            *state_shape,
            dtype=torch.float32,
            device=self.tensor_kwargs["device"],
            generator=generator,
        )

        # Setup timesteps for rCM sampling
        mid_t = [1.5, 1.4, 1.0][: num_steps - 1]

        t_steps = torch.tensor(
            [math.atan(sigma_max), *mid_t, 0],
            dtype=torch.float64,
            device=init_noise.device,
        )

        # Convert TrigFlow timesteps to RectifiedFlow
        t_steps = torch.sin(t_steps) / (torch.cos(t_steps) + torch.sin(t_steps))

        x = init_noise.to(torch.float64) * t_steps[0]
        ones = torch.ones(x.size(0), 1, device=x.device, dtype=x.dtype)
        total_steps = t_steps.shape[0] - 1

        # Both models already in VRAM - no swapping needed
        print(f"Starting sampling with {total_steps} steps...")
        net = self.high_noise_model
        switched = False

        for i, (t_cur, t_next) in enumerate(
            tqdm(
                list(zip(t_steps[:-1], t_steps[1:])), desc="Sampling", total=total_steps
            )
        ):
            # Switch from high to low noise model at boundary (instant - both in VRAM)
            if t_cur.item() < boundary and not switched:
                net = self.low_noise_model
                switched = True
                print(f"Switched to low noise model at timestep {t_cur.item():.4f}")

            with torch.no_grad():
                v_pred = net(
                    x_B_C_T_H_W=x.to(**self.tensor_kwargs),
                    timesteps_B_T=(t_cur.float() * ones * 1000).to(
                        **self.tensor_kwargs
                    ),
                    **condition,
                ).to(torch.float64)

                if use_ode:
                    x = x - (t_cur - t_next) * v_pred
                else:
                    x = (1 - t_next) * (x - t_cur * v_pred) + t_next * torch.randn(
                        *x.shape,
                        dtype=torch.float32,
                        device=self.tensor_kwargs["device"],
                        generator=generator,
                    )

        samples = x.float()
        torch.cuda.empty_cache()

        # Decode with VAE
        print("Decoding video with VAE...")
        with torch.no_grad():
            video = self.tokenizer.decode(samples)

        to_show = video.float().cpu()
        to_show = (1.0 + to_show.clamp(-1, 1)) / 2.0

        # Save video to temp file
        output_id = str(uuid.uuid4())[:8]
        output_path = f"/tmp/output_{output_id}.mp4"

        print(f"Saving video to {output_path}...")
        self.save_image_or_video(
            self.rearrange(to_show, "b c t h w -> c t h (b w)"), output_path, fps=16
        )

        # Read video bytes
        with open(output_path, "rb") as f:
            video_bytes = f.read()

        print(
            f"✓ Video generated successfully! Size: {len(video_bytes) / 1024 / 1024:.2f} MB"
        )

        # Cleanup temp file
        if os.path.exists(output_path):
            os.unlink(output_path)

        return video_bytes


@app.function(
    image=image,
    secrets=secrets,
    cpu="2",
    memory="4GiB",
    timeout=30 * 60,
)
@modal.asgi_app()
def fastapi_app():
    from fastapi import Depends, FastAPI, HTTPException, status, File, UploadFile, Form
    from fastapi.responses import Response
    from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
    from typing import Optional
    import os

    web_app = FastAPI(
        title="TurboDiffusion Wan 2.2 I2V API (Persistent VRAM)",
        description="100-200x faster image-to-video generation with TurboDiffusion Wan 2.2 - Models stay loaded in VRAM!",
        version="1.0.0",
    )

    @web_app.post("/image-to-video")
    async def image_to_video(
        image: UploadFile = File(..., description="Input image (PNG/JPG)"),
        prompt: str = Form(..., description="Text prompt describing the video motion"),
        resolution: str = Form("720p", description="Output resolution: 480p or 720p"),
        num_frames: int = Form(
            81, description="Number of frames (81 = ~5 seconds at 16fps)"
        ),
        num_steps: int = Form(4, description="Sampling steps 1-4"),
        seed: Optional[int] = Form(None, description="Random seed"),
        attention_type: str = Form("sla", description="Attention type: sla or sagesla"),
        sla_topk: float = Form(0.1, description="Top-k ratio for SLA"),
        aspect_ratio: str = Form("16:9", description="Aspect ratio W:H"),
        sigma_max: float = Form(200.0, description="Initial sigma for rCM"),
        boundary: float = Form(
            0.9, description="Timestep boundary for model switching"
        ),
        use_ode: bool = Form(True, description="Use ODE sampling (sharper output)"),
        adaptive_resolution: bool = Form(
            True, description="Adapt to input image aspect ratio"
        ),
        token: Optional[HTTPAuthorizationCredentials] = Depends(
            HTTPBearer(auto_error=False)
        ),
    ):
        """
        Generate a video from an image + text prompt using TurboDiffusion Wan 2.2.
        Models are kept in VRAM - no cold boot after first call!

        The Wan 2.2 I2V model uses a dual noise architecture:
        - High noise model handles initial denoising
        - Low noise model handles final refinement
        - Transition at boundary timestep (default 0.9)
        """

        # Optional bearer token authentication
        if os.environ.get("BEARER_TOKEN"):
            if not token or token.credentials != os.environ["BEARER_TOKEN"]:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Invalid bearer token",
                    headers={"WWW-Authenticate": "Bearer"},
                )

        # Validate inputs
        if resolution not in ["480p", "720p"]:
            raise HTTPException(
                status_code=400, detail="resolution must be '480p' or '720p'"
            )

        if num_steps < 1 or num_steps > 4:
            raise HTTPException(
                status_code=400, detail="num_steps must be between 1 and 4"
            )

        if attention_type not in ["sla", "sagesla"]:
            raise HTTPException(
                status_code=400, detail="attention_type must be 'sla' or 'sagesla'"
            )

        if boundary < 0 or boundary > 1:
            raise HTTPException(
                status_code=400, detail="boundary must be between 0 and 1"
            )

        try:
            image_bytes = await image.read()

            model = TurboDiffusionWan22()
            video_bytes = model.image_to_video.remote(
                image_bytes=image_bytes,
                prompt=prompt[:1024],
                resolution=resolution,
                num_frames=num_frames,
                num_steps=num_steps,
                seed=seed,
                attention_type=attention_type,
                sla_topk=sla_topk,
                aspect_ratio=aspect_ratio,
                sigma_max=sigma_max,
                boundary=boundary,
                use_ode=use_ode,
                adaptive_resolution=adaptive_resolution,
            )

            return Response(
                content=video_bytes,
                media_type="video/mp4",
                headers={
                    "Content-Disposition": f"inline; filename=turbodiff_wan22_i2v_{seed or 'random'}.mp4",
                },
            )

        except Exception as e:
            raise HTTPException(
                status_code=500, detail=f"Error generating video: {str(e)}"
            )

    @web_app.get("/health")
    async def health_check():
        return {
            "status": "healthy",
            "message": "TurboDiffusion Wan 2.2 I2V server is running (PERSISTENT VRAM)",
        }

    @web_app.get("/")
    async def root():
        return {
            "message": "TurboDiffusion Wan 2.2 Image-to-Video API (Persistent VRAM)",
            "description": "100-200x faster I2V generation - Models stay loaded in VRAM!",
            "endpoints": {
                "image_to_video": "/image-to-video (POST with multipart/form-data)",
                "health": "/health",
                "docs": "/docs",
            },
            "model": "Wan2.2-I2V-A14B (720p)",
            "features": [
                "Dual noise model architecture",
                "SLA/SageSLA attention acceleration",
                "rCM timestep distillation",
                "1-4 step generation",
                "Adaptive resolution",
                "ODE sampling for sharper output",
                "PERSISTENT VRAM - No cold boot!",
            ],
        }

    return web_app


@app.local_entrypoint()
def main(
    image_path: str = "test_image.jpg",
    prompt: str = "A cat walks forward gracefully, its tail swaying",
):
    """Test the TurboDiffusion Wan 2.2 I2V model locally."""
    print(f"Generating video from image: {image_path}")
    print(f"Prompt: {prompt}")

    with open(image_path, "rb") as f:
        image_bytes = f.read()

    model = TurboDiffusionWan22()
    video_bytes = model.image_to_video.remote(
        image_bytes=image_bytes,
        prompt=prompt,
        resolution="720p",
        num_frames=81,
        num_steps=4,
    )

    output_path = "output_turbodiff_wan22_i2v.mp4"
    with open(output_path, "wb") as f:
        f.write(video_bytes)

    print(f"Video saved to: {output_path}")
