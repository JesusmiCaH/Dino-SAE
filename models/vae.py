import torch
import torch.nn as nn
from models.dinov3.vision_transformer import DinoVisionTransformer, vit_base
from models.efficientvit.efficientvit.dc_ae import dc_ae_f16c1024_v2, Decoder

class CNNEmbedder(nn.Module):
    def __init__(self, in_chans=3, out_chans=768):
        super().__init__()
        # 4-stage CNN downsampling to 1/16 resolution (4 * stride 2)
        # Stage 1: /2
        self.stage1 = nn.Sequential(
            nn.Conv2d(in_chans, 96, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(96),
            nn.GELU()
        )
        # Stage 2: /4
        self.stage2 = nn.Sequential(
            nn.Conv2d(96, 192, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(192),
            nn.GELU()
        )
        # Stage 3: /8
        self.stage3 = nn.Sequential(
            nn.Conv2d(192, 384, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(384),
            nn.GELU()
        )
        # Stage 4: /16
        self.stage4 = nn.Sequential(
            nn.Conv2d(384, out_chans, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(out_chans),
            nn.GELU()
        )

    def forward(self, x):
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        # Output is (B, C, H/16, W/16). DINOv3 expects (B, H/16, W/16, C)
        return x.permute(0, 2, 3, 1)

class StudentDINO(nn.Module):
    def __init__(self, state_dict=None, **kwargs):
        super().__init__()
        # Initialize base DINOv3 (ViT-Base) with official checkpoint params
        self.backbone = vit_base(
            patch_size=16, 
            n_storage_tokens=4,       # Matches "storage_tokens"
            layerscale_init=1e-5,     # Matches "blocks.0.ls1.gamma"
            mask_k_bias=True,         # Matches "blocks.0.attn.qkv.bias_mask"
            ffn_bias=True,
            proj_bias=True,
            **kwargs
        )
        
        # Load weights into backbone if provided
        if state_dict:
            # Filter out patch_embed keys since we replace it
            backbone_dict = {k: v for k, v in state_dict.items() if "patch_embed" not in k}
            msg = self.backbone.load_state_dict(backbone_dict, strict=False)
            print(f"Loaded StudentDINO backbone from checkpoint. Missing keys: {msg.missing_keys}")
        else:
            # Fallback to random init (but correctly initialized)
            self.backbone.init_weights()
            print("Initialized StudentDINO backbone with random weights.")
        
        # Replace patch_embed with custom CNN
        self.backbone.patch_embed = CNNEmbedder(in_chans=3, out_chans=768)
        
        # Freeze backbone (blocks, norms, etc)
        for name, param in self.backbone.named_parameters():
            if "patch_embed" not in name:
                param.requires_grad = False
                
    def forward(self, x):
        B, C, H, W = x.shape
        h, w = H // 16, W // 16
        
        ret = self.backbone.forward_features(x)
        # x_norm_patchtokens is (B, N, 768)
        feats = ret["x_norm_patchtokens"]
        
        # Reshape to (B, h, w, D) -> (B, D, h, w)
        feats = feats.reshape(B, h, w, 768).permute(0, 3, 1, 2)
        return feats

class VAE(nn.Module):
    def __init__(self, teacher_path=None):
        super().__init__()
        
        # Load state dict if path provided
        state_dict = None
        if teacher_path:
            state_dict = torch.load(teacher_path, map_location='cpu')
            
        # Student (pass state_dict)
        self.student = StudentDINO(state_dict=state_dict)
        
        # Teacher
        self.teacher = vit_base(
            patch_size=16,
            n_storage_tokens=4,
            layerscale_init=1e-5,
            mask_k_bias=True,
            ffn_bias=True,
            proj_bias=True
        )
        if state_dict:
            self.teacher.load_state_dict(state_dict)
            
        # Freeze teacher
        for param in self.teacher.parameters():
            param.requires_grad = False
            
        # MLP: 768 -> 1024
        # "upgrades the dimension to 1024"
        self.mlp = nn.Sequential(
            nn.Conv2d(768, 1024, kernel_size=1),
            # nn.GELU(), # Optional, but typical for "MLP"
        )
        
        # Decoder
        dcae_cfg = dc_ae_f16c1024_v2("dc-ae-f16c1024-v2")
        self.decoder = Decoder(dcae_cfg.decoder)
        
    def forward(self, x):
        # Teacher forward (Frozen)
        with torch.no_grad():
            # Teacher expects standard 16x16 patches.
            t_ret = self.teacher.forward_features(x)
            t_feats = t_ret["x_norm_patchtokens"]
            # Teacher is 1/16 resolution. reshape.
            h_t, w_t = x.shape[2] // 16, x.shape[3] // 16
            t_feats = t_feats.reshape(x.shape[0], h_t, w_t, 768).permute(0, 3, 1, 2)
            
        # Student forward
        # Output 1/16 resolution (B, 768, H/16, W/16)
        s_feats = self.student(x)
        
        # Bottleneck MLP -> 1024
        latents = self.mlp(s_feats)
        
        # Decoder -> Reconstruction
        # Decoder outputs (B, 3, H, W)
        recon = self.decoder(latents)
        
        return s_feats, t_feats, recon
