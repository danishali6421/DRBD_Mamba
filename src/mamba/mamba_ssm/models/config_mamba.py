# from dataclasses import dataclass, field

# @dataclass
# class MambaConfig:
#     d_model: int = 64
#     d_intermediate: int = 0
#     n_layer: int = 64
#     vocab_size: int = 50277
    
#     # Proper default values
#     ssm_cfg: dict = field(default_factory=lambda: {
#         "hidden_size": 2560,
#         "state_size": 64,
#         "activation": "silu",
#         "dropout": 0.1,
#         "bidirectional": False,
#         "normalize": True
#     })
    
#     attn_layer_idx: list = field(default_factory=lambda: [0, 5, 10, 15])
    
#     attn_cfg: dict = field(default_factory=lambda: {
#         "num_heads": 8,
#         "dropout": 0.1,
#         "use_flash_attention": True,
#         "causal": True
#     })
    
#     rms_norm: bool = True
#     residual_in_fp32: bool = True
#     fused_add_norm: bool = True
#     pad_vocab_size_multiple: int = 8
#     tie_embeddings: bool = True







from dataclasses import dataclass, field


@dataclass
class MambaConfig:

    d_model: int = 512
    d_intermediate: int = 256
    n_layer: int = 16
    vocab_size: int = 50277
    ssm_cfg: dict = None
    attn_layer_idx: list = None
    attn_cfg: dict = None
    rms_norm: bool = True
    residual_in_fp32: bool = True
    fused_add_norm: bool = True
    pad_vocab_size_multiple: int = 8
    tie_embeddings: bool = True