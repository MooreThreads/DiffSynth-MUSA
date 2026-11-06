"""
RLinf model loader patch.

Registers model configs for the RLinf-Wan-LIBERO-Spatial fine-tuned model
(and the base Wan2.2-TI2V-5B used as a starting point for fine-tuning) in
the original diffsynth MODEL_CONFIGS so that ModelPool.auto_load_model() can
detect and load them by hash.

The rlinf WanModel differs from the base Wan2.2-TI2V-5B:
  - Added:   action_mlp1, action_mlp2  (not in base checkpoint)
  - Removed: text_embedding             (not in rlinf model)

Because the key sets differ, we monkey-patch WanModel.load_state_dict to use
strict=False — matching the original rlinf code in model_manager.py:114.
After loading, WanRLinfTrainingModule._reinit_action_mlp() reinitializes
action MLP weights with Xavier uniform.
"""

import torch
import torch.nn as nn
import diffsynth
from diffsynth.configs import MODEL_CONFIGS


RLINF_WAN22_TI2V_5B_CONFIG = {
    "model_hash": "bc4824aef7c3f23d3378cec6e2b1316c",
    "model_name": "wan_video_dit",
    "model_class": "diffsynth_musa.diffsynth.models.wan_video_dit_rlinf.WanModel",
    "extra_kwargs": {
        "has_image_input": False,
        "patch_size": [1, 2, 2],
        "in_dim": 48,
        "dim": 3072,
        "ffn_dim": 14336,
        "freq_dim": 256,
        "text_dim": 4096,
        "out_dim": 48,
        "num_heads": 24,
        "num_layers": 30,
        "eps": 1e-6,
        "seperated_timestep": True,
        "require_clip_embedding": False,
        "require_vae_embedding": False,
        "fuse_vae_embedding_in_latents": True,
        "TI2V2": True,
        "TI2V1": False,
        "TI2V3": False,
        "five_frame_condition": True,
        "one_frame_condition": False,
    },
}

# The original Wan2.2-TI2V-5B base model (3 safetensor shards).
# Hash is computed from all 3 shards combined (list path).
# This checkpoint lacks action_mlp weights and has text_embedding weights
# that the rlinf model doesn't expect — handled by strict=False in load_state_dict.
BASE_WAN22_TI2V_5B_CONFIG = {
    "model_hash": "1f5ab7703c6fc803fdded85ff040c316",
    "model_name": "wan_video_dit",
    "model_class": "diffsynth_musa.diffsynth.models.wan_video_dit_rlinf.WanModel",
    "extra_kwargs": {
        "has_image_input": False,
        "patch_size": [1, 2, 2],
        "in_dim": 48,
        "dim": 3072,
        "ffn_dim": 14336,
        "freq_dim": 256,
        "text_dim": 4096,
        "out_dim": 48,
        "num_heads": 24,
        "num_layers": 30,
        "eps": 1e-6,
        "seperated_timestep": True,
        "require_clip_embedding": False,
        "require_vae_embedding": False,
        "fuse_vae_embedding_in_latents": True,
        "TI2V2": True,
        "TI2V1": False,
        "TI2V3": False,
        "five_frame_condition": True,
        "one_frame_condition": False,
    },
}


def apply_model_loader_rlinf():
    """Register RLinf model configs and patch WanModel.load_state_dict."""
    # Monkey-patch WanModel.load_state_dict to use strict=False.
    # The rlinf WanModel has action_mlp1/action_mlp2 (missing from base
    # checkpoint) and no text_embedding (extra in base checkpoint).
    # strict=False allows both cases to load cleanly, matching the original
    # rlinf code in diffsynth-studio-rlinf model_manager.py:114.
    _orig_load_state_dict = diffsynth.models.wan_video_dit.WanModel.load_state_dict

    def _patched_load_state_dict(self, state_dict, strict=True, assign=False):
        result = _orig_load_state_dict(self, state_dict, strict=False, assign=assign)
        # strict=True bypassed above so that missing action_mlp keys (and extra
        # text_embedding keys) don't cause an error.  However, parameters not
        # present in the checkpoint remain on the meta device (placed there by
        # skip_model_initialization).  Materialise them now so that the
        # subsequent model.to() call doesn't raise
        # "Cannot copy out of meta tensor; no data!".
        for module in self.modules():
            for param_name, param in module._parameters.items():
                if param is not None and param.is_meta:
                    real_param = nn.Parameter(
                        torch.empty(param.shape, dtype=torch.float32),
                        requires_grad=param.requires_grad,
                    )
                    if real_param.dim() >= 2:
                        nn.init.xavier_uniform_(real_param)
                    else:
                        nn.init.zeros_(real_param)
                    module._parameters[param_name] = real_param
        return result

    diffsynth.models.wan_video_dit.WanModel.load_state_dict = _patched_load_state_dict
    print("[RLinf] Patched WanModel.load_state_dict to use strict=False")

    for config in [RLINF_WAN22_TI2V_5B_CONFIG, BASE_WAN22_TI2V_5B_CONFIG]:
        target_hash = config["model_hash"]
        # Remove any existing config with the same hash (e.g., the standard
        # diffsynth Wan2.2-TI2V-5B config which lacks RLinf extra_kwargs like
        # TI2V2=True).  If we merely skip, the model loads without action_mlp1/2.
        MODEL_CONFIGS[:] = [c for c in MODEL_CONFIGS if c.get("model_hash") != target_hash]
        MODEL_CONFIGS.append(config)
        print(f"[RLinf] Registered model config (replaced any existing): hash={target_hash}, "
              f"class={config['model_class']}")
