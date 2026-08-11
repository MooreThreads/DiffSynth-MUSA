"""
Training Module patches for local model paths and checkpoint export.

The issue: parse_path_or_model_id treats `/path/to/model:file_pattern` as remote
model ID even when the path exists, because os.path.exists() fails for glob patterns.

Additionally, parse_model_configs ignores the `path` attribute from the returned config.

Hybrid checkpoint wrappers also add `_checkpoint_wrapped_module` to names returned
by `named_parameters()`, while state-dict hooks remove it. Canonicalizing those names
keeps wrapped trainable parameters from being filtered out during checkpoint export.

This patch is device-agnostic (works for both CUDA and MUSA).
"""

import os
import glob as glob_module
from diffsynth.diffusion import training_module


def _patch_parse_path_or_model_id(original_func):
    """Patched version that handles local paths with glob patterns correctly."""
    def wrapper(self, model_id_with_origin_path, default_value=None):
        if model_id_with_origin_path is None:
            return default_value

        if ":" in model_id_with_origin_path:
            split_id = model_id_with_origin_path.rfind(":")
            potential_path = model_id_with_origin_path[:split_id]
            file_pattern = model_id_with_origin_path[split_id + 1:]

            if os.path.exists(potential_path) and os.path.isdir(potential_path):
                from diffsynth.core.loader.config import ModelConfig
                matched_files = glob_module.glob(os.path.join(potential_path, file_pattern))
                if matched_files:
                    return ModelConfig(path=matched_files if len(matched_files) > 1 else matched_files[0])

        # Fall back to original function for remote model IDs
        return original_func(self, model_id_with_origin_path, default_value)
    return wrapper


def _patch_parse_model_configs(original_func):
    """Patched version that properly handles ModelConfig with path attribute."""
    def wrapper(self, model_paths, model_id_with_origin_paths, fp8_models=None, offload_models=None, device="cpu"):
        from diffsynth.core.loader.config import ModelConfig
        import json

        fp8_models_list = [] if fp8_models is None else fp8_models.split(",")
        offload_models_list = [] if offload_models is None else offload_models.split(",")
        model_configs = []

        if model_paths is not None:
            for path in json.loads(model_paths):
                vram_config = self.parse_vram_config(
                    fp8=path in fp8_models_list,
                    offload=path in offload_models_list,
                    device=device
                )
                model_configs.append(ModelConfig(path=path, **vram_config))

        if model_id_with_origin_paths is not None:
            for model_id_with_origin_path in model_id_with_origin_paths.split(","):
                vram_config = self.parse_vram_config(
                    fp8=model_id_with_origin_path in fp8_models_list,
                    offload=model_id_with_origin_path in offload_models_list,
                    device=device
                )
                config = self.parse_path_or_model_id(model_id_with_origin_path)

                if config.path is not None:
                    model_configs.append(ModelConfig(path=config.path, **vram_config))
                else:
                    model_configs.append(ModelConfig(
                        model_id=config.model_id,
                        origin_file_pattern=config.origin_file_pattern,
                        **vram_config
                    ))

        return model_configs
    return wrapper


def _patch_trainable_param_names(original_func):
    """Match checkpoint-wrapped parameter names to their state-dict keys."""
    def wrapper(self):
        trainable_param_names = original_func(self)
        return {
            name.replace("_checkpoint_wrapped_module.", "")
            for name in trainable_param_names
        }
    return wrapper


def apply_training_module():

    original_parse_path = training_module.DiffusionTrainingModule.parse_path_or_model_id
    training_module.DiffusionTrainingModule.parse_path_or_model_id = _patch_parse_path_or_model_id(original_parse_path)

    original_parse_configs = training_module.DiffusionTrainingModule.parse_model_configs
    training_module.DiffusionTrainingModule.parse_model_configs = _patch_parse_model_configs(original_parse_configs)

    original_trainable_param_names = training_module.DiffusionTrainingModule.trainable_param_names
    training_module.DiffusionTrainingModule.trainable_param_names = _patch_trainable_param_names(original_trainable_param_names)


apply_training_module()
