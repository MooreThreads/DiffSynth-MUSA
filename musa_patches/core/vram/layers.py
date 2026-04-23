import torch
import diffsynth.core.vram.layers


@torch.compiler.disable()
def patched_lora_forward(self, x, out):
    if self.lora_merger is None:
        for lora_A, lora_B in zip(self.lora_A_weights, self.lora_B_weights):
            out = out + x @ lora_A.T.to(device=x.device, dtype=x.dtype) @ lora_B.T.to(device=x.device, dtype=x.dtype)
    else:
        lora_output = []
        for lora_A, lora_B in zip(self.lora_A_weights, self.lora_B_weights):
            lora_output.append(x @ lora_A.T @ lora_B.T)
        lora_output = torch.stack(lora_output)
        out = self.lora_merger(out, lora_output)
    return out


def apply_patches():
    diffsynth.core.vram.layers.AutoWrappedLinear.lora_forward = patched_lora_forward


apply_patches()
