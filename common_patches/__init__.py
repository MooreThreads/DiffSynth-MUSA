# Common patches that are device-agnostic (work for both CUDA and MUSA)
from . import dataset_error_handling_patch
from . import training_patch
from . import preprocess_dtype_patch
from . import model_fn_wan_video
from . import shard_text_encoder_fsdp2
