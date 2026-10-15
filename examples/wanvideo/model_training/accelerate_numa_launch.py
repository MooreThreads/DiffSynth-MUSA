#!/usr/bin/env python
"""Launch Accelerate while forwarding torchrun's NUMA binding option."""

import importlib.util

from accelerate.commands.launch import launch_command, launch_command_parser


# Importing torch_musa applies its torchrun NUMA compatibility patch. Keep the
# wrapper usable on CUDA-only environments, where native torchrun is sufficient.
if importlib.util.find_spec("torch_musa") is not None:
    importlib.import_module("torch_musa")


def main() -> None:
    parser = launch_command_parser()
    parser.add_argument(
        "--numa_bind",
        "--numa-bind",
        dest="numa_binding",
        choices=("node", "socket", "exclusive", "core-complex"),
        default=None,
        help="Forward NUMA binding mode to torchrun.",
    )
    launch_command(parser.parse_args())


if __name__ == "__main__":
    main()
