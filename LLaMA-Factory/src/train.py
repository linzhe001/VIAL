# Copyright 2025 the LlamaFactory team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os

from llamafactory.train.tuner import run_exp


def maybe_init_single_gpu_deepspeed_gloo():
    if os.environ.get("SINGLE_GPU_DEEPSPEED_GLOO") != "1":
        return

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29500")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("LOCAL_RANK", "0")

    import torch

    if torch.cuda.is_available():
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))

    import deepspeed
    from deepspeed import comm as dist

    if not dist.is_initialized():
        deepspeed.init_distributed(dist_backend="gloo", auto_mpi_discovery=False)


def main():
    maybe_init_single_gpu_deepspeed_gloo()
    run_exp()


def _mp_fn(index):
    # For xla_spawn (TPUs)
    maybe_init_single_gpu_deepspeed_gloo()
    run_exp()


if __name__ == "__main__":
    main()
