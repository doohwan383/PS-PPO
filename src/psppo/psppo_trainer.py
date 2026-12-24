# Copyright 2020-2025 The HuggingFace Team. All rights reserved.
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
import textwrap
import warnings
import time
import math
from collections import defaultdict, deque
from collections.abc import Sized
from contextlib import nullcontext
from typing import Any, Callable, Optional, Union

import datasets
import torch
import torch.utils.data
import transformers
from accelerate.utils import broadcast_object_list, gather, gather_object, is_peft_model, set_seed
from datasets import Dataset, IterableDataset
from packaging import version
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.utils.data import DataLoader, Sampler
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    GenerationConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    Trainer,
    TrainerCallback,
    is_wandb_available,
)
from transformers.integrations.deepspeed import is_deepspeed_zero3_enabled
from transformers.trainer_utils import seed_worker
from transformers.utils import is_datasets_available, is_peft_available, is_rich_available

from trl.data_utils import apply_chat_template, is_conversational, maybe_apply_chat_template
from trl.extras.profiling import profiling_context, profiling_decorator
from trl.extras.vllm_client import VLLMClient
from trl.import_utils import is_liger_kernel_available, is_vllm_available
from trl.models import create_reference_model, prepare_deepspeed, prepare_fsdp, unwrap_model_for_generation
from trl.models.utils import _ForwardRedirection
from trl.trainer.callbacks import SyncRefModelCallback
from trl.trainer.grpo_config import GRPOConfig
from trl.trainer.utils import (
    disable_dropout_in_model,
    generate_model_card,
    get_comet_experiment_url,
    pad,
    print_prompt_completions_sample,
    selective_log_softmax,
)


if is_peft_available():
    from peft import PeftConfig, get_peft_model

if is_liger_kernel_available():
    from liger_kernel.chunked_loss import LigerFusedLinearGRPOLoss

if is_vllm_available():
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import GuidedDecodingParams

if is_wandb_available():
    import wandb

# What we call a reward function is a callable that takes a list of prompts and completions and returns a list of
# rewards. When it's a string, it's a model ID, so it's loaded as a pretrained model.
RewardFunc = Union[str, PreTrainedModel, Callable[[list, list], list[float]]]


class RepeatSampler(Sampler):
    """
    Sampler that repeats the indices of a dataset in a structured manner.

    Args:
        data_source (`Sized`):
            Dataset to sample from.
        mini_repeat_count (`int`):
            Number of times to repeat each index per batch.
        batch_size (`int`, *optional*, defaults to `1`):
            Number of unique indices per batch.
        repeat_count (`int`, *optional*, defaults to `1`):
            Number of times to repeat the full sampling process.
        shuffle (`bool`, *optional*, defaults to `True`):
            Whether to shuffle the dataset.
        seed (`int` or `None`, *optional*, defaults to `None`):
            Random seed for reproducibility (only affects this sampler).

    Example:
    ```python
    >>> sampler = RepeatRandomSampler(["a", "b", "c", "d", "e", "f", "g"], mini_repeat_count=2, batch_size=3, repeat_count=4)
    >>> list(sampler)
    [4, 4, 3, 3, 0, 0,
     4, 4, 3, 3, 0, 0,
     4, 4, 3, 3, 0, 0,
     4, 4, 3, 3, 0, 0,

     1, 1, 2, 2, 6, 6,
     1, 1, 2, 2, 6, 6,
     1, 1, 2, 2, 6, 6,
     1, 1, 2, 2, 6, 6]
    ```

    ```txt
    mini_repeat_count = 3
          -   -   -
         [0,  0,  0,  1,  1,  1,  2,  2,  2,  3,  3,  3,      |
          4,  4,  4,  5,  5,  5,  6,  6,  6,  7,  7,  7,      |
          8,  8,  8,  9,  9,  9, 10, 10, 10, 11, 11, 11,      |
                                                                repeat_count = 2
          0,  0,  0,  1,  1,  1,  2,  2,  2,  3,  3,  3,      |
          4,  4,  4,  5,  5,  5,  6,  6,  6,  7,  7,  7,      |
          8,  8,  8,  9,  9,  9, 10, 10, 10, 11, 11, 11, ...] |
          ---------   ---------   ---------   ---------
           ---------   ---------   ---------   ---------
            ---------   ---------   ---------   ---------
                         batch_size = 12
    ```
    """

    def __init__(
        self,
        data_source: Sized,
        mini_repeat_count: int,
        batch_size: int = 1,
        repeat_count: int = 1,
        shuffle: bool = True,
        seed: Optional[int] = None,
    ):
        self.data_source = data_source
        self.mini_repeat_count = mini_repeat_count
        self.batch_size = batch_size
        self.repeat_count = repeat_count
        self.num_samples = len(data_source)
        self.shuffle = shuffle
        self.seed = seed

        if shuffle:
            self.generator = torch.Generator()  # Create a local random generator
            if seed is not None:
                self.generator.manual_seed(seed)

    def __iter__(self):
        if self.shuffle:
            # E.g., [2, 4, 3, 1, 0, 6, 5] (num_samples = 7)
            indexes = torch.randperm(self.num_samples, generator=self.generator).tolist()
        else:
            indexes = list(range(self.num_samples))

        #    [2, 4, 3, 1, 0, 6, 5]
        # -> [[2, 4, 3], [1, 0, 6], [5]]  (batch_size = 3)
        indexes = [indexes[i : i + self.batch_size] for i in range(0, len(indexes), self.batch_size)]

        #    [[2, 4, 3], [1, 0, 6], [5]]
        # -> [[2, 4, 3], [1, 0, 6]]
        indexes = [chunk for chunk in indexes if len(chunk) == self.batch_size]

        for chunk in indexes:
            for _ in range(self.repeat_count):
                for index in chunk:
                    for _ in range(self.mini_repeat_count):
                        yield index

    def __len__(self) -> int:
        return self.num_samples * self.mini_repeat_count * self.repeat_count


# torch.nanstd doesn't exist, so we define it here
def nanstd(tensor: torch.Tensor) -> torch.Tensor:
    """
    Compute the standard deviation of a tensor, ignoring NaNs. This function only supports 1D tensors.

    Args:
        tensor (`torch.Tensor`):
            Input tensor of shape `(N,)`.

    Returns:
        `torch.Tensor`:
            Standard deviation of the tensor, ignoring NaNs.
    """
    variance = torch.nanmean((tensor - torch.nanmean(tensor, keepdim=True)) ** 2)  # Compute variance ignoring NaNs
    count = torch.sum(~torch.isnan(tensor))  # Count of non-NaN values
    variance *= count / (count - 1)  # Bessel's correction
    return torch.sqrt(variance)


def split_tensor_dict(
    tensor_dict: dict[str, Optional[torch.Tensor]], num_chunks: int
) -> list[dict[str, Optional[torch.Tensor]]]:
    """
    Splits a dictionary of tensors along the first dimension into `num_chunks` equal parts.

    Example:
        >>> x = torch.arange(12).reshape(6, 2)
        >>> y = torch.arange(6).reshape(6, 1)
        >>> tensor_dict = {"x": x, "y": y}
        >>> split_tensor_dict(tensor_dict, 3)
        [
            {"x": tensor([[0, 1], [2, 3]]), "y": tensor([[0], [1]])},
            {"x": tensor([[4, 5], [6, 7]]), "y": tensor([[2], [3]])},
            {"x": tensor([[ 8,  9], [10, 11]]), "y": tensor([[4], [5]])}
        ]
    """
    # Find a batched tensor to infer the split dimension from.
    # Some entries (e.g. num_items_in_batch for DAPO) can be scalars and should be carried through unchanged.
    first_tensor = next(tensor for tensor in tensor_dict.values() if isinstance(tensor, torch.Tensor))
    chunk_size = first_tensor.shape[0] // num_chunks
    return [
        {
            key: (
                tensor[i * chunk_size : (i + 1) * chunk_size]
                if isinstance(tensor, torch.Tensor)
                else tensor
            )
            for key, tensor in tensor_dict.items()
        }
        for i in range(num_chunks)
    ]


def shuffle_tensor_dict(tensor_dict: dict[str, Optional[torch.Tensor]]) -> dict[str, Optional[torch.Tensor]]:
    """
    Shuffles a dictionary of tensors along the first dimension in unison.

    Example:
        >>> x = torch.arange(6).reshape(3, 2)
        >>> y = torch.arange(3).reshape(3, 1)
        >>> tensor_dict = {"x": x, "y": y}
        >>> shuffle_tensor_dict(tensor_dict)
        {'x': tensor([[2, 3],
                      [0, 1],
                      [4, 5]]),
         'y': tensor([[1],
                      [0],
                      [2]])}
    """
    # Find a batched tensor to infer the permutation size from.
    # Some entries (e.g. num_items_in_batch for DAPO) can be scalars and should be carried through unchanged.
    first_tensor = next(tensor for tensor in tensor_dict.values() if isinstance(tensor, torch.Tensor))
    batch_size = first_tensor.shape[0]
    permutation = torch.randperm(batch_size)
    out: dict[str, Optional[torch.Tensor]] = {}
    for key, tensor in tensor_dict.items():
        if isinstance(tensor, torch.Tensor):
            out[key] = tensor[permutation]
        else:
            out[key] = tensor
    return out


def nanmin(tensor: torch.Tensor) -> torch.Tensor:
    """
    Compute the minimum value of a tensor, ignoring NaNs. This function only supports 1D tensors.

    Args:
        tensor (`torch.Tensor`): Input tensor of shape `(N,)`.

    Returns:
        `torch.Tensor`: Minimum value of the tensor, ignoring NaNs. Returns NaN if all values are NaN.
    """
    if torch.isnan(tensor).all():
        return torch.tensor(float("nan"), dtype=tensor.dtype, device=tensor.device)
    return torch.min(tensor[~torch.isnan(tensor)])


def nanmax(tensor: torch.Tensor) -> torch.Tensor:
    """
    Compute the maximum value of a tensor, ignoring NaNs. This function only supports 1D tensors.

    Args:
        tensor (`torch.Tensor`): Input tensor of shape `(N,)`.

    Returns:
        `torch.Tensor`: Maximum value of the tensor, ignoring NaNs. Returns NaN if all values are NaN.
    """
    if torch.isnan(tensor).all():
        return torch.tensor(float("nan"), dtype=tensor.dtype, device=tensor.device)
    return torch.max(tensor[~torch.isnan(tensor)])


class GRPOTrainer(Trainer):
    """
    Trainer for the Group Relative Policy Optimization (GRPO) method. This algorithm was initially proposed in the
    paper [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://huggingface.co/papers/2402.03300).

    Example:

    ```python
    from datasets import load_dataset
    from trl import GRPOTrainer

    dataset = load_dataset("trl-lib/tldr", split="train")

    def reward_func(completions, **kwargs):
        # Dummy reward function that rewards completions with more unique letters.
        return [float(len(set(completion))) for completion in completions]

    trainer = GRPOTrainer(
        model="Qwen/Qwen2-0.5B-Instruct",
        reward_funcs=reward_func,
        train_dataset=dataset,
    )

    trainer.train()
    ```

    Args:
        model (`Union[str, PreTrainedModel]`):
            Model to be trained. Can be either:

            - A string, being the *model id* of a pretrained model hosted inside a model repo on huggingface.co, or
              a path to a *directory* containing model weights saved using
              [`~transformers.PreTrainedModel.save_pretrained`], e.g., `'./my_model_directory/'`. The model is
              loaded using [`~transformers.AutoModelForCausalLM.from_pretrained`] with the keywork arguments
              in `args.model_init_kwargs`.
            - A [`~transformers.PreTrainedModel`] object. Only causal language models are supported.
        reward_funcs (`Union[RewardFunc, list[RewardFunc]]`):
            Reward functions to be used for computing the rewards. To compute the rewards, we call all the reward
            functions with the prompts and completions and sum the rewards. Can be either:

            - A single reward function, such as:
                - A string: The *model ID* of a pretrained model hosted inside a model repo on huggingface.co, or a
                path to a *directory* containing model weights saved using
                [`~transformers.PreTrainedModel.save_pretrained`], e.g., `'./my_model_directory/'`. The model is loaded
                using [`~transformers.AutoModelForSequenceClassification.from_pretrained`] with `num_labels=1` and the
                keyword arguments in `args.model_init_kwargs`.
                - A [`~transformers.PreTrainedModel`] object: Only sequence classification models are supported.
                - A custom reward function: The function is provided with the prompts and the generated completions,
                  plus any additional columns in the dataset. It should return a list of rewards. Custom reward
                  functions can also return None when the reward is not applicable to those samples. This is useful for
                  multi-task training where different reward functions apply to different types of samples. When a
                  reward function returns None for a sample, that reward function is excluded from the reward
                  calculation for that sample. For more details, see
                  [Using a custom reward function](#using-a-custom-reward-function).
            - A list of reward functions, where each item can independently be any of the above types. Mixing different
            types within the list (e.g., a string model ID and a custom reward function) is allowed.
        args ([`GRPOConfig`], *optional*, defaults to `None`):
            Configuration for this trainer. If `None`, a default configuration is used.
        train_dataset ([`~datasets.Dataset`] or [`~datasets.IterableDataset`]):
            Dataset to use for training. It must include a column `"prompt"`. Any additional columns in the dataset is
            ignored. The format of the samples can be either:

            - [Standard](dataset_formats#standard): Each sample contains plain text.
            - [Conversational](dataset_formats#conversational): Each sample contains structured messages (e.g., role
              and content).
        eval_dataset ([`~datasets.Dataset`], [`~datasets.IterableDataset`] or `dict[str, Union[Dataset, IterableDataset]]`):
            Dataset to use for evaluation. It must meet the same requirements as `train_dataset`.
        processing_class ([`~transformers.PreTrainedTokenizerBase`], *optional*, defaults to `None`):
            Processing class used to process the data. The padding side must be set to "left". If `None`, the
            processing class is loaded from the model's name with [`~transformers.AutoTokenizer.from_pretrained`]. A
            padding token, `processing_class.pad_token`, must be set. If the processing class has not set a padding
            token, `processing_class.eos_token` will be used as the default.
        reward_processing_classes (`Union[PreTrainedTokenizerBase, list[PreTrainedTokenizerBase]]`, *optional*, defaults to `None`):
            Processing classes corresponding to the reward functions specified in `reward_funcs`. Can be either:

            - A single processing class: Used when `reward_funcs` contains only one reward function.
            - A list of processing classes: Must match the order and length of the reward functions in `reward_funcs`.
            If set to `None`, or if an element of the list corresponding to a [`~transformers.PreTrainedModel`] is
            `None`, the tokenizer for the model is automatically loaded using [`~transformers.AutoTokenizer.from_pretrained`].
            For elements in `reward_funcs` that are custom reward functions (not [`~transformers.PreTrainedModel`]),
            the corresponding entries in `reward_processing_classes` are ignored.
        callbacks (list of [`~transformers.TrainerCallback`], *optional*, defaults to `None`):
            List of callbacks to customize the training loop. Will add those to the list of default callbacks
            detailed in [here](https://huggingface.co/docs/transformers/main_classes/callback).

            If you want to remove one of the default callbacks used, use the [`~transformers.Trainer.remove_callback`]
            method.
        optimizers (`tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]`, *optional*, defaults to `(None, None)`):
            A tuple containing the optimizer and the scheduler to use. Will default to an instance of [`AdamW`] on your
            model and a scheduler given by [`get_linear_schedule_with_warmup`] controlled by `args`.
        peft_config ([`~peft.PeftConfig`], *optional*, defaults to `None`):
            PEFT configuration used to wrap the model. If `None`, the model is not wrapped.
    """

    _tag_names = ["trl", "grpo"]

    def __init__(
        self,
        method: str,
        tau: float,
        model: Union[str, PreTrainedModel],
        reward_funcs: Union[RewardFunc, list[RewardFunc]],
        args: Optional[GRPOConfig] = None,
        train_dataset: Optional[Union[Dataset, IterableDataset]] = None,
        eval_dataset: Optional[Union[Dataset, IterableDataset, dict[str, Union[Dataset, IterableDataset]]]] = None,
        processing_class: Optional[PreTrainedTokenizerBase] = None,
        reward_processing_classes: Optional[Union[PreTrainedTokenizerBase, list[PreTrainedTokenizerBase]]] = None,
        callbacks: Optional[list[TrainerCallback]] = None,
        optimizers: tuple[Optional[torch.optim.Optimizer], Optional[torch.optim.lr_scheduler.LambdaLR]] = (None, None),
        peft_config: Optional["PeftConfig"] = None,
    ):
        # Args
        if args is None:
            model_name = model if isinstance(model, str) else model.config._name_or_path
            model_name = model_name.split("/")[-1]
            args = GRPOConfig(f"{model_name}-GRPO")

        # Models
        # Trained model
        model_init_kwargs = args.model_init_kwargs or {}
        if isinstance(model, str):
            model_id = model
            torch_dtype = model_init_kwargs.get("torch_dtype")
            if isinstance(torch_dtype, torch.dtype) or torch_dtype == "auto" or torch_dtype is None:
                pass  # torch_dtype is already a torch.dtype or "auto" or None
            elif isinstance(torch_dtype, str):  # it's a str, but not "auto"
                torch_dtype = getattr(torch, torch_dtype)
                model_init_kwargs["torch_dtype"] = torch_dtype
            else:
                raise ValueError(
                    "Invalid `torch_dtype` passed to `GRPOConfig`. Expected either 'auto' or a string representing "
                    f"a `torch.dtype` (e.g., 'float32'), but got {torch_dtype}."
                )
            # Disable caching if gradient checkpointing is enabled (not supported)
            model_init_kwargs["use_cache"] = (
                False if args.gradient_checkpointing else model_init_kwargs.get("use_cache")
            )
            model = AutoModelForCausalLM.from_pretrained(model, **model_init_kwargs)
        else:
            model_id = model.config._name_or_path
            if args.model_init_kwargs is not None:
                raise ValueError(
                    "You passed `model_init_kwargs` to the `GRPOConfig`, but your model is already instantiated. "
                    "This argument can only be used when the `model` argument is a string."
                )

        if peft_config is not None:
            if not is_peft_available():
                raise ImportError("PEFT is required to use `peft_config`. Run `pip install peft`.")
            model = get_peft_model(model, peft_config)

        # Enable gradient checkpointing if requested
        if args.gradient_checkpointing:
            model = self._enable_gradient_checkpointing(model, args)

        # Processing class
        if processing_class is None:
            processing_class = AutoTokenizer.from_pretrained(model.config._name_or_path, padding_side="left")
        if processing_class.pad_token is None:
            processing_class.pad_token = processing_class.eos_token

        # Reward functions
        if not isinstance(reward_funcs, list):
            reward_funcs = [reward_funcs]
        self.reward_func_names = []
        for i, reward_func in enumerate(reward_funcs):
            if isinstance(reward_func, str):
                reward_funcs[i] = AutoModelForSequenceClassification.from_pretrained(
                    reward_func, num_labels=1, **model_init_kwargs
                )
            if isinstance(reward_funcs[i], nn.Module):  # Use Module over PretrainedModel for compat w/ compiled models
                self.reward_func_names.append(reward_funcs[i].config._name_or_path.split("/")[-1])
            else:
                self.reward_func_names.append(reward_funcs[i].__name__)
        self.reward_funcs = reward_funcs

        # Reward weights
        if args.reward_weights is not None:
            if len(args.reward_weights) != len(reward_funcs):
                raise ValueError(
                    f"Number of reward weights ({len(args.reward_weights)}) must match number of reward "
                    f"functions ({len(reward_funcs)})"
                )
            self.reward_weights = torch.tensor(args.reward_weights, dtype=torch.float32)
        else:
            self.reward_weights = torch.ones(len(reward_funcs), dtype=torch.float32)

        # Reward processing class
        if reward_processing_classes is None:
            reward_processing_classes = [None] * len(reward_funcs)
        elif not isinstance(reward_processing_classes, list):
            reward_processing_classes = [reward_processing_classes]
        else:
            if len(reward_processing_classes) != len(reward_funcs):
                raise ValueError("The number of reward processing classes must match the number of reward functions.")

        for i, (reward_processing_class, reward_func) in enumerate(zip(reward_processing_classes, reward_funcs)):
            if isinstance(reward_func, PreTrainedModel):
                if reward_processing_class is None:
                    reward_processing_class = AutoTokenizer.from_pretrained(reward_func.config._name_or_path)
                if reward_processing_class.pad_token_id is None:
                    reward_processing_class.pad_token = reward_processing_class.eos_token
                # The reward model computes the reward for the latest non-padded token in the input sequence.
                # So it's important to set the pad token ID to the padding token ID of the processing class.
                reward_func.config.pad_token_id = reward_processing_class.pad_token_id
                reward_processing_classes[i] = reward_processing_class
        self.reward_processing_classes = reward_processing_classes

        # Data collator
        def data_collator(features):  # No data collation is needed in GRPO
            return features
        
        # Method designation
        self.method = method
        self.tau = tau

        # Training arguments
        self.max_prompt_length = args.max_prompt_length
        self.max_completion_length = args.max_completion_length  # = |o_i| in the GRPO paper
        self.num_generations = args.num_generations  # = G in the GRPO paper
        self.temperature = args.temperature
        self.top_p = args.top_p
        self.top_k = args.top_k
        self.min_p = args.min_p
        self.repetition_penalty = args.repetition_penalty
        self.use_vllm = args.use_vllm
        self.vllm_mode = args.vllm_mode
        self.vllm_gpu_memory_utilization = args.vllm_gpu_memory_utilization  # only applies to colocation mode
        self.vllm_tensor_parallel_size = args.vllm_tensor_parallel_size  # only applies to colocation mode
        self.use_liger_loss = args.use_liger_loss
        self.loss_type = args.loss_type
        self.scale_rewards = args.scale_rewards
        self.mask_truncated_completions = args.mask_truncated_completions

        # Datasets
        self.shuffle_dataset = args.shuffle_dataset

        if (
            isinstance(train_dataset, IterableDataset)
            or isinstance(eval_dataset, IterableDataset)
            or (
                isinstance(eval_dataset, dict) and any(isinstance(ds, IterableDataset) for ds in eval_dataset.values())
            )
        ):
            # See https://github.com/huggingface/trl/issues/3213
            raise NotImplementedError(
                "Iterable datasets are not yet supported in GRPOTrainer. Please use a standard dataset instead."
            )

        # Multi-step
        self.num_iterations = args.num_iterations  # = 𝜇 in the GRPO paper
        self.epsilon_low = args.epsilon
        self.epsilon_high = args.epsilon_high if args.epsilon_high is not None else args.epsilon
        # Tracks the number of iterations (forward + backward passes), including those within a grad accum cycle
        self._step = 0
        # Buffer the batch to reuse generated outputs across multiple updates. For more details, see
        # `_get_train_sampler` and `_prepare_inputs`.
        self._buffered_inputs = None

        # The trainer estimates the number of FLOPs (floating-point operations) using the number of elements in the
        # input tensor associated with the key "input_ids". However, in GRPO, the sampled data does not include the
        # "input_ids" key. Instead, the available keys is "prompt". As a result, the trainer issues the warning:
        # "Could not estimate the number of tokens of the input, floating-point operations will not be computed." To
        # suppress this warning, we set the "estimate_tokens" key in the model's "warnings_issued" dictionary to True.
        # This acts as a flag to indicate that the warning has already been issued.
        model.warnings_issued["estimate_tokens"] = True

        super().__init__(
            model=model,
            args=args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            callbacks=callbacks,
            optimizers=optimizers,
        )

        # Reference model
        self.beta = args.beta
        if self.beta == 0.0:
            # If beta is 0.0, the reference model is not needed
            self.ref_model = None
        elif is_deepspeed_zero3_enabled() or self.is_fsdp_enabled:
            self.ref_model = AutoModelForCausalLM.from_pretrained(model_id, **model_init_kwargs)
        elif is_peft_model(model):
            # If PEFT is used, the reference model is not needed since the adapter can be disabled
            # to revert to the initial model.
            self.ref_model = None
        else:
            # If PEFT configuration is not provided, create a reference model based on the initial model.
            self.ref_model = create_reference_model(model)

        # Disable dropout in the models
        if args.disable_dropout:
            disable_dropout_in_model(model)
            if self.ref_model is not None:
                disable_dropout_in_model(self.ref_model)

        # Liger loss
        if self.use_liger_loss:
            if not is_liger_kernel_available():
                raise ImportError(
                    "Liger is required to use `liger_loss` as the GRPO loss. Run `pip install liger-kernel`."
                )
            # redirect the model.module forward to the model forward to ensure pre-forward hooks are called
            self._forward_redirection = _ForwardRedirection()

            self.liger_grpo_loss = LigerFusedLinearGRPOLoss(
                beta=self.beta,
                epsilon_low=self.epsilon_low,
                epsilon_high=self.epsilon_high,
                temperature=self.temperature,
                use_ref_model=self.beta != 0.0,
                loss_type=self.loss_type,
                max_completion_length=self.max_completion_length,
            )

        # Initialize the metrics
        self._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}
        self._total_train_tokens = 0

        # Cumulative accounting for compute-efficiency analysis
        # (kept as Python floats; updated with all-process totals each step).
        self._cum_grad_tokens = 0.0
        self._cum_compute_tokens = 0.0
        self._cum_compute_seq_tokens = 0.0
        self._cum_prepare_inputs_sec = 0.0
        self._cum_train_step_sec = 0.0
        self._cum_train_step_total_sec = 0.0
        self.log_completions = args.log_completions
        self.wandb_log_unique_prompts = args.wandb_log_unique_prompts
        self.num_completions_to_print = args.num_completions_to_print
        # maxlen is set to the total number of forward passes per step. This value of `maxlen` ensures we log only the
        # final optimization step.
        maxlen = self.accelerator.num_processes * args.per_device_train_batch_size * args.steps_per_generation
        self._textual_logs = {
            "prompt": deque(maxlen=maxlen),
            "completion": deque(maxlen=maxlen),
            "rewards": defaultdict(lambda: deque(maxlen=maxlen)),
            "advantages": deque(maxlen=maxlen),
        }

        # Ensure each process receives a unique seed to prevent duplicate completions when generating with
        # transformers if num_generations exceeds per_device_train_batch_size. We could skip it if we use vLLM, but
        # it's safer to set it in all cases.
        set_seed(args.seed, device_specific=True)

        if self.use_vllm:
            if not is_vllm_available():
                raise ImportError(
                    "vLLM is not available and `use_vllm` is set to True. Please install vLLM with "
                    "`pip install vllm` to use it."
                )

            if self.vllm_mode == "server" and self.accelerator.is_main_process:
                if args.vllm_server_base_url is not None:
                    base_url = args.vllm_server_base_url
                else:
                    base_url = f"http://{args.vllm_server_host}:{args.vllm_server_port}"
                self.vllm_client = VLLMClient(base_url=base_url, connection_timeout=args.vllm_server_timeout)
                self.vllm_client.init_communicator()

            elif self.vllm_mode == "colocate":
                # Make sure vllm_tensor_parallel_size group size evenly divides the world size - each group should have
                # the same number of ranks
                if not self.accelerator.num_processes % self.vllm_tensor_parallel_size == 0:
                    raise ValueError(
                        f"vllm_tensor_parallel_size ({self.vllm_tensor_parallel_size}) must divide world size "
                        f"({self.accelerator.num_processes}) evenly."
                    )

                if self.vllm_tensor_parallel_size > 1:
                    # Create subgroups of ranks for TP, each group with `vllm_tensor_parallel_size` ranks.
                    # For example, if world_size=8 and vllm_tensor_parallel_size=2 → groups: [0,1], [2,3], [4,5], [6,7]
                    self.tp_group, _ = torch.distributed.new_subgroups_by_enumeration(
                        [
                            list(range(i * self.vllm_tensor_parallel_size, (i + 1) * self.vllm_tensor_parallel_size))
                            for i in range(self.accelerator.num_processes // self.vllm_tensor_parallel_size)
                        ]
                    )

                # Ensure RANK and related env vars are set for vLLM's external_launcher backend
                if "RANK" not in os.environ:
                    os.environ["RANK"] = str(self.accelerator.process_index)
                if "WORLD_SIZE" not in os.environ:
                    os.environ["WORLD_SIZE"] = str(self.accelerator.num_processes)
                if "LOCAL_RANK" not in os.environ:
                    os.environ["LOCAL_RANK"] = str(self.accelerator.local_process_index)
                if "MASTER_ADDR" not in os.environ:
                    os.environ["MASTER_ADDR"] = "127.0.0.1"
                if "MASTER_PORT" not in os.environ:
                    os.environ["MASTER_PORT"] = "29500"

                self.llm = LLM(
                    model=model.name_or_path,
                    tensor_parallel_size=args.vllm_tensor_parallel_size,
                    gpu_memory_utilization=self.vllm_gpu_memory_utilization,
                    max_num_seqs=self.args.per_device_train_batch_size
                    * self.vllm_tensor_parallel_size
                    * self.args.gradient_accumulation_steps,
                    max_model_len=self.max_prompt_length + self.max_completion_length,
                    distributed_executor_backend="external_launcher",
                    # Feed identical seed for tp groups to ensure sampling results are the same across workers
                    seed=self.accelerator.process_index // self.vllm_tensor_parallel_size,
                )

            # vLLM specific sampling arguments
            self.guided_decoding_regex = args.vllm_guided_decoding_regex

            self._last_loaded_step = -1  # tag to avoid useless loading during grad accumulation

            # When using vLLM, the main process is responsible for loading the model weights. This can cause process
            # desynchronization and seems to lead to DeepSpeed hanging during initialization. To prevent this, we
            # synchronize all processes after vLLM has been fully initialized.
            self.accelerator.wait_for_everyone()
        else:
            self.generation_config = GenerationConfig(
                max_new_tokens=self.max_completion_length,
                do_sample=True,
                pad_token_id=processing_class.pad_token_id,
                bos_token_id=processing_class.bos_token_id,
                eos_token_id=processing_class.eos_token_id,
                temperature=self.temperature,
                top_p=self.top_p,
                top_k=self.top_k,
                min_p=self.min_p,
                repetition_penalty=self.repetition_penalty,
                cache_implementation=args.cache_implementation,
            )

        # Gradient accumulation requires scaled loss. Normally, loss scaling in the parent class depends on whether the
        # model accepts loss-related kwargs. Since we compute our own loss, this check is irrelevant. We set
        # self.model_accepts_loss_kwargs to False to enable scaling.
        self.model_accepts_loss_kwargs = False

        # Add tags to the model
        self.model.add_model_tags(self._tag_names)

        if self.ref_model is not None:
            if self.is_deepspeed_enabled:
                self.ref_model = prepare_deepspeed(self.ref_model, self.accelerator)
            elif self.is_fsdp_enabled:
                self.ref_model = prepare_fsdp(self.ref_model, self.accelerator)
            else:
                self.ref_model = self.accelerator.prepare_model(self.ref_model, evaluation_mode=True)

        if args.sync_ref_model:
            self.add_callback(SyncRefModelCallback(ref_model=self.ref_model, accelerator=self.accelerator))

        for i, reward_func in enumerate(self.reward_funcs):
            if isinstance(reward_func, PreTrainedModel):
                if self.is_deepspeed_enabled:
                    self.reward_funcs[i] = prepare_deepspeed(reward_func, self.accelerator)
                else:
                    # set device placement to True to make `prepare_model` move `reward_func` to device when using fsdp
                    self.reward_funcs[i] = self.accelerator.prepare_model(
                        reward_func, evaluation_mode=True, device_placement=True
                    )

    def _set_signature_columns_if_needed(self):
        # If `self.args.remove_unused_columns` is True, non-signature columns are removed.
        # By default, this method sets `self._signature_columns` to the model's expected inputs.
        # In GRPOTrainer, we preprocess data, so using the model's signature columns doesn't work.
        # Instead, we set them to the columns expected by the `training_step` method, hence the override.
        if self._signature_columns is None:
            self._signature_columns = ["prompt"]

    # This method overrides `Trainer.get_train_dataloader` to support our custom batching strategy.
    # Instead of returning a standard per-step batch (i.e., `per_device_batch_size), our dataloader loads an
    # *generation* batch (i.e., `per_device_batch_size × steps_per_generation`). This allows us to generate completions
    # once every steps_per_generation step—rather than once per accumulation step—which is significantly more
    # efficient. The only change from the original implementation is multiplying the batch size by
    # `steps_per_generation`. Thus, `_prepare_inputs` is called with this *generation* batch, and it handles the
    # splitting internally.
    # Maintenance note: This method is a copy-paste of the original `Trainer.get_train_dataloader` with only one line
    # modification. As a result, some parts of the method aren't relevant to GRPO, but we keep them to stay one line
    # apart from the super method, ensuring easier maintenance in the future.
    def get_train_dataloader(self):
        if self.train_dataset is None:
            raise ValueError("Trainer: training requires a train_dataset.")

        train_dataset = self.train_dataset
        data_collator = self.data_collator
        if is_datasets_available() and isinstance(train_dataset, datasets.Dataset):
            train_dataset = self._remove_unused_columns(train_dataset, description="training")
        else:
            data_collator = self._get_collator_with_removed_columns(data_collator, description="training")

        dataloader_params = {
            "batch_size": self._train_batch_size * self.args.steps_per_generation,  # < this is the change
            "collate_fn": data_collator,
            "num_workers": self.args.dataloader_num_workers,
            "pin_memory": self.args.dataloader_pin_memory,
            "persistent_workers": self.args.dataloader_persistent_workers,
        }

        if not isinstance(train_dataset, torch.utils.data.IterableDataset):
            dataloader_params["sampler"] = self._get_train_sampler()
            dataloader_params["drop_last"] = self.args.dataloader_drop_last
            dataloader_params["worker_init_fn"] = seed_worker
            dataloader_params["prefetch_factor"] = self.args.dataloader_prefetch_factor

        return self.accelerator.prepare(DataLoader(train_dataset, **dataloader_params))

    def _get_train_sampler(self, dataset: Optional[Dataset] = None) -> Sampler:
        # Returns a sampler that
        # 1. ensures each prompt is repeated across multiple processes. This guarantees that identical prompts are
        #    distributed to different GPUs, allowing rewards to be computed and normalized correctly within each prompt
        #    group. Using the same seed across processes ensures consistent prompt assignment, preventing discrepancies
        #    in group formation.
        # 2. repeats the batch multiple times to allow reusing generations across multiple updates. Refer to
        #    _prepare_inputs to see how the generations are stored and reused.

        # In the following figure, the values are the prompt indices. The first row shows the first sampled batch, the
        # second row shows the second sampled batch, and so on.
        #
        #                                      |   GPU 0  |   GPU 1  |
        #
        #                 global_step   step    <-───>  num_generations=2
        #                                       <-───────> per_device_train_batch_size=3
        #  grad_accum    ▲  ▲  0          0     0   0   1   1   2   2   <- Generate for the first `steps_per_generation` (prompts 0 to 11); store the completions; use the first slice to compute the loss
        #     =2         ▼  |  0          1     3   3   4   4   5   5   <- Take the stored generations and use the second slice to compute the loss
        #                   |
        #                   |  1          2     6   6   7   7   8   8   <- Take the stored generations and use the third slice to compute the loss
        #  steps_per_gen=4  ▼  1          3     9   9  10  10  11  11   <- Take the stored generations and use the fourth slice to compute the loss
        #
        #                      2          4    12  12  13  13  14  14   <- Generate for the second `steps_per_generation` (prompts 12 to 23); store the completions; use the first slice to compute the loss
        #                      2          5    15  15  16  16  17  17   <- Take the stored generations and use the second slice to compute the loss
        #                                          ...
        if dataset is None:
            dataset = self.train_dataset
        return RepeatSampler(
            data_source=dataset,
            mini_repeat_count=self.num_generations,
            batch_size=self.args.generation_batch_size // self.num_generations,
            repeat_count=self.num_iterations * self.args.steps_per_generation,
            shuffle=self.shuffle_dataset,
            seed=self.args.seed,
        )

    def _get_eval_sampler(self, eval_dataset) -> Sampler:
        # See _get_train_sampler for an explanation of the sampler.
        return RepeatSampler(
            data_source=eval_dataset,
            mini_repeat_count=self.num_generations,
            seed=self.args.seed,
        )

    def _enable_gradient_checkpointing(self, model: PreTrainedModel, args: GRPOConfig) -> PreTrainedModel:
        """Enables gradient checkpointing for the model."""
        # Ensure use_cache is disabled
        model.config.use_cache = False

        # Enable gradient checkpointing on the base model for PEFT
        if is_peft_model(model):
            model.base_model.gradient_checkpointing_enable()
        # Enable gradient checkpointing for non-PEFT models
        else:
            model.gradient_checkpointing_enable()

        gradient_checkpointing_kwargs = args.gradient_checkpointing_kwargs or {}
        use_reentrant = (
            "use_reentrant" not in gradient_checkpointing_kwargs or gradient_checkpointing_kwargs["use_reentrant"]
        )

        if use_reentrant:
            model.enable_input_require_grads()

        return model

    @profiling_decorator
    def _get_last_hidden_state(self, unwrapped_model, input_ids, attention_mask, logits_to_keep=None):
        if is_peft_model(unwrapped_model):
            unwrapped_model = unwrapped_model.base_model.model
        last_hidden_state = unwrapped_model.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        last_hidden_state = last_hidden_state[:, :-1, :]  # (B, L-1, H)
        if logits_to_keep is not None:
            last_hidden_state = last_hidden_state[:, -logits_to_keep:, :]  # (B, logits_to_keep, H)
        return last_hidden_state

    # Get the per-token log probabilities for the completions for the model and the reference model
    @profiling_decorator
    def _get_per_token_logps(self, model, input_ids, attention_mask, logits_to_keep, batch_size=None) -> torch.Tensor:
        batch_size = batch_size or input_ids.size(0)  # Chunk inputs into smaller batches to reduce memory peak
        all_logps = []
        for i in range(0, input_ids.size(0), batch_size):
            input_ids_batch = input_ids[i : i + batch_size]
            attention_mask_batch = attention_mask[i : i + batch_size]

            # We add 1 to `logits_to_keep` because the last logits of the sequence is later excluded
            logits = model(
                input_ids=input_ids_batch, attention_mask=attention_mask_batch, logits_to_keep=logits_to_keep + 1
            ).logits
            logits = logits[:, :-1, :]  # (B, L-1, V), exclude the last logit: it corresponds to the next token pred
            input_ids_batch = input_ids_batch[:, -logits_to_keep:]
            # For transformers<=4.48, logits_to_keep argument isn't supported, so here we drop logits ourselves.
            # See https://github.com/huggingface/trl/issues/2770
            logits = logits[:, -logits_to_keep:]
            # Divide logits by sampling temperature.
            # See https://huggingface.co/blog/the_n_implementation_details_of_rlhf_with_ppo#policy-training-implementation-details
            logits = logits / self.temperature
            logps = selective_log_softmax(logits, input_ids_batch)  # compute logprobs for the input tokens
            all_logps.append(logps)
        return torch.cat(all_logps, dim=0)

    def _sync_fsdp_params_to_vllm(self, module: nn.Module, prefix: str = "", visited=None):
        """Memory-efficient post-order traversal of FSDP modules to extract full parameters and sync with vLLM."""
        if visited is None:
            visited = set()

        for child_name, child_module in module.named_children():
            child_prefix = f"{prefix}.{child_name}" if prefix else child_name
            self._sync_fsdp_params_to_vllm(
                child_module, prefix=child_prefix, visited=visited
            )  # recurse into the child

        if isinstance(module, FSDP):
            with FSDP.summon_full_params(module, recurse=False, writeback=False):
                for param_name, param in module.named_parameters():
                    full_name = f"{prefix}.{param_name}" if prefix else param_name
                    for extra in ("_fsdp_wrapped_module.", "_checkpoint_wrapped_module."):
                        full_name = full_name.replace(extra, "")

                    if full_name in visited:
                        continue  # skip FSDP subtrees already traversed
                    visited.add(full_name)

                    if self.vllm_mode == "server" and self.accelerator.is_main_process:
                        self.vllm_client.update_named_param(full_name, param.data)
                    elif self.vllm_mode == "colocate":
                        llm_model = self.llm.llm_engine.model_executor.driver_worker.model_runner.model
                        llm_model.load_weights([(full_name, param.data)])

    @profiling_decorator
    def _move_model_to_vllm(self):
        # For DeepSpeed ZeRO-3 and FSDP, we need to gather all parameters before operations
        deepspeed_plugin = self.accelerator.state.deepspeed_plugin
        zero_stage_3 = deepspeed_plugin is not None and deepspeed_plugin.zero_stage == 3
        if zero_stage_3:
            import deepspeed

            gather_if_zero3 = deepspeed.zero.GatheredParameters
        else:
            gather_if_zero3 = nullcontext

        if is_peft_model(self.model):
            # With PEFT and FSDP/DeepSpeed ZeRO Stage 3, we must gather the full model at once before merging, as
            # merging adapters in a sharded manner is not supported.
            # TODO: does this work with FSDP?
            with gather_if_zero3(list(self.model.parameters())):
                self.model.merge_adapter()

                # Update vLLM weights while parameters are gathered
                if self.is_fsdp_enabled:  # note if using FSDP, gather_if_zero3 is nullcontext
                    # Update vLLM weights while parameters are gathered
                    # For PEFT with FSDP we need to use the memory efficient post-order traversal
                    self._sync_fsdp_params_to_vllm(self.model)
                else:
                    # DeepSpeed ZeRO-3 with PEFT
                    for name, param in self.model.named_parameters():
                        # When using PEFT, we need to recover the original parameter name and discard some parameters
                        name = name.removeprefix("base_model.model.").replace(".base_layer", "")
                        if self.model.prefix in name:
                            continue
                        # When module to save, remove its prefix and discard the original module
                        if "original_module" in name:
                            continue
                        name = name.replace("modules_to_save.default.", "")

                        if self.vllm_mode == "server" and self.accelerator.is_main_process:
                            self.vllm_client.update_named_param(name, param.data)
                        elif self.vllm_mode == "colocate":
                            llm_model = self.llm.llm_engine.model_executor.driver_worker.model_runner.model
                            llm_model.load_weights([(name, param.data)])
                # Unmerge adapters while parameters are still gathered
                self.model.unmerge_adapter()
                # Parameters will automatically be repartitioned when exiting the context
        else:
            # For non-PEFT models, simply gather (if needed) and update each parameter individually.
            if self.is_fsdp_enabled:
                self._sync_fsdp_params_to_vllm(self.model)  # use memory-efficient post-order traversal for FSDP
            else:
                for name, param in self.model.named_parameters():
                    with gather_if_zero3([param]):
                        if self.vllm_mode == "server" and self.accelerator.is_main_process:
                            self.vllm_client.update_named_param(name, param.data)
                        elif self.vllm_mode == "colocate":
                            llm_model = self.llm.llm_engine.model_executor.driver_worker.model_runner.model
                            llm_model.load_weights([(name, param.data)])

        # Reset cache on vLLM
        if self.vllm_mode == "server" and self.accelerator.is_main_process:
            self.vllm_client.reset_prefix_cache()
        elif self.vllm_mode == "colocate":
            self.llm.reset_prefix_cache()

    @profiling_decorator
    def _prepare_inputs(
        self, generation_batch: dict[str, Union[torch.Tensor, Any]]
    ) -> dict[str, Union[torch.Tensor, Any]]:
        # Prepares inputs for model training/evaluation by managing completion generation and batch handling.
        # During training:
        #   - Receives the local generation batch (Per-GPU batch size × steps per generation)
        #     from the modified training dataloader instead of the standard local batch
        #   - Generates completions once for the entire generation batch and splits it into batches of size
        #     `per_device_train_batch_size`
        #   - Buffers these completions and returns the appropriate slice for the current accumulation step
        #   - Optimizes by regenerating completions only periodically (every steps_per_generation * num_iterations)
        # During evaluation:
        #   - The input is treated as a standard local batch (no accumulation, no multiple iterations)
        #   - Completions are generated for each batch without buffering or reuse
        # Returns a single local batch in both cases.

        mode = "train" if self.model.training else "eval"
        if mode == "train":
            generate_every = self.args.steps_per_generation * self.num_iterations
            if self._step % generate_every == 0 or self._buffered_inputs is None:
                # self._buffered_inputs=None can occur when resuming from a checkpoint
                generation_batch = self._generate_and_score_completions(generation_batch)
                generation_batch = shuffle_tensor_dict(generation_batch)
                self._buffered_inputs = split_tensor_dict(generation_batch, self.args.steps_per_generation)
            inputs = self._buffered_inputs[self._step % self.args.steps_per_generation]
            self._step += 1
        else:
            # In evaluation, there is neither batch grouping for generation, nor multiple iterations, hence
            # local generation batch == local eval batch
            inputs = self._generate_and_score_completions(generation_batch)
        return inputs

    def _generate_and_score_completions(
        self, inputs: list[dict[str, Union[torch.Tensor, Any]]]
    ) -> dict[str, Union[torch.Tensor, Any]]:
        device = self.accelerator.device
        mode = "train" if self.model.training else "eval"

        # Optional vLLM top-k logprobs (used by PSPPOTrainer for \u005chat U(t) without an extra forward pass)
        vllm_topk_ids = None
        vllm_topk_probs = None
        vllm_residual_probs = None

        prompts = [x["prompt"] for x in inputs]
        prompts_text = [maybe_apply_chat_template(example, self.processing_class)["prompt"] for example in inputs]
        prompt_inputs = self.processing_class(
            text=prompts_text, return_tensors="pt", padding=True, padding_side="left", add_special_tokens=False
        )
        prompt_inputs = super()._prepare_inputs(prompt_inputs)
        prompt_ids, prompt_mask = prompt_inputs["input_ids"], prompt_inputs["attention_mask"]

        if self.max_prompt_length is not None:
            prompt_ids = prompt_ids[:, -self.max_prompt_length :]
            prompt_mask = prompt_mask[:, -self.max_prompt_length :]

        # Generate completions using either vLLM or regular generation
        if self.use_vllm:
            # Request per-token top-k logprobs from vLLM when cutoff is enabled (saves an extra model forward).
            vllm_logprobs_k = None
            completion_logprobs = None
            try:
                cb = getattr(self.args, "cutoff_budget", None)
                if cb is not None and float(cb) > 0.0:
                    k = int(getattr(self.args, "uhat_topk", 0))
                    if k > 0:
                        vllm_logprobs_k = k
            except Exception:
                vllm_logprobs_k = None

            # First, update the vLLM weights if needed
            if self.state.global_step != self._last_loaded_step:
                self._move_model_to_vllm()
                self._last_loaded_step = self.state.global_step

            # Generate completions using vLLM: gather all prompts and use them in a single call in the main process
            if self.vllm_mode == "server":
                all_prompts_text = gather_object(prompts_text)
                if self.accelerator.is_main_process:
                    # Since 'prompts' contains 'num_generations' duplicates, we first take unique prompts, and generate
                    # num_generations outputs for each one. This is faster than generating outputs for each duplicate
                    # prompt individually.
                    ordered_set_of_prompts = all_prompts_text[:: self.num_generations]
                    with profiling_context(self, "vLLM.generate"):
                        completion_ids = self.vllm_client.generate(
                            prompts=ordered_set_of_prompts,
                            n=self.num_generations,
                            repetition_penalty=self.repetition_penalty,
                            temperature=self.temperature,
                            top_p=self.top_p,
                            top_k=-1 if self.top_k is None else self.top_k,
                            min_p=0.0 if self.min_p is None else self.min_p,
                            max_tokens=self.max_completion_length,
                            guided_decoding_regex=self.guided_decoding_regex,
                        )
                else:
                    completion_ids = [None] * len(all_prompts_text)
                # Broadcast the completions from the main process to all processes, ensuring each process receives its
                # corresponding slice.
                completion_ids = broadcast_object_list(completion_ids, from_process=0)
                process_slice = slice(
                    self.accelerator.process_index * len(prompts),
                    (self.accelerator.process_index + 1) * len(prompts),
                )
                completion_ids = completion_ids[process_slice]

            # Generate completions using colocated vLLM instances: each device holds vLLM copy and work on their own batch of prompts
            elif self.vllm_mode == "colocate":
                if self.guided_decoding_regex:
                    guided_decoding = GuidedDecodingParams(backend="outlines", regex=self.guided_decoding_regex)
                else:
                    guided_decoding = None
                sampling_kwargs = dict(
                    n=1,  # vLLM on each GPU generates only 1 in colocate mode
                    repetition_penalty=self.repetition_penalty,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    top_k=-1 if self.top_k is None else self.top_k,
                    min_p=0.0 if self.min_p is None else self.min_p,
                    max_tokens=self.max_completion_length,
                    guided_decoding=guided_decoding,
                )
                if vllm_logprobs_k is not None:
                    sampling_kwargs["logprobs"] = int(vllm_logprobs_k)
                try:
                    sampling_params = SamplingParams(**sampling_kwargs)
                except TypeError:
                    # Older vLLM versions may not support the `logprobs` kwarg.
                    sampling_kwargs.pop("logprobs", None)
                    vllm_logprobs_k = None
                    sampling_params = SamplingParams(**sampling_kwargs)

                if self.vllm_tensor_parallel_size > 1:
                    # Gather prompts from all ranks in the TP group and flatten.
                    # Each rank starts with its own prompts; after gathering, all ranks see the full group set.
                    orig_size = len(prompts_text)
                    gathered_prompts = [None for _ in range(self.vllm_tensor_parallel_size)]
                    torch.distributed.all_gather_object(gathered_prompts, prompts_text, group=self.tp_group)
                    all_prompts_text = [p for sublist in gathered_prompts for p in sublist]
                else:
                    all_prompts_text = prompts_text

                with profiling_context(self, "vLLM.generate"):
                    all_outputs = self.llm.generate(all_prompts_text, sampling_params=sampling_params, use_tqdm=False)

                completion_ids = [output.token_ids for outputs in all_outputs for output in outputs.outputs]

                if vllm_logprobs_k is not None:
                    # vLLM returns per-step top-k logprobs when requested via SamplingParams(logprobs=K).
                    completion_logprobs = [getattr(output, "logprobs", None) for outputs in all_outputs for output in outputs.outputs]

                if self.vllm_tensor_parallel_size > 1:
                    # Slice completions for this rank within its TP group.
                    # Each rank generates all outputs — we keep only our share.
                    local_rank_in_group = torch.distributed.get_rank(group=self.tp_group)
                    tp_slice = slice(local_rank_in_group * orig_size, (local_rank_in_group + 1) * orig_size)
                    completion_ids = completion_ids[tp_slice]
                    if completion_logprobs is not None:
                        completion_logprobs = completion_logprobs[tp_slice]

            # Pad the completions, and concatenate them with the prompts
            completion_ids = [torch.tensor(ids, device=device) for ids in completion_ids]
            completion_ids = pad(completion_ids, padding_value=self.processing_class.pad_token_id)
            # If vLLM logprobs are available, convert them to padded top-k tensors for later Uhat estimation.
            if completion_logprobs is not None and vllm_logprobs_k is not None:
                try:
                    need_residual = bool(getattr(self.args, "cutoff_use_other_bucket", False))
                    B_lp = len(completion_logprobs)
                    T_lp = int(completion_ids.shape[1])
                    K_lp = int(vllm_logprobs_k)

                    # Build on CPU to avoid per-step tiny GPU tensor overhead; move to device once.
                    topk_ids_cpu = torch.full((B_lp, T_lp, K_lp), -1, device="cpu", dtype=torch.long)
                    topk_probs_cpu = torch.zeros((B_lp, T_lp, K_lp), device="cpu", dtype=torch.float32)
                    residual_cpu = (torch.zeros((B_lp, T_lp), device="cpu", dtype=torch.float32) if need_residual else None)

                    for i_lp, step_list in enumerate(completion_logprobs):
                        if not step_list:
                            continue
                        L_lp = min(len(step_list), T_lp)
                        for t_lp in range(L_lp):
                            d = step_list[t_lp]
                            if not isinstance(d, dict) or not d:
                                continue
                            items = []
                            for tok, val in d.items():
                                try:
                                    lp = float(val.logprob) if hasattr(val, "logprob") else float(val)
                                    items.append((int(tok), lp))
                                except Exception:
                                    continue
                            if not items:
                                continue
                            items.sort(key=lambda x: x[1], reverse=True)
                            items = items[:K_lp]
                            ids = [tok for tok, _ in items]
                            probs = [math.exp(lp) for _, lp in items]
                            kk = len(ids)
                            topk_ids_cpu[i_lp, t_lp, :kk] = torch.as_tensor(ids, dtype=torch.long)
                            topk_probs_cpu[i_lp, t_lp, :kk] = torch.as_tensor(probs, dtype=torch.float32)
                            if need_residual:
                                s = float(sum(probs))
                                residual_cpu[i_lp, t_lp] = max(0.0, 1.0 - s)

                    vllm_topk_ids = topk_ids_cpu.to(device=device, non_blocking=True)
                    vllm_topk_probs = topk_probs_cpu.to(device=device, non_blocking=True)
                    vllm_residual_probs = (residual_cpu.to(device=device, non_blocking=True) if residual_cpu is not None else None)
                except Exception:
                    vllm_topk_ids = None
                    vllm_topk_probs = None
                    vllm_residual_probs = None
            prompt_completion_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        else:
            # Regular generation path
            with unwrap_model_for_generation(
                self.model_wrapped, self.accelerator, gather_deepspeed3_params=self.args.ds3_gather_for_generation
            ) as unwrapped_model:
                with (
                    FSDP.summon_full_params(self.model_wrapped, recurse=False)
                    if self.is_fsdp_enabled
                    else nullcontext()
                ):
                    prompt_completion_ids = unwrapped_model.generate(
                        prompt_ids, attention_mask=prompt_mask, generation_config=self.generation_config
                    )

            # Compute prompt length and extract completion ids
            prompt_length = prompt_ids.size(1)
            prompt_ids = prompt_completion_ids[:, :prompt_length]
            completion_ids = prompt_completion_ids[:, prompt_length:]

        # Mask everything after the first EOS token
        is_eos = completion_ids == self.processing_class.eos_token_id
        eos_idx = torch.full((is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=device)
        eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
        sequence_indices = torch.arange(is_eos.size(1), device=device).expand(is_eos.size(0), -1)
        completion_mask = (sequence_indices <= eos_idx.unsqueeze(1)).int()

        # Convert tensor to a list of lists of token IDs. This will be passed to the reward function, avoiding the need
        # to re-tokenize completions if the reward is computed from tokens.
        completion_ids_list = [
            [id.item() for id, m in zip(row, mask_row) if m] for row, mask_row in zip(completion_ids, completion_mask)
        ]

        # Sum along sequence dimension (dim=1) to get completion length per sequence, used for logging
        completion_lengths = completion_mask.sum(1)

        # If mask_truncated_completions is enabled, zero out truncated completions in completion_mask
        if self.mask_truncated_completions:
            truncated_completions = ~is_eos.any(dim=1)
            completion_mask = completion_mask * (~truncated_completions).unsqueeze(1).int()

        # Concatenate prompt_mask with completion_mask for logit computation
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)  # (B, P+C)

        logits_to_keep = completion_ids.size(1)  # we only need to compute the logits for the completion tokens
        batch_size = self.args.per_device_train_batch_size if mode == "train" else self.args.per_device_eval_batch_size

        with torch.no_grad():
            # When using num_iterations == 1 and steps_per_generation <= gradient_accumulation_steps
            # old_per_token_logps == per_token_logps, so we can skip it's computation here, and use
            # per_token_logps.detach() instead.
            if self.num_iterations > 1 or self.args.steps_per_generation > self.args.gradient_accumulation_steps:
                old_per_token_logps = self._get_per_token_logps(
                    self.model, prompt_completion_ids, attention_mask, logits_to_keep, batch_size
                )
            else:
                old_per_token_logps = None
                
            # if self.beta != 0.0:
            #     if self.ref_model is not None:
            #         ref_per_token_logps = self._get_per_token_logps(
            #             self.ref_model, prompt_completion_ids, attention_mask, logits_to_keep
            #         )
            #     else:
            #         with self.accelerator.unwrap_model(self.model).disable_adapter():
            #             ref_per_token_logps = self._get_per_token_logps(
            #                 self.model, prompt_completion_ids, attention_mask, logits_to_keep
            #             )
            # else:
            #     ref_per_token_logps = None

        # Decode the generated completions
        completions_text = self.processing_class.batch_decode(completion_ids, skip_special_tokens=True)
        if is_conversational(inputs[0]):
            completions = []
            for prompt, completion in zip(prompts, completions_text):
                bootstrap = prompt.pop()["content"] if prompt[-1]["role"] == "assistant" else ""
                completions.append([{"role": "assistant", "content": bootstrap + completion}])
        else:
            completions = completions_text

        rewards_per_func = torch.zeros(len(prompts), len(self.reward_funcs), device=device)

        # Repeat all input columns (but "prompt", "completion", and "completion_ids") to match the num of generations
        keys = [key for key in inputs[0] if key not in ["prompt", "completion", "completion_ids"]]
        reward_kwargs = {key: [example[key] for example in inputs] for key in keys}

        for i, (reward_func, reward_processing_class, reward_func_name) in enumerate(
            zip(self.reward_funcs, self.reward_processing_classes, self.reward_func_names)
        ):
            with profiling_context(self, reward_func_name):
                if isinstance(reward_func, nn.Module):  # Module (no PretrainedModel) for compat with compiled models
                    if is_conversational(inputs[0]):
                        messages = [{"messages": p + c} for p, c in zip(prompts, completions)]
                        texts = [apply_chat_template(x, reward_processing_class)["text"] for x in messages]
                    else:
                        texts = [p + c for p, c in zip(prompts, completions)]
                    reward_inputs = reward_processing_class(
                        text=texts, return_tensors="pt", padding=True, padding_side="right", add_special_tokens=False
                    )
                    reward_inputs = super()._prepare_inputs(reward_inputs)
                    with torch.inference_mode():
                        rewards_per_func[:, i] = reward_func(**reward_inputs).logits[:, 0]  # Shape (B*G,)
                else:
                    output_reward_func = reward_func(
                        prompts=prompts, completions=completions, completion_ids=completion_ids_list, **reward_kwargs
                    )
                    # Convert None values to NaN
                    output_reward_func = [reward if reward is not None else torch.nan for reward in output_reward_func]

                    rewards_per_func[:, i] = torch.tensor(output_reward_func, dtype=torch.float32, device=device)

        # If all reward functions return None for a given row, issue a detailed warning
        if torch.isnan(rewards_per_func).all(dim=1).any():
            nan_row_idx = torch.isnan(rewards_per_func).all(dim=1).nonzero(as_tuple=True)[0][0]
            row_reward_kwargs = {key: value[nan_row_idx] for key, value in reward_kwargs.items()}
            row_reward_kwargs["prompt"] = prompts[nan_row_idx]
            row_reward_kwargs["completion"] = completions[nan_row_idx]
            warnings.warn(
                f"All reward functions returned None for the following kwargs: {row_reward_kwargs}. "
                "Please ensure that at least one reward function returns a valid reward."
            )

        # Gather the reward per function: this part is crucial, because the rewards are normalized per group and the
        # completions may be distributed across processes
        rewards_per_func = gather(rewards_per_func)

        # Apply weights to each reward function's output and sum
        rewards = (rewards_per_func * self.reward_weights.to(device).unsqueeze(0)).nansum(dim=1)
        
        if self.method in ("cv_grpo", "rloo"):
            
            #CV-GRPO
            grouped_rewards = rewards.view(-1, self.num_generations)
            r_bar = grouped_rewards.mean(dim=1, keepdim=True)
            sigma_hat_sq = ((grouped_rewards-r_bar)**2).mean(dim=1, keepdim=True)

            z = (self.num_generations / (self.num_generations-1))*(grouped_rewards -r_bar)

            c = (self.num_generations / (self.num_generations-1))*((grouped_rewards-r_bar)**2)-sigma_hat_sq

            z_centered = z - z.mean(dim=1, keepdim=True)
            c_centered = c - c.mean(dim=1, keepdim=True)
            cov_zc = (z_centered * c_centered).mean(dim=1, keepdim=True)  # [B, 1]
            var_z = z.var(dim=1, unbiased=False, keepdim=True) + 1e-8
            var_c = c.var(dim=1, unbiased=False, keepdim=True) + 1e-8

            lambda_star = cov_zc / var_c  # [B, 1]
            rho_squared = (cov_zc ** 2) / (var_z * var_c)  # [B, 1]

            if self.method == "cv_grpo":
                advantages = z - self.tau * lambda_star * c  # [B, k]
            else:
                advantages = z    
            
            advantages = advantages.view(-1)

            if self.scale_rewards:                     
                adv_mean_batch = advantages.mean(dim=0, keepdim=True)
                adv_std_batch  = advantages.std(dim=0, unbiased=False, keepdim=True) + 1e-8
                advantages = (advantages - adv_mean_batch) / adv_std_batch
            
            mean_grouped_rewards = rewards.view(-1, self.num_generations).mean(dim=1)
            std_grouped_rewards = rewards.view(-1, self.num_generations).std(dim=1)
            
            # --- 추가: Advantage 분산, 평균, SNR 로그용 ---
            adv_mean = advantages.mean().item()
            adv_std = advantages.std(unbiased=False).item()
            adv_var = adv_std ** 2
            adv_snr = abs(adv_mean) / (adv_std + 1e-8)
            rho2_batch_mean = rho_squared.mean().item()

            residual_var = (var_z.mean() * (1 - rho_squared.mean())).item()
            self._metrics[mode]["residual_var"].append(residual_var)
            self._metrics[mode]["rho2"].append(rho2_batch_mean)
            self._metrics[mode]["advantages/mean"].append(adv_mean)
            self._metrics[mode]["advantages/std"].append(adv_std)
            self._metrics[mode]["advantages/var"].append(adv_var)
            self._metrics[mode]["advantages/snr"].append(adv_snr)
            
        else: # grpo, dr.grpo
            
            # Compute grouped-wise rewards
            mean_grouped_rewards = rewards.view(-1, self.num_generations).mean(dim=1)
            std_grouped_rewards = rewards.view(-1, self.num_generations).std(dim=1)

            # Normalize the rewards to compute the advantages
            mean_grouped_rewards = mean_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
            std_grouped_rewards = std_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
            advantages = rewards - mean_grouped_rewards
            if self.scale_rewards:
                advantages = advantages / (std_grouped_rewards + 1e-4)

            adv_mean = advantages.mean().item()
            adv_std = advantages.std(unbiased=False).item()
            adv_var = adv_std ** 2
            adv_snr = abs(adv_mean) / (adv_std + 1e-8)

            self._metrics[mode]["advantages/mean"].append(adv_mean)
            self._metrics[mode]["advantages/std"].append(adv_std)
            self._metrics[mode]["advantages/var"].append(adv_var)
            self._metrics[mode]["advantages/snr"].append(adv_snr)

        # Slice to keep only the local part of the data
        process_slice = slice(
            self.accelerator.process_index * len(prompts),
            (self.accelerator.process_index + 1) * len(prompts),
        )
        all_process_advantages = advantages.clone()  # keep the aggregated advantages for logging
        advantages = advantages[process_slice]

        # Log the metrics
        if mode == "train":
            self.state.num_input_tokens_seen += self.accelerator.gather(attention_mask.sum()).sum().item()
        self._metrics[mode]["num_tokens"] = [self.state.num_input_tokens_seen]

        # Log completion lengths, mean, min, max
        agg_completion_lengths = self.accelerator.gather(completion_lengths)

        # Identify sequences that terminated with EOS and log their lengths
        agg_terminated_with_eos = self.accelerator.gather(is_eos.any(dim=1))
        term_completion_lengths = agg_completion_lengths[agg_terminated_with_eos]
        clipped_completions_ratio = 1 - len(term_completion_lengths) / len(completion_lengths)
        self._metrics[mode]["completions/clipped_ratio"].append(clipped_completions_ratio)
        if len(term_completion_lengths) == 0:  # edge case where no terminated sequences are found
            term_completion_lengths = torch.zeros(1, device=device)
            
        for i, reward_func_name in enumerate(self.reward_func_names):
            mean_rewards = torch.nanmean(rewards_per_func[:, i]).item()
            self._metrics[mode][f"rewards/{reward_func_name}/mean"].append(mean_rewards)
            std_rewards = nanstd(rewards_per_func[:, i]).item()
            self._metrics[mode][f"rewards/{reward_func_name}/std"].append(std_rewards)
    
        self._metrics[mode]["reward"].append(mean_grouped_rewards.mean().item())
        self._metrics[mode]["reward_std"].append(std_grouped_rewards.mean().item())

        # Log prompt and completion texts
        self._textual_logs["prompt"].extend(gather_object(prompts_text))
        self._textual_logs["completion"].extend(gather_object(completions_text))
        for i, name in enumerate(self.reward_func_names):
            self._textual_logs["rewards"][name].extend(rewards_per_func[:, i].tolist())
        self._textual_logs["advantages"].extend(all_process_advantages.tolist())

        # Total completion tokens across all processes.
        # DAPO loss uses this as denominator (num_items_in_batch).
        completion_lengths_for_norm = completion_mask.sum(dim=1)
        total_completion_tokens = self.accelerator.gather(completion_lengths_for_norm).sum().item()

        rewards_local = rewards[process_slice]

        ret = {
            "prompt_ids": prompt_ids,
            "prompt_mask": prompt_mask,
            "completion_ids": completion_ids,
            "completion_mask": completion_mask,
            # Raw (unnormalized) scalar reward per completion. For binary RM tasks this is in {0,1}.
            # Exposed to support cutoff-design signals that require reward split.
            "rewards": rewards_local,
            "advantages": advantages,
            "old_per_token_logps": old_per_token_logps,
            "num_items_in_batch": total_completion_tokens,
            # "ref_per_token_logps": ref_per_token_logps,
        }
        if vllm_topk_ids is not None and vllm_topk_probs is not None:
            ret["vllm_topk_ids"] = vllm_topk_ids
            ret["vllm_topk_probs"] = vllm_topk_probs
            if vllm_residual_probs is not None:
                ret["vllm_residual_probs"] = vllm_residual_probs
        return ret

    def compute_liger_loss(self, unwrapped_model, inputs):
        # Compute the per-token log probabilities for the model
        prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
        completion_ids, completion_mask = inputs["completion_ids"], inputs["completion_mask"]
        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
        logits_to_keep = completion_ids.size(1)  # we only need to compute the logits for the completion tokens

        # Compute the KL divergence between the model and the reference model
        ref_per_token_logps = None
        if self.beta != 0.0:
            with torch.no_grad():
                if self.ref_model is not None:
                    ref_per_token_logps = self._get_per_token_logps(
                        self.ref_model, input_ids, attention_mask, logits_to_keep
                    )
                else:
                    with self.accelerator.unwrap_model(self.model).disable_adapter():
                        ref_per_token_logps = self._get_per_token_logps(
                            self.model, input_ids, attention_mask, logits_to_keep
                        )

        # get the last hidden state of the model
        last_hidden_state = self._get_last_hidden_state(unwrapped_model, input_ids, attention_mask, logits_to_keep)

        # compute loss and metrics using liger grpo loss
        loss, metrics = self.liger_grpo_loss(
            _input=last_hidden_state,
            lin_weight=unwrapped_model.lm_head.weight,
            selected_token_ids=completion_ids,
            attention_mask=completion_mask,
            advantages=inputs["advantages"],
            bias=unwrapped_model.lm_head.bias,
            old_per_token_logps=inputs["old_per_token_logps"],
            ref_per_token_logps=ref_per_token_logps,
        )
        # Extract metrics from the liger_grpo_loss output
        # KL divergence is the first metric when beta is non-zero
        mean_kl = metrics[0] if self.beta != 0.0 else None
        clip_ratio = metrics[-1]

        mode = "train" if self.model.training else "eval"
        if self.beta != 0.0:
            self._metrics[mode]["kl"].append(self.accelerator.gather(mean_kl).mean().item())
        self._metrics[mode]["clip_ratio"].append(self.accelerator.gather(clip_ratio).mean().item())
        return loss

    @profiling_decorator
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # NOTE:
        # HF Trainer may pass num_items_in_batch=None depending on version/dataloader.
        # For DAPO, we compute num_items_in_batch (total completion tokens) during rollout generation and attach it to
        # `inputs`. Do not clobber it with None.
        if num_items_in_batch is not None:
            inputs["num_items_in_batch"] = num_items_in_batch
        elif self.loss_type == "dapo" and inputs.get("num_items_in_batch") is None:
            # Fallback: compute from completion_mask if caller didn't supply it.
            completion_mask = inputs.get("completion_mask")
            if completion_mask is not None:
                completion_lengths = completion_mask.sum(dim=1)
                try:
                    total_completion_tokens = self.accelerator.gather(completion_lengths).sum()
                except Exception:
                    total_completion_tokens = completion_lengths.sum()
                inputs["num_items_in_batch"] = total_completion_tokens.item()
        if return_outputs:
            raise ValueError("The GRPOTrainer does not support returning outputs")
        if self.use_liger_loss:
            # Compute the loss using the liger grpo loss
            unwrapped_model = self.accelerator.unwrap_model(model)
            return self._forward_redirection(model, unwrapped_model, self.compute_liger_loss, unwrapped_model, inputs)
        else:
            return self._compute_loss(model, inputs)

    def _compute_loss(self, model, inputs):
        # Compute the per-token log probabilities for the model
        prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
        completion_ids, completion_mask = inputs["completion_ids"], inputs["completion_mask"]
        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
        logits_to_keep = completion_ids.size(1)  # we only need to compute the logits for the completion tokens

        per_token_logps = self._get_per_token_logps(model, input_ids, attention_mask, logits_to_keep)
        advantages = inputs["advantages"]

        if self.loss_type == "reinforce":

            seq_logps = (per_token_logps * completion_mask).sum(dim=1)
            loss = - (advantages * seq_logps).mean()

            return loss
            
            # # per-token loss: -(log p) * A 를 각 토큰마다 계산
            # per_token_loss = -per_token_logps * advantages.unsqueeze(1)
            # # 시퀀스별 토큰 개수로 정규화 후 배치평균
            # loss = (
            #     (per_token_loss * completion_mask).sum(-1)  # 시퀀스별 sum(logps * A)
            #     / completion_mask.sum(-1).clamp(min=1.0)    # 시퀀스별 토큰 수
            # ).mean()
            # return loss

        # Compute the KL divergence between the model and the reference model
        if self.beta != 0.0:
            with torch.no_grad():
                if self.ref_model is not None:
                    ref_per_token_logps = self._get_per_token_logps(
                        self.ref_model, input_ids, attention_mask, logits_to_keep
                    )
                else:
                    with self.accelerator.unwrap_model(self.model).disable_adapter():
                        ref_per_token_logps = self._get_per_token_logps(
                            self.model, input_ids, attention_mask, logits_to_keep
                        )
            per_token_kl = (
                torch.exp(ref_per_token_logps - per_token_logps) - (ref_per_token_logps - per_token_logps) - 1
            )

        # Compute the loss
        # When using num_iterations == 1 and steps_per_generation <= gradient_accumulation_steps
        # old_per_token_logps == per_token_logps, so we can skip it's computation
        # (see _generate_and_score_completions) and use per_token_logps.detach() instead.
        old_per_token_logps = (
            per_token_logps.detach() if inputs["old_per_token_logps"] is None else inputs["old_per_token_logps"]
        )
        coef_1 = torch.exp(per_token_logps - old_per_token_logps)
        coef_2 = torch.clamp(coef_1, 1 - self.epsilon_low, 1 + self.epsilon_high)

        # Two-sided clipping
        if self.args.delta is not None:
            coef_1 = torch.clamp(coef_1, max=self.args.delta)

        per_token_loss1 = coef_1 * advantages.unsqueeze(1)
        per_token_loss2 = coef_2 * advantages.unsqueeze(1)
        per_token_loss = -torch.min(per_token_loss1, per_token_loss2)
        if self.beta != 0.0:
            per_token_loss = per_token_loss + self.beta * per_token_kl

        if self.loss_type == "grpo":
            loss = ((per_token_loss * completion_mask).sum(-1) / completion_mask.sum(-1).clamp(min=1.0)).mean()
        elif self.loss_type == "bnpo":
            loss = (per_token_loss * completion_mask).sum() / completion_mask.sum().clamp(min=1.0)
        elif self.loss_type == "dr_grpo":
            loss = (per_token_loss * completion_mask).sum() / (per_token_loss.size(0) * self.max_completion_length)
        elif self.loss_type == "dapo":
            normalizer = inputs["num_items_in_batch"] / self.accelerator.num_processes
            loss = (per_token_loss * completion_mask).sum() / normalizer
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")

        # Log the metrics
        mode = "train" if self.model.training else "eval"

        if self.beta != 0.0:
            mean_kl = (per_token_kl * completion_mask).sum() / completion_mask.sum()
            self._metrics[mode]["kl"].append(self.accelerator.gather(mean_kl).nanmean().item())

        # Compute the clipped probability ratios
        is_low_clipped = (coef_1 < 1 - self.epsilon_low) & (advantages.unsqueeze(1) < 0)
        is_high_clipped = (coef_1 > 1 + self.epsilon_high) & (advantages.unsqueeze(1) > 0)
        is_region_clipped = is_low_clipped | is_high_clipped

        low_clip = (is_low_clipped * completion_mask).sum() / completion_mask.sum()
        high_clip = (is_high_clipped * completion_mask).sum() / completion_mask.sum()
        clip_ratio = (is_region_clipped * completion_mask).sum() / completion_mask.sum()

        gathered_low_clip = self.accelerator.gather(low_clip)
        self._metrics[mode]["clip_ratio/low_mean"].append(gathered_low_clip.nanmean().item())
        self._metrics[mode]["clip_ratio/low_min"].append(nanmin(gathered_low_clip).item())
        gathered_high_clip = self.accelerator.gather(high_clip)
        self._metrics[mode]["clip_ratio/high_mean"].append(gathered_high_clip.nanmean().item())
        self._metrics[mode]["clip_ratio/high_max"].append(nanmax(gathered_high_clip).item())
        gathered_clip_ratio = self.accelerator.gather(clip_ratio)
        self._metrics[mode]["clip_ratio/region_mean"].append(gathered_clip_ratio.nanmean().item())
        return loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys: Optional[list[str]] = None):
        inputs = self._prepare_inputs(inputs)
        with torch.no_grad():
            with self.compute_loss_context_manager():
                loss = self.compute_loss(model, inputs, num_items_in_batch=inputs["num_items_in_batch"])
            loss = loss.mean().detach()
        return loss, None, None

    def log(self, logs: dict[str, float], start_time: Optional[float] = None) -> None:
        mode = "train" if self.model.training else "eval"
        metrics = {key: sum(val) / len(val) for key, val in self._metrics[mode].items()}  # average the metrics

        # This method can be called both in training and evaluation. When called in evaluation, the keys in `logs`
        # start with "eval_". We need to add the prefix "eval_" to the keys in `metrics` to match the format.
        if mode == "eval":
            metrics = {f"eval_{key}": val for key, val in metrics.items()}

        logs = {**logs, **metrics}

        # Add non-averaged cumulative counters (useful for token-efficiency plots).
        if mode == "train":
            logs["train/cum_grad_tokens"] = float(getattr(self, "_cum_grad_tokens", 0.0))
            logs["train/cum_compute_tokens"] = float(getattr(self, "_cum_compute_tokens", 0.0))
            logs["train/cum_compute_seq_tokens"] = float(getattr(self, "_cum_compute_seq_tokens", 0.0))

            # Derived efficiency metrics (compare across runs).
            r = logs.get("reward", None)
            gt = logs.get("train/grad_tokens_completion_mean", None)
            ct = logs.get("train/compute_tokens_completion_mean", None)
            st = logs.get("train/compute_seq_len_mean", None)
            if r is not None and gt is not None and gt > 0:
                logs["eff/reward_per_1k_grad_tokens"] = float(r) * 1000.0 / float(gt)
            if r is not None and ct is not None and ct > 0:
                logs["eff/reward_per_1k_compute_tokens"] = float(r) * 1000.0 / float(ct)
            if r is not None and st is not None and st > 0:
                logs["eff/reward_per_1k_seq_tokens"] = float(r) * 1000.0 / float(st)

            upd_sec = logs.get("time/train_step_sec", None)
            if r is not None and upd_sec is not None and upd_sec > 0:
                logs["eff/reward_per_update_sec"] = float(r) / float(upd_sec)
            if r is not None and tot_sec is not None and tot_sec > 0:
                logs["eff/reward_per_step_total_sec"] = float(r) / float(tot_sec)
        if version.parse(transformers.__version__) >= version.parse("4.47.0.dev0"):
            super().log(logs, start_time)
        else:  # transformers<=4.46
            super().log(logs)
        self._metrics[mode].clear()

        if self.accelerator.is_main_process and self.log_completions:
            if is_rich_available():
                print_prompt_completions_sample(
                    self._textual_logs["prompt"],
                    self._textual_logs["completion"],
                    self._textual_logs["rewards"],
                    self._textual_logs["advantages"],
                    self.state.global_step,
                    self.num_completions_to_print,
                )

            if self.args.report_to and "wandb" in self.args.report_to and wandb.run is not None:
                import pandas as pd

                table = {
                    "step": [str(self.state.global_step)] * len(self._textual_logs["prompt"]),
                    "prompt": self._textual_logs["prompt"],
                    "completion": self._textual_logs["completion"],
                    **self._textual_logs["rewards"],
                    "advantage": self._textual_logs["advantages"],
                }
                df = pd.DataFrame(table)
                if self.wandb_log_unique_prompts:
                    df = df.drop_duplicates(subset=["prompt"])
                wandb.log({"completions": wandb.Table(dataframe=df)})

    def training_step(
        self,
        model: nn.Module,
        inputs: dict[str, Union[torch.Tensor, Any]],
        num_items_in_batch: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Override to log token/memory efficiency metrics (works for baselines too)."""
        model.train()

        # Prepare (may trigger rollout generation). Log separately from update time.
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        prep_t0 = time.perf_counter()
        inputs = self._prepare_inputs(inputs)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        prepare_sec = time.perf_counter() - prep_t0

        step_t0 = time.perf_counter()

        def _cuda_sync():
            # Accurate timing on GPU requires synchronization.
            if torch.cuda.is_available():
                torch.cuda.synchronize()

        device = self.accelerator.device
        bsz = int(inputs["prompt_ids"].shape[0])
        prompt_len_pad = int(inputs["prompt_ids"].shape[1])
        completion_len_pad = int(inputs["completion_ids"].shape[1])
        completion_mask = inputs.get("completion_mask", None)

        # --- Token accounting (completion-only and full executed sequence) ---
        if completion_mask is None:
            grad_tokens = torch.tensor(0.0, device=device)
        else:
            grad_tokens = completion_mask.sum().to(torch.float32)

        compute_tokens = torch.tensor(float(completion_len_pad * bsz), device=device)
        compute_seq_tokens = torch.tensor(float((prompt_len_pad + completion_len_pad) * bsz), device=device)
        local_bsz = torch.tensor(float(bsz), device=device)

        # --- Peak memory for forward+backward ---
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        _cuda_sync()
        fwd_t0 = time.perf_counter()
        with self.compute_loss_context_manager():
            loss = self.compute_loss(model, inputs, num_items_in_batch=num_items_in_batch)
        _cuda_sync()
        fwd_sec = time.perf_counter() - fwd_t0

        if self.args.n_gpu > 1:
            loss = loss.mean()  # mean() to average on multi-gpu parallel training

        # Scale loss for gradient accumulation
        if getattr(self.args, "gradient_accumulation_steps", 1) > 1:
            loss = loss / self.args.gradient_accumulation_steps
        _cuda_sync()
        bwd_t0 = time.perf_counter()
        self.accelerator.backward(loss)
        _cuda_sync()
        bwd_sec = time.perf_counter() - bwd_t0

        # --- Aggregate across processes for logging/cumulative counters ---
        bsz_all = self.accelerator.gather(local_bsz).sum().item()
        grad_tokens_total = self.accelerator.gather(grad_tokens).sum().item()
        compute_tokens_total = self.accelerator.gather(compute_tokens).sum().item()
        compute_seq_tokens_total = self.accelerator.gather(compute_seq_tokens).sum().item()

        denom = max(1.0, float(bsz_all))
        grad_tokens_mean = float(grad_tokens_total) / denom
        compute_tokens_mean = float(compute_tokens_total) / denom
        compute_seq_len_mean = float(compute_seq_tokens_total) / denom

        mode = "train"
        self._metrics[mode].setdefault("train/grad_tokens_completion_mean", []).append(grad_tokens_mean)
        self._metrics[mode].setdefault("train/grad_tokens_completion_sum", []).append(float(grad_tokens_total))
        self._metrics[mode].setdefault("train/compute_tokens_completion_mean", []).append(compute_tokens_mean)
        self._metrics[mode].setdefault("train/compute_tokens_completion_sum", []).append(float(compute_tokens_total))
        self._metrics[mode].setdefault("train/compute_seq_len_mean", []).append(compute_seq_len_mean)
        self._metrics[mode].setdefault("train/compute_seq_tokens_sum", []).append(float(compute_seq_tokens_total))

        # Update cumulative counters (global totals)
        self._cum_grad_tokens += float(grad_tokens_total)
        self._cum_compute_tokens += float(compute_tokens_total)
        self._cum_compute_seq_tokens += float(compute_seq_tokens_total)

        # Peak memory (log mean and max across processes)
        if torch.cuda.is_available():
            peak_alloc = torch.cuda.max_memory_allocated() / (1024**2)
            peak_reserved = torch.cuda.max_memory_reserved() / (1024**2)
            peak_alloc_t = torch.tensor(float(peak_alloc), device=device, dtype=torch.float32)
            peak_reserved_t = torch.tensor(float(peak_reserved), device=device, dtype=torch.float32)
            alloc_all = self.accelerator.gather(peak_alloc_t)
            reserved_all = self.accelerator.gather(peak_reserved_t)
            self._metrics[mode].setdefault("train/peak_mem_allocated_mb_mean", []).append(float(alloc_all.mean().item()))
            self._metrics[mode].setdefault("train/peak_mem_allocated_mb_max", []).append(float(alloc_all.max().item()))
            self._metrics[mode].setdefault("train/peak_mem_reserved_mb_mean", []).append(float(reserved_all.mean().item()))
            self._metrics[mode].setdefault("train/peak_mem_reserved_mb_max", []).append(float(reserved_all.max().item()))

        step_sec = time.perf_counter() - step_t0
        self._metrics[mode].setdefault("time/forward_sec", []).append(float(fwd_sec))
        self._metrics[mode].setdefault("time/backward_sec", []).append(float(bwd_sec))
        self._metrics[mode].setdefault("time/train_step_sec", []).append(float(step_sec))

        self._metrics[mode].setdefault("time/prepare_inputs_sec", []).append(float(prepare_sec))


        if mode == "train":


        return loss.detach()

    def create_model_card(
        self,
        model_name: Optional[str] = None,
        dataset_name: Optional[str] = None,
        tags: Union[str, list[str], None] = None,
    ):
        """
        Creates a draft of a model card using the information available to the `Trainer`.

        Args:
            model_name (`str` or `None`, *optional*, defaults to `None`):
                Name of the model.
            dataset_name (`str` or `None`, *optional*, defaults to `None`):
                Name of the dataset used for training.
            tags (`str`, `list[str]` or `None`, *optional*, defaults to `None`):
                Tags to be associated with the model card.
        """
        if not self.is_world_process_zero():
            return

        if hasattr(self.model.config, "_name_or_path") and not os.path.isdir(self.model.config._name_or_path):
            base_model = self.model.config._name_or_path
        else:
            base_model = None

        tags = tags or []
        if isinstance(tags, str):
            tags = [tags]

        if hasattr(self.model.config, "unsloth_version"):
            tags.append("unsloth")

        citation = textwrap.dedent(
            """\
            @article{zhihong2024deepseekmath,
                title        = {{DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models}},
                author       = {Zhihong Shao and Peiyi Wang and Qihao Zhu and Runxin Xu and Junxiao Song and Mingchuan Zhang and Y. K. Li and Y. Wu and Daya Guo},
                year         = 2024,
                eprint       = {arXiv:2402.03300},
            }
            """
        )

        model_card = generate_model_card(
            base_model=base_model,
            model_name=model_name,
            hub_model_id=self.hub_model_id,
            dataset_name=dataset_name,
            tags=tags,
            wandb_url=wandb.run.get_url() if is_wandb_available() and wandb.run is not None else None,
            comet_url=get_comet_experiment_url(),
            trainer_name="GRPO",
            trainer_citation=citation,
            paper_title="DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models",
            paper_id="2402.03300",
        )

        model_card.save(os.path.join(self.args.output_dir, "README.md"))


# =========================
# PS-PPO / SC-PPO extensions
# =========================


def _build_monotone_cutoff_xi_from_weights(
    w_t: torch.Tensor,
    budget_B: float,
    q_min: float = 0.0,
    block_size: int = 1,
    max_xi: float = 1.0,
    dtype: Optional[torch.dtype] = None,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Build a non-increasing cutoff inclusion schedule xi_{1:T}.

    This implements the closed-form blockwise solution xi_k \propto sqrt(W_k/L_k) with
    monotonicity enforced via PAV pooling (adjacent-violations pooling) on the block values.

    Args:
        w_t: Per-timestep nonnegative weights (shape [T]).
        budget_B: Expected number of included completion tokens, i.e., sum_t xi_t = B.
        q_min: Optional lower bound on xi_t (may be relaxed to 0 if infeasible).
        block_size: Initial block size for blockwise-constant parameterization.
        max_xi: Upper bound on xi_t (usually 1).
        dtype/device: Output tensor dtype/device.

    Returns:
        xi_t: Tensor of shape [T], non-increasing, in [q_min, max_xi], summing to approx budget_B.
    """
    if w_t is None:
        raise ValueError("w_t must be provided")

    if dtype is None:
        dtype = w_t.dtype
    if device is None:
        device = w_t.device

    w_cpu = w_t.detach().float().clamp(min=0).cpu()
    T = int(w_cpu.numel())
    if T == 0:
        return torch.empty(0, dtype=dtype, device=device)

    # Sanitize budget
    B = float(budget_B)
    B = max(0.0, min(B, float(T)))

    # If all weights are zero, fall back to uniform schedule
    if float(w_cpu.sum().item()) == 0.0:
        xi = torch.full((T,), fill_value=(B / T if T > 0 else 0.0), dtype=torch.float32)
        # enforce bounds
        xi = torch.clamp(xi, min=0.0, max=float(max_xi))
        return xi.to(dtype=dtype, device=device)

    # Initial blocks
    bs = int(max(1, block_size))
    blocks = []  # list of [W, L]
    for i in range(0, T, bs):
        j = min(T, i + bs)
        W = float(w_cpu[i:j].sum().item())
        L = float(j - i)
        blocks.append([W, L])

    # PAV pooling to enforce non-increasing sqrt(W/L)
    stack = []
    for W, L in blocks:
        stack.append([W, L])
        while len(stack) >= 2:
            W2, L2 = stack[-1]
            W1, L1 = stack[-2]
            v1 = (W1 / L1) ** 0.5 if W1 > 0.0 else 0.0
            v2 = (W2 / L2) ** 0.5 if W2 > 0.0 else 0.0
            # Want v1 >= v2; violation if v1 < v2
            if v1 >= v2:
                break
            stack.pop()
            stack.pop()
            stack.append([W1 + W2, L1 + L2])

    a_vals = [(W / L) ** 0.5 if W > 0.0 else 0.0 for (W, L) in stack]
    L_vals = [L for (_, L) in stack]

    qmin = float(max(0.0, q_min))
    max_xi_f = float(max_xi)

    # If q_min makes budget infeasible, relax it.
    if qmin > 0.0 and sum(L_vals) * qmin > B + 1e-9:
        qmin = 0.0

    def total_budget(C: float) -> float:
        tot = 0.0
        for a, L in zip(a_vals, L_vals):
            x = C * a
            if x < qmin:
                x = qmin
            if x > max_xi_f:
                x = max_xi_f
            tot += L * x
        return tot

    # Bisection for C such that sum L*clip(C*a) == B
    lo, hi = 0.0, 1.0
    # Ensure hi is large enough
    for _ in range(60):
        if total_budget(hi) >= B or hi > 1e6:
            break
        hi *= 2.0

    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if total_budget(mid) >= B:
            hi = mid
        else:
            lo = mid

    C = hi
    xi_blocks = []
    for a, L in zip(a_vals, L_vals):
        x = C * a
        if x < qmin:
            x = qmin
        if x > max_xi_f:
            x = max_xi_f
        xi_blocks.append((x, int(round(L))))

    xi_list = []
    for x, L in xi_blocks:
        xi_list.extend([x] * L)
    xi_list = xi_list[:T]

    xi = torch.tensor(xi_list, dtype=torch.float32)
    return xi.to(dtype=dtype, device=device)


def _sample_cutoff_H_from_xi(
    xi_t: torch.Tensor,
    batch_size: int,
    bucket_size: int = 1,
    min_H: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample per-trajectory cutoff H from a non-increasing survival schedule xi_t = P(t <= H)."""
    if xi_t.dim() != 1:
        raise ValueError(f"xi_t must be 1D, got shape={tuple(xi_t.shape)}")

    T = int(xi_t.numel())
    if T == 0:
        H = torch.zeros((batch_size,), device=xi_t.device, dtype=torch.long)
        return H, H

    u = torch.rand((batch_size,), device=xi_t.device, dtype=xi_t.dtype)
    H = (xi_t.unsqueeze(0) >= u.unsqueeze(1)).sum(dim=1).to(torch.long)

    if min_H is not None:
        H = torch.clamp(H, min=int(min_H))

    bs = int(max(1, bucket_size))
    if bs > 1:
        H_bucket = ((H + (bs - 1)) // bs) * bs
        H_bucket = torch.clamp(H_bucket, max=T)
    else:
        H_bucket = H

    return H, H_bucket


def _estimate_uhat_from_topk(
    topk_ids: torch.Tensor,
    topk_probs: torch.Tensor,
    residual_probs: Optional[torch.Tensor],
    rewards: torch.Tensor,
    completion_mask: torch.Tensor,
    use_other_bucket: bool = True,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Estimate \hat U(t) using a top-k approximation.

    Implements (paper Eq.)
        \hat U(t) = 1/2 - 1/2 * || psi1 * ar\pi_G(\cdot|t) - psi0 * ar\pi_B(\cdot|t) ||_1,
    where ar\pi_G and ar\pi_B are reward-conditioned averages of the action distribution.

    Approximation: we only retain the top-k tokens from each state distribution and aggregate them.
    Optionally, all remaining probability mass is merged into a single "OTHER" bucket.

    Args:
        topk_ids: [N, T, K] token ids.
        topk_probs: [N, T, K] exact probs of those ids under the full softmax.
        residual_probs: Optional [N, T] = 1 - sum_k topk_probs (used only when use_other_bucket=True).
        rewards: [N] terminal reward (binary {0,1}).
        completion_mask: [N, T] mask for valid completion tokens.
        use_other_bucket: If True and residual_probs is provided, include the "OTHER" bucket term.

    Returns:
        uhat: [T] with values in [0, 0.5].
    """
    if topk_ids.dim() != 3:
        raise ValueError(f"topk_ids must be [N,T,K], got {tuple(topk_ids.shape)}")
    N, T, K = topk_ids.shape

    device = topk_probs.device
    dtype = topk_probs.dtype

    rewards = rewards.to(device)
    completion_mask = completion_mask.to(device)

    # This codepath assumes binary terminal rewards {0,1}.
    # Using > 0.5 keeps it robust if rewards are stored as floats.
    good = (rewards > 0.5).to(torch.bool)
    psi1 = good.float().mean()
    psi0 = 1.0 - psi1
    # If rewards are (empirically) deterministic in this batch/group, reward variance is ~0.
    # In that case, 
    #   U(t)=1/2-1/2||psi1*pi_G-psi0*pi_B||_1
    # collapses to 0 because (psi0==0) or (psi1==0).
    if psi1 < eps or psi0 < eps:
        return torch.zeros((T,), device=device, dtype=dtype)

    # Pre-expand good mask per top-k entry
    good_e = good[:, None].expand(N, K).reshape(-1)

    uhat = torch.zeros((T,), device=device, dtype=dtype)

    for t in range(T):
        valid_seq = completion_mask[:, t].to(torch.bool)
        if valid_seq.sum().item() == 0:
            uhat[t] = 0.0
            continue

        good_seq = good & valid_seq
        bad_seq = (~good) & valid_seq
        nG = int(good_seq.sum().item())
        nB = int(bad_seq.sum().item())

        # If one class is missing among valid tokens at t, reward does not vary for the observed prefix.
        # Treat as low uncertainty (0) rather than max uncertainty.
        if nG == 0 or nB == 0:
            uhat[t] = 0.0
            continue

        ids_t = topk_ids[:, t, :].reshape(-1)
        probs_t = topk_probs[:, t, :].reshape(-1)
        valid_e = valid_seq[:, None].expand(N, K).reshape(-1)

        ids_valid = ids_t[valid_e]
        probs_valid = probs_t[valid_e]
        if ids_valid.numel() == 0:
            uhat[t] = 0.5
            continue

        uniq, inv = torch.unique(ids_valid, sorted=False, return_inverse=True)
        sums_g = torch.zeros((uniq.numel(),), device=device, dtype=dtype)
        sums_b = torch.zeros((uniq.numel(),), device=device, dtype=dtype)

        inv_valid = inv
        good_valid = (good_e[valid_e])
        bad_valid = (~good_e[valid_e])

        # Scatter-add probabilities by token id index
        if good_valid.any():
            sums_g.scatter_add_(0, inv_valid[good_valid], probs_valid[good_valid])
        if bad_valid.any():
            sums_b.scatter_add_(0, inv_valid[bad_valid], probs_valid[bad_valid])

        piG = sums_g / float(nG)
        piB = sums_b / float(nB)

        l1 = torch.sum(torch.abs(psi1 * piG - psi0 * piB))
        # Optional: merge all non-topk mass into a single OTHER bucket.
        if use_other_bucket and residual_probs is not None:
            res_t = residual_probs[:, t]
            piG_other = res_t[good_seq].mean()
            piB_other = res_t[bad_seq].mean()
            l1 = l1 + torch.abs(psi1 * piG_other - psi0 * piB_other)
        uhat[t] = torch.clamp(0.5 - 0.5 * l1, min=0.0, max=0.5)

    return uhat


def _estimate_uhat_from_topk_blockwise(
    topk_ids: torch.Tensor,
    topk_probs: torch.Tensor,
    residual_probs: Optional[torch.Tensor],
    rewards: torch.Tensor,
    completion_mask: torch.Tensor,
    block_size: int,
    use_other_bucket: bool = True,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Blockwise approximation of :func:`_estimate_uhat_from_topk`.

    Motivation: the exact per-timestep estimator runs a `torch.unique` + `scatter_add_`
    loop for every timestep t, which can dominate update time when T is large.

    This variant estimates a single uncertainty value per *block* of timesteps and
    repeats it within the block:
        uhat[t] = uhat_block[k]  for t in block k.

    The estimate aggregates (sequence, timestep) state samples within each block.
    This matches our downstream usage where cutoff design already pools timesteps
    into blocks (e.g., `cutoff_block_size`).

    Args:
        block_size: Number of timesteps per block (>=1). If 1, this reduces to the
            per-timestep estimator.
    """
    if block_size is None:
        block_size = 1
    block_size = int(max(1, block_size))
    if block_size <= 1:
        return _estimate_uhat_from_topk(
            topk_ids=topk_ids,
            topk_probs=topk_probs,
            residual_probs=residual_probs,
            rewards=rewards,
            completion_mask=completion_mask,
            use_other_bucket=use_other_bucket,
            eps=eps,
        )

    if topk_ids.dim() != 3:
        raise ValueError(f"topk_ids must be [N,T,K], got {tuple(topk_ids.shape)}")
    N, T, K = topk_ids.shape

    device = topk_probs.device
    dtype = topk_probs.dtype

    rewards = rewards.to(device)
    completion_mask = completion_mask.to(device)

    good = (rewards > 0.5).to(torch.bool)
    psi1 = good.float().mean()
    psi0 = 1.0 - psi1
    if psi1 < eps or psi0 < eps:
        return torch.zeros((T,), device=device, dtype=dtype)

    uhat = torch.zeros((T,), device=device, dtype=dtype)

    for start in range(0, T, block_size):
        end = min(T, start + block_size)
        L = end - start

        mask_blk = completion_mask[:, start:end].to(torch.bool)  # [N, L]
        if mask_blk.sum().item() == 0:
            # No valid tokens in this block.
            uhat[start:end] = 0.0
            continue

        # Count valid (sequence, timestep) state samples by class.
        good_state = (good[:, None].expand(N, L) & mask_blk).reshape(-1)
        bad_state = ((~good)[:, None].expand(N, L) & mask_blk).reshape(-1)
        nG = int(good_state.sum().item())
        nB = int(bad_state.sum().item())
        if nG == 0 or nB == 0:
            uhat[start:end] = 0.0
            continue

        # Flatten (sequence, timestep, topk) and filter by validity.
        ids_blk = topk_ids[:, start:end, :].reshape(-1)
        probs_blk = topk_probs[:, start:end, :].reshape(-1)
        valid_e = mask_blk[:, :, None].expand(N, L, K).reshape(-1)

        ids_valid = ids_blk[valid_e]
        probs_valid = probs_blk[valid_e]
        if ids_valid.numel() == 0:
            uhat[start:end] = 0.0
            continue

        # Class mask at token-sample granularity (sequence,timestep,topk).
        good_tok = good[:, None, None].expand(N, L, K).reshape(-1)[valid_e]
        bad_tok = ~good_tok

        uniq, inv = torch.unique(ids_valid, sorted=False, return_inverse=True)
        sums_g = torch.zeros((uniq.numel(),), device=device, dtype=dtype)
        sums_b = torch.zeros((uniq.numel(),), device=device, dtype=dtype)
        if good_tok.any():
            sums_g.scatter_add_(0, inv[good_tok], probs_valid[good_tok])
        if bad_tok.any():
            sums_b.scatter_add_(0, inv[bad_tok], probs_valid[bad_tok])

        piG = sums_g / float(nG)
        piB = sums_b / float(nB)

        l1 = torch.sum(torch.abs(psi1 * piG - psi0 * piB))
        if use_other_bucket and residual_probs is not None:
            res_blk = residual_probs[:, start:end].reshape(-1)
            piG_other = res_blk[good_state].mean()
            piB_other = res_blk[bad_state].mean()
            l1 = l1 + torch.abs(psi1 * piG_other - psi0 * piB_other)

        u_val = torch.clamp(0.5 - 0.5 * l1, min=0.0, max=0.5)
        uhat[start:end] = u_val

    return uhat


class PSPPOTrainer(GRPOTrainer):
    """Compute-efficient GRPO/PPO-style trainer with prompt-conditioned stochastic cutoff.

    Key additions:
      - Batch-wise \hat U(t) estimation (top-k approximation) from on-policy rollouts.
      - PAV pooling to enforce monotone inclusion schedule xi_{1:T} under budget B.
      - Per-update sampling of H ~ xi, and *true truncation* by grouping microbatches by H.
      - Fine-grained timing metrics for W&B.

    This class is designed to be a drop-in replacement for GRPOTrainer.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # Enable cutoff if a budget is provided; keep GRPOTrainer behavior otherwise.
        self.cutoff_budget = getattr(self.args, "cutoff_budget", None)
        # Cutoff strategy:
        #   - "auto": use PS-PPO when a positive cutoff_budget is provided, otherwise disable cutoff.
        #   - "psppo": design xi from \hat U(t) (requires cutoff_budget).
        #   - "fixed": deterministic prefix length cutoff_fixed_h.
        #   - "uniform": H ~ Unif{cutoff_min_H, ..., T_keep}.
        #   - "fixed_plus_uniform": H = H0 + U, U ~ Unif{0..M}, with M = floor(cutoff_suffix_frac * (T_keep - H0)).
        self.cutoff_strategy = getattr(self.args, "cutoff_strategy", "auto") or "auto"
        if self.cutoff_strategy == "auto":
            cb = getattr(self, "cutoff_budget", None)
            self.cutoff_strategy = "psppo" if (cb is not None and float(cb) > 0.0) else "none"
        if self.cutoff_strategy not in ("none", "psppo", "fixed", "uniform", "fixed_plus_uniform"):
            cb = getattr(self, "cutoff_budget", None)
            self.cutoff_strategy = "psppo" if (cb is not None and float(cb) > 0.0) else "none"

        # Baseline knobs
        self.cutoff_fixed_h = int(getattr(self.args, "cutoff_fixed_h", 512))
        self.cutoff_suffix_frac = float(getattr(self.args, "cutoff_suffix_frac", 0.25))

        self.uhat_topk = int(getattr(self.args, "uhat_topk", 32))
        self.cutoff_block_size = int(getattr(self.args, "cutoff_block_size", 32))
        self.cutoff_q_min = float(getattr(self.args, "cutoff_q_min", 1e-4))
        self.cutoff_bucket_size = int(getattr(self.args, "cutoff_bucket_size", 64))
        self.cutoff_min_H = int(getattr(self.args, "cutoff_min_H", 1))
        self.cutoff_max_H = getattr(self.args, "cutoff_max_H", None)
        if self.cutoff_max_H is not None:
            self.cutoff_max_H = int(self.cutoff_max_H)


        # Design granularity:
        # - If True (default), compute uhat/xi *per prompt-group* (size = num_generations), then broadcast to the
        #   completions in that group.
        # - If False, compute a single uhat/xi for the entire (possibly multi-prompt) batch.
        self.cutoff_per_prompt = bool(getattr(self.args, "cutoff_per_prompt", True))

        # Whether to include the merged "OTHER" bucket (all non-topk mass) in the L1 distance.
        # Turning this off yields a more conservative (larger) uhat because it ignores outside-topk differences.
        self.cutoff_use_other_bucket = bool(getattr(self.args, "cutoff_use_other_bucket", False))

        # If True, compute \hat U(t) from gathered samples across processes.
        self.cutoff_distributed_gather = bool(getattr(self.args, "cutoff_distributed_gather", True))

        # Probability mode for top-k distributions used in Uhat estimation.
        # - 'topk_softmax': normalize only within the top-k logits (fast, no full-vocab logsumexp).
        # - 'full_softmax' : compute exact probabilities under the full softmax (slower; enables 'OTHER' bucket if desired).
        self.uhat_prob_mode = str(getattr(self.args, "uhat_prob_mode", "topk_softmax")).lower()
        if self.uhat_prob_mode not in ("topk_softmax", "full_softmax"):
            self.uhat_prob_mode = "topk_softmax"

    def _get_topk_token_probs(
        self,
        model: torch.nn.Module,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        logits_to_keep: int,
        topk: int,
        batch_size: Optional[int] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return exact probabilities of top-k tokens at each completion timestep.

        Returns:
            topk_ids: [B, T, K]
            topk_probs: [B, T, K]
            residual_probs: Optional[[B, T]]
        """
        if batch_size is None:
            batch_size = input_ids.shape[0]

        # Chunk along batch dimension. If the config field is missing (e.g.,
        # because it's not in the parsed args dataclass), default to 2 to avoid
        # materializing an enormous [B, T, V] logits tensor at once.
        _batch_size = int(batch_size)
        chunk_size = int(getattr(self.args, "logits_to_keep_chunk_size", 2))
        chunk_size = max(1, min(chunk_size, _batch_size))
        # Default to a safe chunk size to avoid allocating full-vocab temporaries.
        # Set to 0 to disable chunking.
        vocab_chunk_size = int(getattr(self.args, "logits_to_keep_vocab_chunk_size", 8192))

        topk_ids_chunks = []
        topk_probs_chunks = []
        residual_chunks = []

        def _topk_vocab_chunked(full_logits: torch.Tensor, k: int, vocab_chunk_size: int):
            """Compute top-k over vocab by scanning vocab in smaller chunks.

            NOTE: This does *not* avoid materializing the logits tensor itself; it
            only reduces peak memory used by the top-k routine.
            """
            V = full_logits.shape[-1]
            topk_logits = None
            topk_ids = None
            for start in range(0, V, vocab_chunk_size):
                end = min(V, start + vocab_chunk_size)
                chunk = full_logits[..., start:end]
                kk = min(k, chunk.shape[-1])
                cl, ci = torch.topk(chunk, k=kk, dim=-1)
                ci = ci + start
                if topk_logits is None:
                    topk_logits, topk_ids = cl, ci
                else:
                    merged_logits = torch.cat([topk_logits, cl], dim=-1)
                    merged_ids = torch.cat([topk_ids, ci], dim=-1)
                    topk_logits, sel = torch.topk(merged_logits, k=k, dim=-1)
                    topk_ids = merged_ids.gather(-1, sel)
            return topk_logits, topk_ids

        for i in range(0, batch_size, chunk_size):
            input_ids_batch = input_ids[i : i + chunk_size]
            attention_mask_batch = attention_mask[i : i + chunk_size]

            # Ensure we have logits for the completion positions.
            out = model(
                input_ids_batch,
                attention_mask=attention_mask_batch,
                logits_to_keep=logits_to_keep + 1,
            )
            logits = out.logits[:, :-1, :]
            logits = logits[:, -logits_to_keep:, :]
            # Apply temperature so this matches the policy used for sampling / logps.
            temp = float(getattr(self, "temperature", 1.0) or 1.0)
            if temp <= 0:
                temp = 1.0
            logits = logits / temp

            # Compute top-k under the (temperature-scaled) logits.
            tk = min(int(topk), logits.shape[-1])
            if vocab_chunk_size and logits.shape[-1] > vocab_chunk_size:
                topk_logits, topk_ids = _topk_vocab_chunked(logits, k=tk, vocab_chunk_size=vocab_chunk_size)
            else:
                topk_logits, topk_ids = torch.topk(logits, k=tk, dim=-1)
            # Convert top-k logits to probabilities for Uhat estimation.
            # Option A (fast): normalize only within the top-k set.
            # Option B (exact): compute probabilities under the full softmax (requires full-vocab logsumexp).
            if getattr(self, 'uhat_prob_mode', 'topk_softmax') == 'full_softmax':
                logZ = torch.logsumexp(logits, dim=-1).float()  # [b, T]
                topk_probs = torch.exp((topk_logits - logZ.unsqueeze(-1)).float())  # [b, T, K]
                residual = (1.0 - topk_probs.sum(dim=-1)).clamp(min=0.0, max=1.0)
            else:
                topk_probs = torch.softmax(topk_logits.float(), dim=-1)  # [b, T, K], sums to 1 over top-k
                residual = None

            topk_ids_chunks.append(topk_ids)
            topk_probs_chunks.append(topk_probs)
            residual_chunks.append(residual) if residual is not None else residual_chunks.append(None)

        return (
            torch.cat(topk_ids_chunks, dim=0),
            torch.cat(topk_probs_chunks, dim=0),
            (torch.cat([r for r in residual_chunks if r is not None], dim=0) if any(r is not None for r in residual_chunks) else None),
        )

    def _generate_and_score_completions(self, inputs: list[dict[str, Any]]) -> dict[str, Any]:
        mode = "eval" if self.control.should_evaluate else "train"
        t0 = time.perf_counter()
        out = super()._generate_and_score_completions(inputs)
        rollout_sec = time.perf_counter() - t0
        self._metrics[mode].setdefault("time/rollout_sec", []).append(float(rollout_sec))

        # Resolve cutoff strategy (robust for both GRPOTrainer and PSPPOTrainer).
        cutoff_strategy = getattr(self, "cutoff_strategy", "none") or "none"
        if cutoff_strategy == "auto":
            cb = getattr(self, "cutoff_budget", None)
            cutoff_strategy = "psppo" if (cb is not None and float(cb) > 0.0) else "none"
            try:
                self.cutoff_strategy = cutoff_strategy
            except Exception:
                pass

        # If cutoff is disabled, nothing else to do.
        if cutoff_strategy == "none":
            return out

        # Build prompt+completion tensors
        prompt_ids = out["prompt_ids"]
        prompt_mask = out["prompt_mask"]
        completion_ids = out["completion_ids"]
        completion_mask = out["completion_mask"]
        # Use the completion tensors' device for any cutoff-related tensors.
        # (Needed for baseline xi construction when \hat U(t) is skipped.)
        device = completion_mask.device
        # For \hat U(t), we need a binary good/bad split. Use raw rewards if available.
        # Our local GRPOTrainer variant exposes `rewards` in the rollout outputs.
        raw_reward = out.get("rewards", None)
        if raw_reward is None:
            # Fallback (should be avoided): use advantages as a proxy.
            rewards = out.get("advantages", None)
            if rewards is None:
                raise ValueError("Cutoff requires `rewards` (preferred) or `advantages` in the rollout outputs.")
            raw_reward = rewards.detach()


        # --- Top-k token distributions for \hat U(t) ---
        # We compute top-k only up to the *effective* max completion length across this rollout batch
        # (and across ranks when gathering), so we don't waste work on padded tokens.
        T_full = int(completion_mask.size(1))
        T_keep = int(completion_mask.sum(dim=1).max().item())
        if (
            self.cutoff_distributed_gather
            and self.accelerator.num_processes > 1
            and torch.distributed.is_available()
            and torch.distributed.is_initialized()
        ):
            t_keep = torch.tensor([T_keep], device=completion_mask.device, dtype=torch.long)
            torch.distributed.all_reduce(t_keep, op=torch.distributed.ReduceOp.MAX)
            T_keep = int(t_keep.item())
        T_keep = max(1, min(T_keep, T_full))
        # Optional: cap the effective horizon for cutoff design/uhat to reduce max_H_exec.
        if getattr(self, "cutoff_max_H", None) is not None:
            cap = int(self.cutoff_max_H)
            cap = max(1, min(cap, T_full))
            T_keep = min(T_keep, cap)
        self._metrics[mode].setdefault("cutoff/T_keep", []).append(float(T_keep))

        # Always use the truncated completion mask for gathering / estimation.
        completion_mask_keep = completion_mask[:, :T_keep]

        # ------------------------------------------------------------------
        # Baseline cutoff strategies: data-independent xi (skip \hat U(t) estimation)
        # ------------------------------------------------------------------
        if cutoff_strategy in ("fixed", "uniform", "fixed_plus_uniform"):
            # Effective horizon for cutoff design (already capped by cutoff_max_H above).
            T = int(T_keep)
            min_H = int(max(1, getattr(self, "cutoff_min_H", 1)))
            min_H = int(min(min_H, T))

            H0 = int(getattr(self, "cutoff_fixed_h", min_H))
            H0 = int(max(min_H, min(H0, T)))

            # Build xi on the effective horizon, then pad to the full (padded) length.
            if cutoff_strategy == "fixed":
                xi_short = torch.zeros((T,), device=device, dtype=torch.float32)
                xi_short[:H0] = 1.0

            elif cutoff_strategy == "uniform":
                # H ~ Unif{min_H, ..., T}. xi[t] = P(H >= t+1).
                denom = float(max(1, T - min_H + 1))
                idx = torch.arange(T, device=device, dtype=torch.float32)
                xi_short = (T - idx) / denom
                if min_H > 1:
                    xi_short[: (min_H - 1)] = 1.0
                xi_short = xi_short.clamp(min=0.0, max=1.0)

            else:  # fixed_plus_uniform
                # H = H0 + U, U ~ Unif{0..M}, M=floor(frac*(T-H0)).
                frac = float(max(0.0, min(1.0, getattr(self, "cutoff_suffix_frac", 0.25))))
                M = int(frac * max(0, T - H0))
                xi_short = torch.zeros((T,), device=device, dtype=torch.float32)
                xi_short[:H0] = 1.0
                if M > 0:
                    t = torch.arange(H0, min(T, H0 + M), device=device, dtype=torch.float32)
                    xi_short[t.long()] = (float(H0 + M) - t) / float(M + 1)
                xi_short = xi_short.clamp(min=0.0, max=1.0)

            # Pad to full completion length so training_step can assume [B, T_full].
            xi = torch.zeros((T_full,), device=device, dtype=torch.float32)
            xi[:T] = xi_short

            B_local = int(prompt_ids.shape[0])
            out["cutoff_xi"] = xi.unsqueeze(0).expand(B_local, -1)

            # Drop vLLM debug tensors to avoid carrying them into loss computation.
            out.pop("vllm_topk_ids", None)
            out.pop("vllm_topk_probs", None)
            out.pop("vllm_residual_probs", None)

            # Diagnostics
            strat_id = {"fixed": 1.0, "uniform": 2.0, "fixed_plus_uniform": 3.0}[cutoff_strategy]
            self._metrics[mode].setdefault("cutoff/strategy_id", []).append(float(strat_id))
            self._metrics[mode].setdefault("cutoff/expected_tokens", []).append(float(xi_short.sum().item()))
            self._metrics[mode].setdefault("cutoff/fixed_h", []).append(float(H0))
            self._metrics[mode].setdefault("cutoff/suffix_frac", []).append(float(getattr(self, "cutoff_suffix_frac", 0.0)))

            return out

        # PS-PPO: requires a positive budget to design xi from \hat U(t).
        if cutoff_strategy == "psppo":
            if self.cutoff_budget is None or float(self.cutoff_budget) <= 0.0:
                return out

        # Prefer vLLM-provided logprobs (if available) to avoid an extra model forward.
        t1 = time.perf_counter()
        vllm_topk_used = False
        topk_sec = 0.0
        if ("vllm_topk_ids" in out) and ("vllm_topk_probs" in out):
            vllm_topk_used = True
            topk_ids = out["vllm_topk_ids"].to(prompt_ids.device)[:, :T_keep, : self.uhat_topk]
            topk_probs = out["vllm_topk_probs"].to(prompt_ids.device)[:, :T_keep, : self.uhat_topk]
            residual = out.get("vllm_residual_probs", None)
            if residual is not None:
                residual = residual.to(prompt_ids.device)[:, :T_keep]
        else:
            # Build truncated prompt+completion tensors (saves compute vs full padded length)
            completion_ids_keep = completion_ids[:, :T_keep]
            prompt_completion_ids = torch.cat([prompt_ids, completion_ids_keep], dim=1)
            attn = torch.cat([prompt_mask, completion_mask_keep], dim=1)

            # Separate forward pass (no_grad): get top-k probs for completion tokens.
            t_topk0 = time.perf_counter()
            with torch.no_grad():
                topk_ids, topk_probs, residual = self._get_topk_token_probs(
                    model=self.model,
                    input_ids=prompt_completion_ids,
                    attention_mask=attn,
                    logits_to_keep=T_keep,
                    topk=self.uhat_topk,
                    batch_size=prompt_completion_ids.shape[0],
                )
            topk_sec = time.perf_counter() - t_topk0

        self._metrics[mode].setdefault("cutoff/vllm_topk_used", []).append(float(1.0 if vllm_topk_used else 0.0))

        # (Optional) Gather across ranks for per-prompt design.
        t2 = time.perf_counter()
        if self.cutoff_distributed_gather:
            topk_ids_all = self.accelerator.gather(topk_ids)
            topk_probs_all = self.accelerator.gather(topk_probs)
            residual_all = (self.accelerator.gather(residual) if residual is not None else None)
            comp_mask_all = self.accelerator.gather(completion_mask_keep)
            reward_all = self.accelerator.gather(raw_reward)
        else:
            topk_ids_all, topk_probs_all, residual_all = topk_ids, topk_probs, residual
            comp_mask_all = completion_mask_keep
            reward_all = raw_reward

        t3 = time.perf_counter()
        gather_sec = t3 - t2

        # Optionally ignore the merged OTHER bucket.
        residual_for_est = residual_all if (self.cutoff_use_other_bucket and residual_all is not None) else None

        # --- 1) Estimate uhat (optionally per prompt-group) ---
        t_uh = time.perf_counter()
        # NOTE: Uhat estimation can dominate update time when T is large (e.g., 1024).
        # Since our cutoff design already pools timesteps into blocks via `cutoff_block_size`,
        # we estimate Uhat at the same block granularity and repeat within each block.
        # Set `cutoff_block_size=1` to recover the exact per-timestep estimator.
        uhat_block = int(max(1, getattr(self, "cutoff_block_size", 1)))
        if self.cutoff_per_prompt:
            G = int(self.num_generations)
            N_all = int(topk_ids_all.shape[0])
            if G <= 0 or (N_all % G) != 0:
                # Fallback: treat as a single batch.
                uhat_groups = _estimate_uhat_from_topk_blockwise(
                    topk_ids=topk_ids_all,
                    topk_probs=topk_probs_all,
                    residual_probs=residual_for_est,
                    rewards=reward_all,
                    completion_mask=comp_mask_all,
                    block_size=uhat_block,
                    use_other_bucket=self.cutoff_use_other_bucket,
                ).unsqueeze(0)
            else:
                num_groups = N_all // G
                uhat_list = []
                for gi in range(num_groups):
                    sl = slice(gi * G, (gi + 1) * G)
                    uhat_g = _estimate_uhat_from_topk_blockwise(
                        topk_ids=topk_ids_all[sl],
                        topk_probs=topk_probs_all[sl],
                        residual_probs=(residual_for_est[sl] if residual_for_est is not None else None),
                        rewards=reward_all[sl],
                        completion_mask=comp_mask_all[sl],
                        block_size=uhat_block,
                        use_other_bucket=self.cutoff_use_other_bucket,
                    )
                    uhat_list.append(uhat_g)
                uhat_groups = torch.stack(uhat_list, dim=0)  # [num_groups, T_keep]
        else:
            uhat_groups = _estimate_uhat_from_topk_blockwise(
                topk_ids=topk_ids_all,
                topk_probs=topk_probs_all,
                residual_probs=residual_for_est,
                rewards=reward_all,
                completion_mask=comp_mask_all,
                block_size=uhat_block,
                use_other_bucket=self.cutoff_use_other_bucket,
            ).unsqueeze(0)

        uhat_sec = time.perf_counter() - t_uh
        self._metrics[mode].setdefault("time/uhat_sec", []).append(float(uhat_sec))

        # Pad uhat back to the full (padded) completion length so downstream code can assume shape [*, T_full].
        if int(uhat_groups.shape[1]) != T_full:
            uhat_full = torch.zeros((int(uhat_groups.shape[0]), T_full), device=uhat_groups.device, dtype=uhat_groups.dtype)
            uhat_full[:, :T_keep] = uhat_groups
            uhat_groups = uhat_full

        # Timing diagnostics
        uhat_total_sec = time.perf_counter() - t1
        self._metrics[mode].setdefault("time/uhat_topk_sec", []).append(float(topk_sec))
        self._metrics[mode].setdefault("time/uhat_gather_sec", []).append(float(gather_sec))

        # Drop vLLM debug tensors from the batch to avoid carrying them into loss computation.
        out.pop("vllm_topk_ids", None)
        out.pop("vllm_topk_probs", None)
        out.pop("vllm_residual_probs", None)

        # --- 2) Build xi schedule(s) via PAV pooling + budget ---
        t_pav = time.perf_counter()
        xi_list = []
        budget_eff = min(float(self.cutoff_budget), float(T_keep))
        for gi in range(int(uhat_groups.shape[0])):
            # Solve only on the *effective* horizon to avoid allocating budget to padding.
            xi_short = _build_monotone_cutoff_xi_from_weights(
                w_t=uhat_groups[gi, :T_keep],
                budget_B=budget_eff,
                q_min=self.cutoff_q_min,
                block_size=self.cutoff_block_size,
                max_xi=1.0,
                dtype=uhat_groups.dtype,
                device=uhat_groups.device,
            )
            xi_g = torch.zeros((T_full,), device=uhat_groups.device, dtype=uhat_groups.dtype)
            xi_g[:T_keep] = xi_short
            xi_list.append(xi_g)
        xi_groups = torch.stack(xi_list, dim=0)  # [num_groups, T_full]

        pav_sec = time.perf_counter() - t_pav
        self._metrics[mode].setdefault("time/pav_sec", []).append(float(pav_sec))

        # Expand per-group uhat/xi to per-completion arrays.
        # If cutoff_per_prompt=False, num_groups==1 and repeat_interleave is a no-op.
        if self.cutoff_per_prompt and uhat_groups.shape[0] > 1:
            G = int(self.num_generations)
            uhat_all = uhat_groups.repeat_interleave(G, dim=0)
            xi_all = xi_groups.repeat_interleave(G, dim=0)
        else:
            N_all = int(topk_ids_all.shape[0])
            uhat_all = uhat_groups.expand(N_all, -1)
            xi_all = xi_groups.expand(N_all, -1)

        # Slice back to this process's local batch.
        B_local = int(prompt_ids.shape[0])
        if self.cutoff_distributed_gather:
            start = int(self.accelerator.process_index) * B_local
            end = min(start + B_local, int(uhat_all.shape[0]))
            uhat_local = uhat_all[start:end]
            xi_local = xi_all[start:end]
        else:
            uhat_local = uhat_all
            xi_local = xi_all

        out["cutoff_uhat"] = uhat_local
        out["cutoff_xi"] = xi_local

        # Useful diagnostics (average across groups if needed)
        self._metrics[mode].setdefault("cutoff/B", []).append(float(self.cutoff_budget))
        self._metrics[mode].setdefault("cutoff/per_prompt", []).append(float(1.0 if self.cutoff_per_prompt else 0.0))
        expected_tokens = xi_groups.sum(dim=1).mean().item()
        self._metrics[mode].setdefault("cutoff/expected_tokens", []).append(float(expected_tokens))
        self._metrics[mode].setdefault("cutoff/xi_first", []).append(float(xi_groups[:, 0].mean().item()))
        self._metrics[mode].setdefault("cutoff/xi_last", []).append(float(xi_groups[:, -1].mean().item()))

        return out

    def compute_loss(
        self,
        model: Union[PreTrainedModel, nn.Module],
        inputs: dict[str, Union[torch.Tensor, Any]],
        return_outputs: bool = False,
        num_items_in_batch: Optional[int] = None,
    ) -> Union[torch.Tensor, tuple[torch.Tensor, dict[str, Union[torch.Tensor, Any]]]]:
        """Same as GRPOTrainer.compute_loss, with optional per-token weights + custom denominator."""

        # If using Liger kernel, defer to base implementation.
        if getattr(self, "liger_kernel", False):
            return super().compute_loss(model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)

        prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
        completion_ids, completion_mask = inputs["completion_ids"], inputs["completion_mask"]
        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
        logits_to_keep = completion_ids.size(1)

        # Current-policy per-token log-probs
        per_token_logps = self._get_per_token_logps(model, input_ids, attention_mask, logits_to_keep)

        # Reference-policy log-probs
        ref_per_token_logps = inputs.get("ref_per_token_logps")

        # External per-token weights (e.g., 1/xi_t)
        token_weights = inputs.get("cutoff_token_weights", None)
        if token_weights is not None:
            token_weights = token_weights.to(per_token_logps.device)
            if token_weights.dim() == 1:
                token_weights = token_weights.unsqueeze(0).expand_as(per_token_logps)

        # Apply PPO-style ratio objective
        advantages = inputs["advantages"].to(per_token_logps.device)
        old_per_token_logps = inputs.get("old_per_token_logps")
        if old_per_token_logps is None:
            # Fallback: treat current log-probs as the "old" log-probs (ratio=1).
            old_per_token_logps = per_token_logps.detach()
        else:
            old_per_token_logps = old_per_token_logps.to(per_token_logps.device)

        coef_1 = torch.exp(per_token_logps - old_per_token_logps)
        coef_2 = torch.clamp(coef_1, 1 - self.args.epsilon, 1 + self.args.epsilon)
        per_token_loss = -torch.min(coef_1 * advantages.unsqueeze(1), coef_2 * advantages.unsqueeze(1))

        # Optional KL penalty
        if self.beta != 0.0:
            if self.ref_model is not None:
                ref_per_token_logps = self._get_per_token_logps(self.ref_model, input_ids, attention_mask, logits_to_keep)
            else:
                # When ref model is disabled and ref logps not provided, skip KL.
                if ref_per_token_logps is None:
                    ref_per_token_logps = per_token_logps.detach()
            ref_per_token_logps = ref_per_token_logps.to(per_token_logps.device)
            per_token_kl = torch.exp(ref_per_token_logps - per_token_logps) - (ref_per_token_logps - per_token_logps) - 1
            per_token_loss = per_token_loss + self.beta * per_token_kl

            # Metrics
            self._metrics["train"].setdefault("kl", []).append(float((per_token_kl * completion_mask).sum().item() / max(1.0, completion_mask.sum().item())))

        # Apply completion mask and optional token weights
        m = completion_mask.to(per_token_loss.device)
        if token_weights is not None:
            m = m * token_weights

        numerator = (per_token_loss * m).sum()

        # Custom denominator (used to keep loss scaling consistent across cutoff microbatches)
        denom = inputs.get("loss_denom", None)
        if denom is None:
            denom = completion_mask.sum()
        denom = denom.to(per_token_loss.device).clamp(min=1.0)

        loss = numerator / denom

        # Clip ratio metric (rough)
        with torch.no_grad():
            clip_ratio = ((coef_1 > coef_2).float() * completion_mask).sum() / completion_mask.sum().clamp(min=1.0)
        self._metrics["train"].setdefault("clip_ratio", []).append(float(clip_ratio.item()))

        if return_outputs:
            return loss, inputs
        return loss

    def training_step(
        self,
        model: Union[PreTrainedModel, nn.Module],
        inputs: dict[str, Union[torch.Tensor, Any]],
        num_items_in_batch: Optional[int] = None,
    ) -> torch.Tensor:
        """Training step with *true truncation* using a sampled cutoff.

        By default we do a single fwd/bwd per step by truncating the whole batch to
        H_exec = max_i H_i (optionally bucketed). Tokens beyond each trajectory's own
        cutoff H_i are masked out and HT-reweighted by 1/xi_t.

        This avoids the "masking only" issue (we do not run forward/backward past H_exec)
        while keeping implementation simple (no per-H microbatch loops).
        """
        mode = "train"

        # Helper for accurate GPU timing
        def _cuda_sync():
            if torch.cuda.is_available():
                torch.cuda.synchronize()

        # Prepare (may trigger rollout generation). We log this separately from update time.
        _cuda_sync()
        prep_t0 = time.perf_counter()
        inputs = self._prepare_inputs(inputs)
        _cuda_sync()
        prepare_sec = time.perf_counter() - prep_t0

        # Update-only timer (forward+backward+step). This is what should drop with truncation.
        step_t0 = time.perf_counter()

        device = self.accelerator.device
        if torch.cuda.is_available():
            # Track peak memory for (forward + backward) of this micro-step.
            torch.cuda.reset_peak_memory_stats()

        # Standard path if cutoff is disabled
        if getattr(self, "cutoff_strategy", "none") == "none" or ("cutoff_xi" not in inputs):
            _cuda_sync()
            fwd_t0 = time.perf_counter()
            with self.compute_loss_context_manager():
                loss = self.compute_loss(model, inputs, num_items_in_batch=num_items_in_batch)
            _cuda_sync()
            fwd_sec = time.perf_counter() - fwd_t0

            loss = loss / self.args.gradient_accumulation_steps

            _cuda_sync()
            bwd_t0 = time.perf_counter()
            self.accelerator.backward(loss)
            _cuda_sync()
            bwd_sec = time.perf_counter() - bwd_t0

            step_sec = time.perf_counter() - step_t0
            self._metrics[mode].setdefault("time/forward_sec", []).append(float(fwd_sec))
            self._metrics[mode].setdefault("time/backward_sec", []).append(float(bwd_sec))
            self._metrics[mode].setdefault("time/train_step_sec", []).append(float(step_sec))



            if mode == "train":

                self._cum_prepare_inputs_sec = float(getattr(self, "_cum_prepare_inputs_sec", 0.0)) + float(prepare_sec)

                self._cum_train_step_sec = float(getattr(self, "_cum_train_step_sec", 0.0)) + float(step_sec)

                self._cum_train_step_total_sec = float(getattr(self, "_cum_train_step_total_sec", 0.0)) + float(prepare_sec + step_sec)

                self._metrics[mode].setdefault("time/cum_train_step_sec", []).append(float(self._cum_train_step_sec))


            # Token & memory accounting (baseline / no-cutoff)
            bsz = int(inputs["prompt_ids"].shape[0])
            prompt_len_pad = int(inputs["prompt_ids"].shape[1])
            completion_len_pad = int(inputs["completion_ids"].shape[1])
            grad_tokens = inputs["completion_mask"].sum().to(torch.float32)
            bsz_all = self.accelerator.gather(torch.tensor(float(bsz), device=device)).sum().item()
            grad_tokens_total = self.accelerator.gather(grad_tokens).sum().item()
            compute_tokens_total = self.accelerator.gather(torch.tensor(float(completion_len_pad * bsz), device=device)).sum().item()
            compute_seq_tokens_total = self.accelerator.gather(torch.tensor(float((prompt_len_pad + completion_len_pad) * bsz), device=device)).sum().item()

            self._metrics[mode].setdefault("train/grad_tokens_completion_mean", []).append(float(grad_tokens_total / max(1.0, bsz_all)))
            self._metrics[mode].setdefault("train/grad_tokens_completion_sum", []).append(float(grad_tokens_total))
            self._metrics[mode].setdefault("train/compute_tokens_completion_mean", []).append(float(compute_tokens_total / max(1.0, bsz_all)))
            self._metrics[mode].setdefault("train/compute_tokens_completion_sum", []).append(float(compute_tokens_total))
            self._metrics[mode].setdefault("train/compute_seq_len_mean", []).append(float(compute_seq_tokens_total / max(1.0, bsz_all)))
            self._metrics[mode].setdefault("train/compute_seq_tokens_sum", []).append(float(compute_seq_tokens_total))

            self._cum_grad_tokens += float(grad_tokens_total)
            self._cum_compute_tokens += float(compute_tokens_total)
            self._cum_compute_seq_tokens += float(compute_seq_tokens_total)

            if torch.cuda.is_available():
                peak_alloc = torch.cuda.max_memory_allocated() / (1024**2)
                peak_reserv = torch.cuda.max_memory_reserved() / (1024**2)
                alloc_all = self.accelerator.gather(torch.tensor(float(peak_alloc), device=device))
                reserv_all = self.accelerator.gather(torch.tensor(float(peak_reserv), device=device))
                self._metrics[mode].setdefault("train/peak_mem_allocated_mb_mean", []).append(float(alloc_all.mean().item()))
                self._metrics[mode].setdefault("train/peak_mem_allocated_mb_max", []).append(float(alloc_all.max().item()))
                self._metrics[mode].setdefault("train/peak_mem_reserved_mb_mean", []).append(float(reserv_all.mean().item()))
                self._metrics[mode].setdefault("train/peak_mem_reserved_mb_max", []).append(float(reserv_all.max().item()))

            return loss.detach()

        # Cutoff-enabled path
        # NOTE: cutoff_xi may be either
        #   - [T]  : single schedule (same for all completions in the batch), or
        #   - [B,T]: per-completion schedule (e.g., per prompt-group when batch contains multiple prompts).
        xi_in = inputs["cutoff_xi"].to(inputs["completion_ids"].device)
        completion_mask_full = inputs["completion_mask"].to(xi_in.device)
        completion_ids_full = inputs["completion_ids"].to(xi_in.device)

        Bsz = int(completion_ids_full.shape[0])
        T = int(completion_ids_full.shape[1])

        if xi_in.dim() == 1:
            xi = xi_in[:T].unsqueeze(0).expand(Bsz, -1)
        else:
            xi = xi_in[:, :T]
            if xi.shape[0] == 1 and Bsz > 1:
                xi = xi.expand(Bsz, -1)
        xi = xi.clamp(min=0.0, max=1.0)

        # Sample H_i each update (not just each rollout) using the survival schedule.
        # H_i = sum_t 1[xi_{i,t} >= U_i] with U_i ~ Unif[0,1].
        # u = torch.rand((Bsz, 1), device=xi.device)
        # H = (xi >= u).sum(dim=1)
        # H = H.clamp(min=int(self.cutoff_min_H), max=T)
        # Sample H per prompt-group (K completions share one cutoff)
        G = int(self.num_generations)  # K

        if G > 1 and (Bsz % G) == 0:
            num_groups = Bsz // G
            # one u per group, then expand to members
            u_g = torch.rand((num_groups, 1), device=xi.device, dtype=xi.dtype)
            u = u_g.repeat_interleave(G, dim=0)  # [Bsz, 1]
        else:
            # fallback: per-completion
            u = torch.rand((Bsz, 1), device=xi.device, dtype=xi.dtype)

        H = (xi >= u).sum(dim=1).to(torch.long)
        H = H.clamp(min=int(self.cutoff_min_H), max=T)
        if getattr(self, "cutoff_max_H", None) is not None:
            cap = int(self.cutoff_max_H)
            cap = max(int(self.cutoff_min_H), min(cap, T))
            H = H.clamp(max=cap)


        # Bucketize to stabilize compute (we execute up to max bucketed H).
        if int(self.cutoff_bucket_size) > 1:
            bs = int(self.cutoff_bucket_size)
            H_bucket = ((H + (bs - 1)) // bs) * bs
        else:
            H_bucket = H
        H_bucket = H_bucket.clamp(min=int(self.cutoff_min_H), max=T)

        # Denominator fixed to full completion token count (per process) for consistent scaling.
        # NOTE: do NOT normalize by a random, H-dependent token count if you care about unbiasedness.
        denom_total = completion_mask_full.sum().float().clamp(min=1.0)

        # For logging: included completion tokens (grad) and executed tokens (compute)
        t_idx = torch.arange(T, device=xi.device)
        cut_full = (t_idx.unsqueeze(0) < H.unsqueeze(1)).to(completion_mask_full.dtype)
        included_tokens = (completion_mask_full * cut_full).sum().float()

        # Execute a single truncation length for the whole batch: max(H_bucket)
        H_exec = int(H_bucket.max().item())
        H_exec = max(1, min(H_exec, T))
        # Token accounting (all-process totals)
        prompt_len_pad = int(inputs["prompt_ids"].shape[1])
        bsz_local_t = torch.tensor(float(Bsz), device=device)
        bsz_all = self.accelerator.gather(bsz_local_t).sum().item()
        grad_tokens_total = self.accelerator.gather(included_tokens).sum().item()
        compute_tokens_local = torch.tensor(float(H_exec * Bsz), device=device)
        compute_seq_tokens_local = torch.tensor(float((prompt_len_pad + H_exec) * Bsz), device=device)
        compute_tokens_total = self.accelerator.gather(compute_tokens_local).sum().item()
        compute_seq_tokens_total = self.accelerator.gather(compute_seq_tokens_local).sum().item()

        self._metrics[mode].setdefault("train/grad_tokens_completion_mean", []).append(float(grad_tokens_total / max(1.0, bsz_all)))
        self._metrics[mode].setdefault("train/grad_tokens_completion_sum", []).append(float(grad_tokens_total))
        self._metrics[mode].setdefault("train/compute_tokens_completion_mean", []).append(float(compute_tokens_total / max(1.0, bsz_all)))
        self._metrics[mode].setdefault("train/compute_tokens_completion_sum", []).append(float(compute_tokens_total))
        self._metrics[mode].setdefault("train/compute_seq_len_mean", []).append(float(compute_seq_tokens_total / max(1.0, bsz_all)))
        self._metrics[mode].setdefault("train/compute_seq_tokens_sum", []).append(float(compute_seq_tokens_total))

        self._cum_grad_tokens += grad_tokens_total
        self._cum_compute_tokens += compute_tokens_total
        self._cum_compute_seq_tokens += compute_seq_tokens_total

        # Cutoff stats
        H_sum_total = self.accelerator.gather(H.float().sum()).sum().item()
        H_mean = H_sum_total / max(1.0, bsz_all)
        H_exec_all = self.accelerator.gather(torch.tensor(float(H_exec), device=device))
        self._metrics[mode].setdefault("cutoff/mean_H", []).append(float(H_mean))
        self._metrics[mode].setdefault("cutoff/max_H_exec", []).append(float(H_exec_all.max().item()))

        # Truncate tensors to the executed horizon (true compute saving)
        comp_ids = completion_ids_full[:, :H_exec]
        comp_mask = completion_mask_full[:, :H_exec]
        # NOTE: `old_per_token_logps` can be None depending on the generation path.
        # If it's missing, we pass None through; `compute_loss` will fall back to
        # `per_token_logps.detach()` (ratio=1 for that update).
        old_logps_full = inputs.get("old_per_token_logps")
        old_logps = None
        if old_logps_full is not None:
            old_logps = old_logps_full.to(xi.device)[:, :H_exec]
        ref_logps = inputs.get("ref_per_token_logps")
        if ref_logps is not None:
            ref_logps = ref_logps.to(xi.device)[:, :H_exec]

        # Build HT weights: 1/xi_t for t<=H_i, else 0. (We keep EOS mask separate.)
        t_exec = torch.arange(H_exec, device=xi.device)
        cut_exec = (t_exec.unsqueeze(0) < H.unsqueeze(1)).to(comp_mask.dtype)
        inv_xi_exec = (1.0 / xi[:, :H_exec].clamp(min=float(self.cutoff_q_min))).to(comp_mask.dtype)
        token_weights = inv_xi_exec * cut_exec

        sub = {
            "prompt_ids": inputs["prompt_ids"].to(xi.device),
            "prompt_mask": inputs["prompt_mask"].to(xi.device),
            "completion_ids": comp_ids,
            "completion_mask": comp_mask,
            "advantages": inputs["advantages"].to(xi.device),
            "old_per_token_logps": old_logps,
            "ref_per_token_logps": ref_logps,
            "cutoff_token_weights": token_weights,
            "loss_denom": denom_total,
        }

        _cuda_sync()
        fwd_t0 = time.perf_counter()
        with self.compute_loss_context_manager():
            loss = self.compute_loss(model, sub, num_items_in_batch=num_items_in_batch)
        _cuda_sync()
        fwd_sec = time.perf_counter() - fwd_t0

        loss = loss / self.args.gradient_accumulation_steps

        _cuda_sync()
        bwd_t0 = time.perf_counter()
        self.accelerator.backward(loss)
        _cuda_sync()
        bwd_sec = time.perf_counter() - bwd_t0

        step_sec = time.perf_counter() - step_t0
        self._metrics[mode].setdefault("time/forward_sec", []).append(float(fwd_sec))
        self._metrics[mode].setdefault("time/backward_sec", []).append(float(bwd_sec))
        self._metrics[mode].setdefault("time/train_step_sec", []).append(float(step_sec))

        self._metrics[mode].setdefault("time/prepare_inputs_sec", []).append(float(prepare_sec))

        if mode == "train":

            self._cum_prepare_inputs_sec = float(getattr(self, "_cum_prepare_inputs_sec", 0.0)) + float(prepare_sec)

            self._cum_train_step_sec = float(getattr(self, "_cum_train_step_sec", 0.0)) + float(step_sec)

            self._cum_train_step_total_sec = float(getattr(self, "_cum_train_step_total_sec", 0.0)) + float(prepare_sec + step_sec)

            self._metrics[mode].setdefault("time/cum_train_step_sec", []).append(float(self._cum_train_step_sec))


        # Peak GPU memory during this step (reset at step start).
        if torch.cuda.is_available():
            peak_alloc_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
            peak_reserved_mb = torch.cuda.max_memory_reserved() / (1024 ** 2)
            peak_alloc_t = torch.tensor(float(peak_alloc_mb), device=device, dtype=torch.float32)
            peak_reserved_t = torch.tensor(float(peak_reserved_mb), device=device, dtype=torch.float32)
            alloc_all = self.accelerator.gather(peak_alloc_t)
            reserved_all = self.accelerator.gather(peak_reserved_t)
            self._metrics[mode].setdefault("train/peak_mem_allocated_mb_mean", []).append(float(alloc_all.mean().item()))
            self._metrics[mode].setdefault("train/peak_mem_allocated_mb_max", []).append(float(alloc_all.max().item()))
            self._metrics[mode].setdefault("train/peak_mem_reserved_mb_mean", []).append(float(reserved_all.mean().item()))
            self._metrics[mode].setdefault("train/peak_mem_reserved_mb_max", []).append(float(reserved_all.max().item()))

        return loss.detach()
