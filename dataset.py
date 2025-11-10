import logging
import random

import datasets
import datasets.distributed
from torch.utils.data import DataLoader, DistributedSampler
from transformers import AutoTokenizer
from transformers.data.data_collator import DataCollatorForLanguageModeling

from collator import MLMDataCollatorWithFlattening
from distributed_config import DistributedConfig


logger = logging.getLogger(__name__)


def infinite_dataloader(dataloader, dataset_or_sampler):
    """Create an infinite iterator that automatically restarts at the end of each epoch.

    Args:
        dataloader: The DataLoader to loop through.
        dataset_or_sampler: The dataset or sampler to set epochs for.
    """
    epoch = 0
    while True:
        dataset_or_sampler.set_epoch(epoch)  # Update epoch for proper shuffling
        for batch in dataloader:
            yield batch
        epoch += 1  # Increment epoch counter after completing one full pass


def create_dataloader(
    distributed_config: DistributedConfig,
    tokenizer_name: str,
    load_dataset_kwargs: dict,
    micro_batch_size: int,
    num_workers: int,
    max_seq_length: int = 1024,
    seed: int = 42,
    use_sequence_packing: bool = False,
    sequence_packing_pad_to_multiple_of: int | None = None,
    buffer_size: int = 10_000,
    use_lazy_tokenization: bool = True,
    is_finite: bool = False,
):
    """Create a dataloader for the dataset.

    Args:
        distributed_config: The distributed configuration.
        tokenizer_name: The name of the tokenizer to pull from the HuggingFace Hub.
        load_dataset_kwargs: Keyword arguments to pass to `load_dataset` for the train dataset.
        micro_batch_size: The batch size per device.
        num_workers: The number of workers to use for the dataloader.
        max_seq_length: The maximum length of the protein sequences.
        seed: The seed to use for the distributed sampler and data collator.
        use_sequence_packing: Whether to use sequence packing.
        sequence_packing_pad_to_multiple_of: The padding to use for the sequence packing collator, for fp8 support.
        buffer_size: The buffer size to use for the distributed sampler.
        use_lazy_tokenization: Whether to use datasets.set_transform for tokenization if the dataset is a
            non-streaming datasets.Dataset. Defaults to True.

    Returns:
        A dataloader that just infinitely loops over the dataset.
    """

    #logger.info(f"Loading dataset with kwargs: {load_dataset_kwargs}")
    dataset = datasets.load_dataset(**load_dataset_kwargs)
    #logger.info(f"Loaded dataset: {dataset}")

    if isinstance(dataset, datasets.IterableDataset):
        dataset = datasets.distributed.split_dataset_by_node(
            dataset,
            rank=distributed_config.rank,
            world_size=distributed_config.world_size,
        )
        dataset = dataset.shuffle(seed=42, buffer_size=buffer_size)
        sampler = None
    else:
        # print(f"Creating distributed sampler for rank {distributed_config.rank} and world size {distributed_config.world_size}")
        sampler = DistributedSampler(
            dataset,
            rank=distributed_config.rank,
            num_replicas=distributed_config.world_size,
            seed=seed,
        )

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    def tokenize_function(examples):
        """
        Tokenize protein sequences with random cropping and conditional EOS.
        - If a sequence is longer than (max_seq_length - 2), a random crop is taken, and NO EOS token is added.
        - Otherwise, the full sequence is used, and an EOS token IS added.
        A BOS token is always added at the beginning.
        """
        bos_token_id = tokenizer.cls_token_id
        eos_token_id = tokenizer.eos_token_id
        
        all_input_ids = []

        for sequence in examples["sequence"]:
            # Tokenize the sequence without adding any special tokens automatically.
            token_ids = tokenizer.encode(sequence, add_special_tokens=False)

            # A sequence is considered "too long" if it can't fit with both BOS and EOS tokens.
            if len(token_ids) > max_seq_length - 2:
                # The sequence needs to be cropped. It will have one BOS token, and the rest are protein tokens.
                crop_len = max_seq_length - 1
                
                # Select a random start index for the crop.
                start_index = random.randint(0, len(token_ids) - crop_len)
                cropped_ids = token_ids[start_index : start_index + crop_len]
                
                # Final sequence has BOS but no EOS.
                final_ids = [bos_token_id] + cropped_ids
            else:
                # Sequence fits with both BOS and EOS. No cropping needed.
                final_ids = [bos_token_id] + token_ids + [eos_token_id]
            
            all_input_ids.append(final_ids)
        
        # The data collator will handle padding and creating the attention mask.
        return {"input_ids": all_input_ids}

    if isinstance(dataset, datasets.Dataset) and use_lazy_tokenization:
        # Using dataset.map on a non-streaming dataset will automatically perform and cache the transform, which can
        # trigger an expensive tokenization.
        tokenized_dataset = dataset.with_transform(tokenize_function)

    else:
        tokenized_dataset = dataset.map(
            tokenize_function,
            batched=True,
            remove_columns=dataset.column_names,
        )

    if use_sequence_packing:
        data_collator = MLMDataCollatorWithFlattening(
            tokenizer=tokenizer,
            mlm_probability=0.15,
            pad_to_multiple_of=sequence_packing_pad_to_multiple_of,
            seed=seed,
        )
    else:
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=tokenizer,
            mlm_probability=0.15,
            pad_to_multiple_of=max_seq_length,
            seed=seed,
        )

    train_dataloader = DataLoader(
        tokenized_dataset,
        sampler=sampler,
        batch_size=micro_batch_size,
        collate_fn=data_collator,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True,
        drop_last=True,
    )

    # Create the infinite iterator
    train_iterator = infinite_dataloader(
        train_dataloader, dataset if sampler is None else sampler
    )

    if is_finite:
        return train_dataloader

    # print(f"Dataset outputted on rank {distributed_config.rank}")
    return train_iterator