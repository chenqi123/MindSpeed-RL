import importlib.util
from pathlib import Path

import pytest
import torch
from torch import distributed as dist
from tensordict import TensorDict
from unittest.mock import patch, MagicMock

from tests.test_tools.dist_test import DistributedTest
from verl_npu.utils.seqlen_balancing import (
    SeqlenBalancingPatch,
    ceildiv,
    roundup_divisible,
    heapq_partition,
    heapq_partition_with_max,
    get_seqlen_balanced_partitions,
)


def create_dummy_batch(bsz, seq_len, seq_len_effective=None):
    """创建一个 dummy batch，支持不同 padding"""
    attention_mask = torch.ones(bsz, seq_len, dtype=torch.long)
    batch = TensorDict({"attention_mask": attention_mask}, batch_size=[bsz])
    if seq_len_effective:
        for i, seqlen in enumerate(seq_len_effective):
            batch["attention_mask"][i, seqlen:] = 0
    return batch


class TestRearrangeMicroBatchesUnit(DistributedTest):
    world_size = 1
    is_dist_test = False

    @pytest.fixture(autouse=True)
    def setup_method(self):
        self.mock_ceildiv = patch("verl_npu.utils.seqlen_balancing.ceildiv").start()
        self.mock_roundup = patch("verl_npu.utils.seqlen_balancing.roundup_divisible").start()
        self.mock_partition = patch("verl_npu.utils.seqlen_balancing.get_seqlen_balanced_partitions").start()
        self.mock_dist_init = patch("torch.distributed.is_initialized").start()
        self.mock_all_reduce = patch("torch.distributed.all_reduce").start()

    def teardown_method(self):
        patch.stopall()

    def test_max_token_len_validation(self):
        batch = create_dummy_batch(bsz=4, seq_len=1024)
        with pytest.raises(AssertionError, match="max_token_len must be greater than the sequence length"):
            SeqlenBalancingPatch.rearrange_micro_batches(
                batch=batch,
                max_token_len=512
            )

    def test_normal_split_control_flow(self):
        seq_len_effective = [100, 200, 150, 50, 300, 250, 100, 50]
        batch = create_dummy_batch(bsz=8, seq_len=512, seq_len_effective=seq_len_effective)

        self.mock_ceildiv.return_value = 2
        self.mock_partition.return_value = [[2, 4, 6, 7], [0, 1, 3, 5]]

        micro_batches, micro_bsz_idx = SeqlenBalancingPatch.rearrange_micro_batches(
            batch=batch,
            max_token_len=1000
        )

        assert micro_bsz_idx == [[2, 4, 6, 7], [0, 1, 3, 5]]
        self.mock_partition.assert_called_once_with(
            seq_len_effective,
            2,
            equal_size=False,
            max_token_len=1000
        )
        assert len(micro_batches) == 2

    def test_min_num_micro_batch_enforced(self):
        seq_len_effective = [100, 200, 150, 50, 300, 250, 100, 50]
        batch = create_dummy_batch(bsz=8, seq_len=512, seq_len_effective=seq_len_effective)

        self.mock_ceildiv.return_value = 2
        self.mock_partition.return_value = [[4], [5, 7], [0, 1], [2, 3, 6]]

        micro_batches, micro_bsz_idx = SeqlenBalancingPatch.rearrange_micro_batches(
            batch=batch,
            max_token_len=1000,
            min_num_micro_batch=4
        )

        assert micro_bsz_idx == [[4], [5, 7], [0, 1], [2, 3, 6]]
        self.mock_partition.assert_called_once_with(
            seq_len_effective, 4, equal_size=False, max_token_len=1000
        )
        assert len(micro_batches) == 4

    def test_same_micro_num_in_dp_true(self):
        self.mock_dist_init.return_value = True
        seq_len_effective = [100, 200, 150, 50, 300, 250, 100, 50]
        batch = create_dummy_batch(bsz=8, seq_len=512, seq_len_effective=seq_len_effective)

        self.mock_ceildiv.return_value = 2
        self.mock_partition.return_value = [[4], [5, 7], [0, 1], [2, 3, 6]]
        mock_tensor = MagicMock()
        mock_tensor.cpu.return_value.item.return_value = 4

        with patch("torch.tensor", return_value=mock_tensor):
            result = SeqlenBalancingPatch.rearrange_micro_batches(
                batch=batch,
                max_token_len=1500,
                dp_group="dummy_group",
                same_micro_num_in_dp=True
            )

            self.mock_all_reduce.assert_called_once_with(
                mock_tensor, op=dist.ReduceOp.MAX, group="dummy_group"
            )

            self.mock_partition.assert_called_once_with(
                seq_len_effective,
                4,
                equal_size=False,
                max_token_len=1500
            )

    def test_same_micro_num_in_dp_false_no_all_reduce(self):
        seq_len_effective = [100, 200, 150, 50, 300, 250, 100, 50]
        batch = create_dummy_batch(bsz=8, seq_len=512, seq_len_effective=seq_len_effective)
        self.mock_ceildiv.return_value = 2
        self.mock_partition.return_value = [[2, 4, 6, 7], [0, 1, 3, 5]]

        SeqlenBalancingPatch.rearrange_micro_batches(
            batch=batch,
            max_token_len=1000,
            dp_group="dummy",
            same_micro_num_in_dp=False
        )

        self.mock_all_reduce.assert_not_called()

    def test_num_batches_divided_by_aligned(self):
        seq_len_effective = [100, 200, 150, 50, 300, 250, 100, 50]
        batch = create_dummy_batch(bsz=8, seq_len=512, seq_len_effective=seq_len_effective)

        self.mock_ceildiv.return_value = 4
        self.mock_roundup.return_value = 6
        self.mock_partition.return_value = [[2], [1], [6, 7], [5], [4], [0, 3]]

        SeqlenBalancingPatch.rearrange_micro_batches(
            batch=batch,
            max_token_len=1000,
            num_batches_divided_by=3
        )

        self.mock_roundup.assert_called_once_with(4, 3)
        self.mock_partition.assert_called_once_with(
            seq_len_effective, 6, equal_size=False, max_token_len=1000
        )

    def test_dynamic_bsz_balance_disabled_no_sort(self):
        seq_len_effective = [100, 200, 150, 50, 300, 250, 100, 50]
        batch = create_dummy_batch(bsz=8, seq_len=512, seq_len_effective=seq_len_effective)

        self.mock_ceildiv.return_value = 2
        self.mock_partition.return_value = [[2, 4, 6, 7], [0, 1, 3, 5]]

        with patch("builtins.sorted") as mock_sorted:
            micro_batches, micro_bsz_idx = SeqlenBalancingPatch.rearrange_micro_batches(
                batch=batch,
                max_token_len=1000,
                use_dynamic_bsz_balance=False
            )
            mock_sorted.assert_not_called()

        assert micro_bsz_idx == [[2, 4, 6, 7], [0, 1, 3, 5]]


class TestSeqlenBalancingUtils(DistributedTest):
    world_size = 1
    is_dist_test = False

    @pytest.mark.parametrize("a,b,expected", [
        (5, 2, 3),
        (6, 3, 2),
        (7, 3, 3),
        (1, 10, 1),
        (0, 5, 0),
        (10, 1, 10),
    ])
    def test_ceildiv(self, a, b, expected):
        assert ceildiv(a, b) == expected

    @pytest.mark.parametrize("a,b,expected", [
        (5, 4, 8),
        (7, 4, 8),
        (8, 4, 8),
        (9, 4, 12),
        (10, 3, 12),
        (6, 3, 6),
    ])
    def test_roundup_divisible(self, a, b, expected):
        assert roundup_divisible(a, b) == expected

    def test_heapq_partition_equal_size(self):
        seqlens = [100, 200, 50, 150, 300, 100]
        k = 3
        partitions = heapq_partition(seqlens, k, equal_size=True)
        assert len(partitions) == k
        expected_size = len(seqlens) // k
        for p in partitions:
            assert len(p) == expected_size

        assert sorted(sum(partitions, [])) == list(range(len(seqlens)))

    def test_heapq_partition_not_equal_size(self):
        seqlens = [300, 250, 200, 150, 100, 50]
        partitions = heapq_partition(seqlens, k_partitions=3, equal_size=False)
        assert len(partitions) == 3
        sums = [sum(seqlens[i] for i in p) for p in partitions]
        assert max(sums) - min(sums) <= 300

    def test_heapq_partition_with_max(self):
        seqlens = [300, 250, 200, 150, 100, 50]
        max_token_len = 400
        partitions = heapq_partition_with_max(
            seqlens, k_partitions=10, max_token_len=max_token_len)

        for p in partitions:
            total = sum(seqlens[i] for i in p)
            assert total <= max_token_len, f"Partition {p} exceeds max_token_len"

        assert sorted(sum(partitions, [])) == list(range(len(seqlens)))

    def test_get_seqlen_balanced_partitions_normal(self):
        seqlens = [100, 200, 50, 150]
        partitions = get_seqlen_balanced_partitions(seqlens, k_partitions=2, equal_size=False)
        assert len(partitions) == 2
        assert all(isinstance(p, list) for p in partitions)
        assert sorted(sum(partitions, [])) == list(range(4))

    def test_get_seqlen_balanced_partitions_equal_size(self):
        seqlens = [10, 20, 30, 40]
        partitions = get_seqlen_balanced_partitions(seqlens, k_partitions=2, equal_size=True)
        for p in partitions:
            assert len(p) == 2

    def test_get_seqlen_balanced_partitions_too_many_partitions(self):
        with pytest.raises(AssertionError):
            get_seqlen_balanced_partitions([10, 20], k_partitions=3, equal_size=False)

    @patch("torch.distributed.is_initialized", return_value=True)
    @patch("torch.distributed.all_reduce")
    def test_get_seqlen_balanced_partitions_with_max_and_dist(self, mock_all_reduce, mock_is_initialized):

        seqlens = [300, 250, 200, 150]
        with patch("torch.tensor", return_value=torch.tensor(3)):
            partitions = get_seqlen_balanced_partitions(
                seqlens, k_partitions=2, equal_size=False, max_token_len=400
            )
        mock_all_reduce.assert_called()
        for p in partitions:
            total = sum(seqlens[i] for i in p)
            assert total <= 400