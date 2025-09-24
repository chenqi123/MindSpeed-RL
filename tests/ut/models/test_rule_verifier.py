# coding=utf-8
# Copyright (c) 2025, HUAWEI CORPORATION. All rights reserved.

import re
from unittest.mock import Mock, patch, MagicMock
import pytest
import torch

from mindspeed_rl.models.rule_verifier import (
    GlobalProcessPool,
    compute_verifier_score,
    verifier,
    base_acc_worker,
    base_acc_subprocess,
    new_format_and_acc,
    base_model_accuracy_reward,
    accuracy_reward_for_dapo,
    new_acc,
    math_17k_accuracy_reward,
    ppo_accuracy_reward,
    acc_worker,
    acc_subprocess,
    accuracy_reward,
    _validate_response_structure,
    strict_format_worker,
    strict_format_subprocess,
    strict_format_reward,
    format_reward,
    reasoning_steps_reward,
    math_format_reward,
    math_acc_reward,
    math_compute_score,
    math_format_and_acc_score
)
from tests.test_tools.dist_test import DistributedTest


class TestRuleVerifier(DistributedTest):
    world_size = 1
    is_dist_test = False

    def setUp(self):
        if hasattr(GlobalProcessPool, '_instance'):
            GlobalProcessPool._instance = None

    def test_global_process_pool_singleton(self):
        instance1 = GlobalProcessPool.get_instance()
        instance2 = GlobalProcessPool.get_instance()
        
        assert instance1 is instance2
        assert isinstance(instance1, GlobalProcessPool)

    @patch('mindspeed_rl.models.rule_verifier.Loggers')
    @patch('mindspeed_rl.models.rule_verifier.accuracy_reward')
    def test_verifier_function(self, mock_accuracy_reward, mock_loggers):
        mock_config = Mock()
        mock_config.verifier_function = ["acc", "format"]
        mock_config.verifier_weight = [1.0, 0.5]
        
        mock_accuracy_reward.return_value = [0.8, 0.9]
        
        responses = ["response1", "response2"]
        data = {"labels": ["label1", "label2"]}
        
        rewards, metrics = verifier(responses, data, mock_config)

        assert len(rewards) == 2
        assert "acc_rewards/mean" in metrics
        mock_accuracy_reward.assert_called_once_with(sequences=responses, answers=data["labels"])

    def test_base_acc_worker(self):
        sequence = "<think>some thought</think><answer>\\boxed{42}</answer>"
        answer = "42"
        
        with patch('mindspeed_rl.models.rule_verifier._validate_response_structure', return_value=True):
            with patch('mindspeed_rl.models.rule_verifier.extract_answer', return_value="42"):
                with patch('mindspeed_rl.models.rule_verifier.math_equal', return_value=True):
                    result = base_acc_worker(sequence, answer)
                    assert result == 1.0
        
        with patch('mindspeed_rl.models.rule_verifier._validate_response_structure', return_value=False):
            result = base_acc_worker(sequence, answer)
            assert result == 0.0

    @patch('mindspeed_rl.models.rule_verifier.global_executor')
    def test_base_acc_subprocess(self, mock_global_executor):
        mock_future = Mock()
        mock_future.result.return_value = 1.0
        mock_global_executor.submit.return_value = mock_future
        
        result = base_acc_subprocess("prediction", "reference")
        assert result == 1.0
        
        mock_future.result.side_effect = TimeoutError()
        result = base_acc_subprocess("prediction", "reference")
        assert result == 0.0

    def test_new_format_and_acc(self):
        sequence = "<think>some thought</think><answer>\\boxed{42}</answer>"
        answer = "42"
        
        with patch('mindspeed_rl.models.rule_verifier.extract_boxed_content', return_value="42"):
            with patch('mindspeed_rl.models.rule_verifier.grade_answer', return_value=True):
                result = new_format_and_acc(sequence, answer)
                assert result == 1.0
        
        sequence = "incorrect format"
        result = new_format_and_acc(sequence, answer)
        assert result == 0.0

    def test_base_model_accuracy_reward(self):
        sequences = [
            "<think>some thought</think><answer>\\boxed{42}</answer>",
            "<think>some thought</think><answer>\\boxed{43}</answer>"
        ]
        answers = ["42", "44"]
        
        with patch('mindspeed_rl.models.rule_verifier.new_format_and_acc', side_effect=[1.0, 0.0]):
            scores = base_model_accuracy_reward(sequences, answers)
            assert scores == [1.0, 0.0]

    def test_accuracy_reward_for_dapo(self):
        sequences = ["response1", "response2"]
        answers = ["answer1", "answer2"]
        
        with patch('mindspeed_rl.models.rule_verifier.compute_score', side_effect=[1.0, 0.5]):
            scores = accuracy_reward_for_dapo(sequences, answers)
            assert scores == [1.0, 0.5]

    def test_new_acc(self):
        sequence = "<think>some thought</think><answer>\\boxed{42}</answer>"
        answer = "42"
        
        with patch('mindspeed_rl.models.rule_verifier.extract_boxed_content', return_value="42"):
            with patch('mindspeed_rl.models.rule_verifier.grade_answer', return_value=True):
                result = new_acc(sequence, answer)
                assert result == 1.0
        
        with patch('mindspeed_rl.models.rule_verifier.extract_boxed_content', return_value="43"):
            with patch('mindspeed_rl.models.rule_verifier.grade_answer', return_value=False):
                result = new_acc(sequence, answer)
                assert result == 0.0

    def test_math_17k_accuracy_reward(self):
        sequences = ["response1", "response2"]
        answers = ["answer1", "answer2"]
        
        with patch('mindspeed_rl.models.rule_verifier.new_acc', side_effect=[1.0, 0.0]):
            scores = math_17k_accuracy_reward(sequences, answers)
            assert scores == [1.0, 0.0]

    def test_ppo_accuracy_reward(self):
        sequences = ["response1", "response2"]
        answers = ["answer1", "answer2"]
        
        with patch('mindspeed_rl.models.rule_verifier.math_acc_reward', side_effect=[1.0, 0.5]):
            scores = ppo_accuracy_reward(sequences, answers)
            assert scores == [1.0, 0.5]

    def test_acc_worker(self):
        sequence = "<|im_start|>assistant\\boxed{42}</s>"
        answer = "42"
        
        with patch('mindspeed_rl.models.rule_verifier.extract_answer', return_value="42"):
            with patch('mindspeed_rl.models.rule_verifier.math_equal', return_value=True):
                result = acc_worker(sequence, answer)
                assert result == 1.0
        
        with patch('mindspeed_rl.models.rule_verifier.extract_answer', return_value="43"):
            with patch('mindspeed_rl.models.rule_verifier.math_equal', return_value=False):
                result = acc_worker(sequence, answer)
                assert result == -0.5
        
        sequence = "<|im_start|>assistant42</s>"
        result = acc_worker(sequence, answer)
        assert result == -1.0

    @patch('mindspeed_rl.models.rule_verifier.global_executor')
    def test_acc_subprocess(self, mock_global_executor):
        mock_future = Mock()
        mock_future.result.return_value = 1.0
        mock_global_executor.submit.return_value = mock_future
        
        result = acc_subprocess("prediction", "reference")
        assert result == 1.0
        
        mock_future.result.side_effect = TimeoutError()
        result = acc_subprocess("prediction", "reference")
        assert result == 0.0

    @patch('mindspeed_rl.models.rule_verifier.acc_subprocess')
    def test_accuracy_reward(self, mock_acc_subprocess):
        sequences = ["response1", "response2"]
        answers = ["answer1", "answer2"]
        
        mock_acc_subprocess.side_effect = [1.0, 0.5]
        
        scores = accuracy_reward(sequences, answers)
        assert scores == [1.0, 0.5]
        assert mock_acc_subprocess.call_count == 2

    def test_validate_response_structure(self):
        correct_sequence = "<think>some thought</think><answer>\\boxed{42}</answer>"
        result = _validate_response_structure(correct_sequence)
        assert result is True
        
        incorrect_sequence = "<think>some thought</think>"
        result = _validate_response_structure(incorrect_sequence)
        assert result is False
        
        wrong_order_sequence = "<answer>\\boxed{42}</answer><think>some thought</think>"
        result = _validate_response_structure(wrong_order_sequence)
        assert result is False

    def test_strict_format_worker(self):
        sequence = "<think>some thought</think><answer>\\boxed{42}</answer>"
        
        with patch('mindspeed_rl.models.rule_verifier._validate_response_structure', return_value=True):
            result = strict_format_worker(sequence)
            assert result == 1.0
        
        with patch('mindspeed_rl.models.rule_verifier._validate_response_structure', return_value=False):
            result = strict_format_worker(sequence)
            assert result == -0.5

    @patch('mindspeed_rl.models.rule_verifier.global_executor')
    def test_strict_format_subprocess(self, mock_global_executor):
        mock_future = Mock()
        mock_future.result.return_value = 1.0
        mock_global_executor.submit.return_value = mock_future
        
        result = strict_format_subprocess("prediction")
        assert result == 1.0
        
        mock_future.result.side_effect = TimeoutError()
        result = strict_format_subprocess("prediction")
        assert result == 0.0

    @patch('mindspeed_rl.models.rule_verifier.strict_format_subprocess')
    def test_strict_format_reward(self, mock_strict_format_subprocess):
        """测试strict_format_reward函数"""
        sequences = ["response1", "response2"]
        
        mock_strict_format_subprocess.side_effect = [1.0, -0.5]
        
        scores = strict_format_reward(sequences)
        assert scores == [1.0, -0.5]
        assert mock_strict_format_subprocess.call_count == 2

    def test_format_reward(self):
        correct_sequence = "<think>some thought</think><answer>some answer</answer>"
        scores = format_reward([correct_sequence])
        assert scores == [1.0]
        
        incorrect_sequence = "incorrect format"
        scores = format_reward([incorrect_sequence])
        assert scores == [0.0]
        
        sequences = [correct_sequence, incorrect_sequence]
        scores = format_reward(sequences)
        assert scores == [1.0, 0.0]

    def test_reasoning_steps_reward(self):
        sequence_with_steps = "First, step 1. Second, step 2. Next, step 3. Finally, step 4."
        scores = reasoning_steps_reward([sequence_with_steps])
        assert scores[0] > 0.5
        
        sequence_without_steps = "Just a simple answer."
        scores = reasoning_steps_reward([sequence_without_steps])
        assert scores[0] == 0.0

    def test_math_format_reward(self):
        correct_sequence = "<think>some thought</think>\\boxed{42}"
        result = math_format_reward(correct_sequence)
        assert result == 1.0
        
        incorrect_sequence = "incorrect format"
        result = math_format_reward(incorrect_sequence)
        assert result == 0.0

    def test_math_acc_reward(self):
        sequence = "\\boxed{42}"
        ground_truth = "42"
        
        with patch('mindspeed_rl.models.rule_verifier.extract_boxed_content', return_value="42"):
            with patch('mindspeed_rl.models.rule_verifier.grade_answer', return_value=True):
                result = math_acc_reward(sequence, ground_truth)
                assert result == 1.0
        
        with patch('mindspeed_rl.models.rule_verifier.extract_boxed_content', return_value="43"):
            with patch('mindspeed_rl.models.rule_verifier.grade_answer', return_value=False):
                result = math_acc_reward(sequence, ground_truth)
                assert result == 0.0

    def test_math_compute_score(self):
        sequence = "\\boxed{42}"
        ground_truth = "42"
        
        with patch('mindspeed_rl.models.rule_verifier.math_acc_reward', return_value=1.0):
            with patch('mindspeed_rl.models.rule_verifier.math_format_reward', return_value=1.0):
                result = math_compute_score(sequence, ground_truth)
                assert result == 0.9 * 1.0 + 0.1 * 1.0
