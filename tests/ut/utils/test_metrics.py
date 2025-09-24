# coding=utf-8
# Copyright (c) 2025, HUAWEI CORPORATION. All rights reserved.

import pytest
import numpy as np
import torch

from mindspeed_rl.utils.metrics import Metric

from tests.test_tools.dist_test import DistributedTest


class TestMetrics(DistributedTest):
    world_size = 1
    is_dist_test = False

    def test_metric_initialization(self):
        # Test metric initialization
        metric = Metric()
        assert isinstance(metric.metric, dict)
        assert len(metric.metric) == 0

    def test_metric_update_with_dict(self):
        # Test updating metric with dictionary
        metric = Metric()
        test_data = {"accuracy": 0.9, "loss": 0.1}
        metric.update(value=test_data)
        
        assert "accuracy" in metric.metric
        assert "loss" in metric.metric
        assert metric.metric["accuracy"] == 0.9
        assert metric.metric["loss"] == 0.1

    def test_metric_update_with_key_value(self):
        # Test updating metric with key-value pair
        metric = Metric()
        metric.update(key="accuracy", value=0.9)
        metric.update(key="loss", value=0.1)
        
        assert "accuracy" in metric.metric
        assert "loss" in metric.metric
        assert metric.metric["accuracy"] == 0.9
        assert metric.metric["loss"] == 0.1

    def test_metric_update_cumulate_list(self):
        # Test cumulative update with list values
        metric = Metric()
        metric.update(key="scores", value=[1, 2, 3], cumulate=True)
        metric.update(key="scores", value=[4, 5], cumulate=True)
        
        assert "scores" in metric.metric
        assert metric.metric["scores"] == [1, 2, 3, 4, 5]

    def test_metric_update_cumulate_dict(self):
        # Test cumulative update with dictionary values
        metric = Metric()
        metric.update(value={"scores": [1, 2, 3]}, cumulate=True)
        metric.update(value={"scores": [4, 5]}, cumulate=True)
        
        assert "scores" in metric.metric
        assert metric.metric["scores"] == [1, 2, 3, 4, 5]

    def test_compute_mean_tensor(self):
        # Test computing mean for tensor values
        metric = Metric()
        tensor_value = torch.tensor([1.0, 2.0, 3.0, 4.0])
        mean_value = metric.compute_mean("test", tensor_value)
        
        assert mean_value == 2.5  # (1+2+3+4)/4

    def test_compute_mean_numpy(self):
        # Test computing mean for numpy array values
        metric = Metric()
        numpy_value = np.array([1.0, 2.0, 3.0, 4.0])
        mean_value = metric.compute_mean("test", numpy_value)
        
        assert mean_value == 2.5  # (1+2+3+4)/4

    def test_compute_mean_list(self):
        # Test computing mean for list values
        metric = Metric()
        list_value = [1.0, 2.0, 3.0, 4.0]
        mean_value = metric.compute_mean("test", list_value)
        
        assert mean_value == 2.5  # (1+2+3+4)/4

    def test_compute_mean_list_with_non_numeric(self):
        # Test computing mean for list values with non-numeric elements
        metric = Metric()
        list_value = [1.0, 2.0, "not_number", 4.0, None]
        mean_value = metric.compute_mean("test", list_value)
        
        assert mean_value == (1.0 + 2.0 + 4.0) / 3  # Only numeric values considered

    def test_compute_mean_tuple(self):
        # Test computing mean for tuple values
        metric = Metric()
        tuple_value = (1.0, 2.0, 3.0, 4.0)
        mean_value = metric.compute_mean("test", tuple_value)
        
        assert mean_value == 2.5  # (1+2+3+4)/4

    def test_compute_mean_dict(self):
        # Test computing mean for dictionary values
        metric = Metric()
        dict_value = {"a": 1.0, "b": 2.0, "c": 3.0, "d": 4.0}
        mean_value = metric.compute_mean("test", dict_value)
        
        assert mean_value == 2.5  # (1+2+3+4)/4

    def test_compute_sum_tensor(self):
        # Test computing sum for tensor values
        metric = Metric()
        tensor_value = torch.tensor([1.0, 2.0, 3.0, 4.0])
        sum_value = metric.compute_sum(tensor_value)
        
        assert sum_value == 10.0  # 1+2+3+4

    def test_compute_sum_numpy(self):
        # Test computing sum for numpy array values
        metric = Metric()
        numpy_value = np.array([1.0, 2.0, 3.0, 4.0])
        sum_value = metric.compute_sum(numpy_value)
        
        assert sum_value == 10.0  # 1+2+3+4

    def test_compute_sum_list(self):
        # Test computing sum for list values
        metric = Metric()
        list_value = [1.0, 2.0, 3.0, 4.0]
        sum_value = metric.compute_sum(list_value)
        
        assert sum_value == 10.0  # 1+2+3+4

    def test_compute_sum_list_with_non_numeric(self):
        # Test computing sum for list values with non-numeric elements
        metric = Metric()
        list_value = [1.0, 2.0, "not_number", 4.0, None]
        sum_value = metric.compute_sum(list_value)
        
        assert sum_value == 7.0  # Only numeric values considered (1+2+4)

    def test_compute_sum_tuple(self):
        # Test computing sum for tuple values
        metric = Metric()
        tuple_value = (1.0, 2.0, 3.0, 4.0)
        sum_value = metric.compute_sum(tuple_value)
        
        assert sum_value == 10.0  # 1+2+3+4

    def test_compute_sum_dict(self):
        # Test computing sum for dictionary values
        metric = Metric()
        dict_value = {"a": 1.0, "b": 2.0, "c": 3.0, "d": 4.0}
        sum_value = metric.compute_sum(dict_value)
        
        assert sum_value == 10.0  # 1+2+3+4

    def test_compute_max_tensor(self):
        # Test computing max for tensor values
        metric = Metric()
        tensor_value = torch.tensor([1.0, 4.0, 3.0, 2.0])
        max_value = metric.compute_max("test", tensor_value)
        
        assert max_value == 4.0

    def test_compute_max_numpy(self):
        # Test computing max for numpy array values
        metric = Metric()
        numpy_value = np.array([1.0, 4.0, 3.0, 2.0])
        max_value = metric.compute_max("test", numpy_value)
        
        assert max_value == 4.0

    def test_compute_max_list(self):
        # Test computing max for list values
        metric = Metric()
        list_value = [1.0, 4.0, 3.0, 2.0]
        max_value = metric.compute_max("test", list_value)
        
        assert max_value == 4.0

    def test_compute_max_list_with_non_numeric(self):
        # Test computing max for list values with non-numeric elements
        metric = Metric()
        list_value = [1.0, 4.0, "not_number", 3.0, None]
        max_value = metric.compute_max("test", list_value)
        
        assert max_value == 4.0  # Only numeric values considered

    def test_compute_max_tuple(self):
        # Test computing max for tuple values
        metric = Metric()
        tuple_value = (1.0, 4.0, 3.0, 2.0)
        max_value = metric.compute_max("test", tuple_value)
        
        assert max_value == 4.0

    def test_compute_max_dict(self):
        # Test computing max for dictionary values
        metric = Metric()
        dict_value = {"a": 1.0, "b": 4.0, "c": 3.0, "d": 2.0}
        max_value = metric.compute_max("test", dict_value)
        
        assert max_value == 4.0

    def test_compute_min_tensor(self):
        # Test computing min for tensor values
        metric = Metric()
        tensor_value = torch.tensor([1.0, 4.0, 3.0, 2.0])
        min_value = metric.compute_min("test", tensor_value)
        
        assert min_value == 1.0

    def test_compute_min_numpy(self):
        # Test computing min for numpy array values
        metric = Metric()
        numpy_value = np.array([1.0, 4.0, 3.0, 2.0])
        min_value = metric.compute_min("test", numpy_value)
        
        assert min_value == 1.0

    def test_compute_min_list(self):
        # Test computing min for list values
        metric = Metric()
        list_value = [1.0, 4.0, 3.0, 2.0]
        min_value = metric.compute_min("test", list_value)
        
        assert min_value == 1.0

    def test_compute_min_list_with_non_numeric(self):
        # Test computing min for list values with non-numeric elements
        metric = Metric()
        list_value = [1.0, 4.0, "not_number", 3.0, None]
        min_value = metric.compute_min("test", list_value)
        
        assert min_value == 1.0  # Only numeric values considered

    def test_compute_min_tuple(self):
        # Test computing min for tuple values
        metric = Metric()
        tuple_value = (1.0, 4.0, 3.0, 2.0)
        min_value = metric.compute_min("test", tuple_value)
        
        assert min_value == 1.0

    def test_compute_min_dict(self):
        # Test computing min for dictionary values
        metric = Metric()
        dict_value = {"a": 1.0, "b": 4.0, "c": 3.0, "d": 2.0}
        min_value = metric.compute_min("test", dict_value)
        
        assert min_value == 1.0

    def test_remove_key(self):
        # Test removing a key from metrics
        metric = Metric()
        metric.update(key="accuracy", value=0.9)
        metric.update(key="loss", value=0.1)
        
        assert "accuracy" in metric.metric
        assert "loss" in metric.metric
        
        metric.remove_key("accuracy")
        assert "accuracy" not in metric.metric
        assert "loss" in metric.metric
        
        # Test removing non-existent key
        metric.remove_key("nonexistent")
        # Should not raise an error, just print a message

    def test_reset(self):
        # Test resetting metrics
        metric = Metric()
        metric.update(key="accuracy", value=0.9)
        metric.update(key="loss", value=0.1)
        
        assert len(metric.metric) == 2
        
        metric.reset()
        assert len(metric.metric) == 0
