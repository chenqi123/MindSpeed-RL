# coding=utf-8
# Copyright (c) 2025, HUAWEI CORPORATION. All rights reserved.

import pytest
import os
import sys
from unittest.mock import Mock, patch, MagicMock
import tempfile
import shutil

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), os.path.pardir)))

from mindspeed_rl.datasets.preprocess_data import (
    CustomLanguageVars,
    IdentitySplitter,
    build_splitter,
    cut_range_to_subs,
    handle_subset,
    merge_datasets
)

from tests.test_tools.dist_test import DistributedTest


class TestPreprocessData(DistributedTest):
    world_size = 1
    is_dist_test = False

    def setup_method(self):
        self.test_dir = tempfile.mkdtemp()

    def teardown_method(self):
        shutil.rmtree(self.test_dir)

    def test_custom_language_vars(self):
        custom_vars = CustomLanguageVars()
        assert custom_vars is not None

    def test_identity_splitter(self):
        splitter = IdentitySplitter()
        result = splitter.tokenize("test text")
        assert result == ("test text",)

    @patch('mindspeed_rl.datasets.preprocess_data.nltk')
    def test_build_splitter_with_nltk(self, mock_nltk):
        mock_nltk.download.return_value = None
        mock_punkt = Mock()
        mock_nltk.load.return_value = mock_punkt
        mock_nltk.tokenize.punkt.PunktSentenceTokenizer.return_value = Mock()
        
        args = Mock()
        args.split_sentences = True
        args.keep_newlines = False
        
        result = build_splitter(args)
        
        mock_nltk.download.assert_called_once_with("punkt", quiet=True)
        mock_nltk.load.assert_called_once_with("tokenizers/punkt/english.pickle")
        assert result == mock_punkt

    @patch('mindspeed_rl.datasets.preprocess_data.nltk', None)
    def test_build_splitter_without_nltk(self):
        args = Mock()
        args.split_sentences = True
        
        # Should raise an exception
        with pytest.raises(Exception, match="nltk is not available"):
            build_splitter(args)

    def test_build_splitter_no_split_sentences(self):
        args = Mock()
        args.split_sentences = False
        
        result = build_splitter(args)
        
        assert isinstance(result, IdentitySplitter)

    def test_cut_range_to_subs_divisible(self):
        result = cut_range_to_subs(10, 5)
        expected = [(0, 5), (5, 10)]
        assert result == expected

    def test_cut_range_to_subs_not_divisible(self):
        result = cut_range_to_subs(13, 5)
        expected = [(0, 5), (5, 10), (10, 13)]
        assert result == expected

    def test_cut_range_to_subs_zero_n(self):
        result = cut_range_to_subs(0, 5)
        assert result == []

    @patch('mindspeed_rl.datasets.preprocess_data.get_dataset_handler')
    def test_handle_subset(self, mock_get_handler):
        mock_handler = Mock()
        mock_handler.serialize_to_disk.return_value = None
        mock_handler.output_idx_files = ["output.idx"]
        mock_get_handler.return_value = mock_handler
        
        args = Mock()
        dataset = Mock()
        tokenizer = Mock()
        splitter = Mock()
        
        params = [args, dataset, tokenizer, splitter]
        
        result = handle_subset(params)
        
        mock_get_handler.assert_called_once_with(args, dataset, tokenizer, splitter)
        mock_handler.serialize_to_disk.assert_called_once()
        assert result == ["output.idx"]

    @patch('mindspeed_rl.datasets.preprocess_data.IndexedDataset')
    @patch('mindspeed_rl.datasets.preprocess_data.IndexedDatasetBuilder')
    def test_merge_datasets(self, mock_builder_class, mock_dataset_class):
        args = Mock()
        args.input = self.test_dir
        args.output_prefix = os.path.join(self.test_dir, "merged")
        args.merge_group_keys = ["train", "valid"]
        
        os.makedirs(args.input, exist_ok=True)
        
        with open(os.path.join(args.input, "train_000.idx"), "w") as f:
            f.write("dummy idx content")
        with open(os.path.join(args.input, "train_000.bin"), "w") as f:
            f.write("dummy bin content")
        with open(os.path.join(args.input, "train_001.idx"), "w") as f:
            f.write("dummy idx content")
        with open(os.path.join(args.input, "train_001.bin"), "w") as f:
            f.write("dummy bin content")
            
        with open(os.path.join(args.input, "valid_000.idx"), "w") as f:
            f.write("dummy idx content")
        with open(os.path.join(args.input, "valid_000.bin"), "w") as f:
            f.write("dummy bin content")
            
        mock_dataset = Mock()
        mock_dataset.index.dtype = "int32"
        mock_dataset_class.return_value = mock_dataset
        
        mock_builder = Mock()
        mock_builder_class.return_value = mock_builder
        
        merge_datasets(args)
        
        assert mock_builder_class.call_count == 2
        assert mock_builder.add_index.call_count == 3
        assert mock_builder.finalize.call_count == 2

    @patch('mindspeed_rl.datasets.preprocess_data.IndexedDataset')
    @patch('mindspeed_rl.datasets.preprocess_data.IndexedDatasetBuilder')
    def test_merge_datasets_missing_bin_file(self, mock_builder_class, mock_dataset_class):
        args = Mock()
        args.input = self.test_dir
        args.output_prefix = os.path.join(self.test_dir, "merged")
        args.merge_group_keys = ["train"]
        
        os.makedirs(args.input, exist_ok=True)
        
        with open(os.path.join(args.input, "train_000.idx"), "w") as f:
            f.write("dummy idx content")
            
        with pytest.raises(FileNotFoundError):
            merge_datasets(args)
