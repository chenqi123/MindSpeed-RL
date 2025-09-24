# coding=utf-8
# Copyright (c) 2025, HUAWEI CORPORATION. All rights reserved.

import os
import json
import tempfile
from unittest.mock import Mock, MagicMock
import pytest
import numpy as np

from mindspeed_rl.datasets.templates import (
    Template,
    Llama2Template,
    ReasoningTemplate,
    Role,
    infer_max_len,
    get_templates,
    get_model_template,
    _register_template,
    register_custom_template
)

from mindspeed_rl.datasets.formatter import (
    EmptyFormatter,
    StringFormatter,
    FunctionFormatter,
    ToolFormatter
)

from tests.test_tools.dist_test import DistributedTest


class TestTemplates(DistributedTest):
    world_size = 1
    is_dist_test = False

    def test_infer_max_len(self):

        source_len, target_len = infer_max_len(10, 10, 20, 1)
        assert source_len == 10
        assert target_len == 10
        

        source_len, target_len = infer_max_len(15, 10, 20, 1)
        assert source_len == 12
        assert target_len == 8
        

        source_len, target_len = infer_max_len(5, 2, 10, 5)
        assert source_len == 8
        assert target_len == 5

    def test_template_encode_basic(self):
        self.tokenizer = Mock()
        self.tokenizer.encode = Mock(side_effect=lambda x, **kwargs: [ord(c) for c in x])
        self.tokenizer.convert_tokens_to_ids = Mock(side_effect=lambda x: ord(x[0]) if x else 0)
        self.tokenizer.bos_token_id = 1
        self.tokenizer.eos_token_id = 2

        template = Template(
            format_user=StringFormatter(slots=["User: {{content}}"]),
            format_assistant=StringFormatter(slots=["Assistant: {{content}}"]),
            format_system=StringFormatter(slots=["System: {{content}}"]),
            format_function=FunctionFormatter(slots=["Function: {{name}} {{arguments}}"]),
            format_observation=StringFormatter(slots=["Observation: {{content}}"]),
            format_tools=ToolFormatter(tool_format="default"),
            format_separator=EmptyFormatter(slots=["\n"]),
            format_prefix=EmptyFormatter(slots=[]),
            thought_words=("<think>", "</think>"),
            default_system="You are a helpful assistant",
            stop_words=[],
            efficient_eos=False,
            replace_eos=False,
            force_system=False,
            enable_thinking=False
        )
        

        messages = [
            {"role": Role.USER.value, "content": "Hello"},
            {"role": Role.ASSISTANT.value, "content": "Hi there!"}
        ]
        
        prompt_ids, answer_ids = template.encode_oneturn(
            self.tokenizer, messages, system="Custom system"
        )
        
        expected_prompt = "System: Custom systemUser: Hello"
        expected_answer = "Assistant: Hi there!"
        
        assert prompt_ids == [ord(c) for c in expected_prompt]
        assert answer_ids == [ord(c) for c in expected_answer]
        
        messages = [
            {"role": Role.USER.value, "content": "Hello"},
            {"role": Role.ASSISTANT.value, "content": "Hi there!"},
            {"role": Role.USER.value, "content": "How are you?"},
            {"role": Role.ASSISTANT.value, "content": "I'm good!"}
        ]
        
        pairs = template.encode_multiturn(
            self.tokenizer, messages, system="Custom system"
        )
        assert len(pairs) == 2
        assert pairs[0][0] == [ord(c) for c in "System: Custom systemUser: Hello"]
        assert pairs[0][1] == [ord(c) for c in "Assistant: Hi there!"]
        assert pairs[1][0] == [ord(c) for c in "\nUser: How are you?"]
        assert pairs[1][1] == [ord(c) for c in "Assistant: I'm good!"]

    def test_template_convert_elements_to_ids(self):
        self.tokenizer = Mock()
        self.tokenizer.encode = Mock(side_effect=lambda x, **kwargs: [ord(c) for c in x])
        self.tokenizer.convert_tokens_to_ids = Mock(side_effect=lambda x: ord(x[0]) if x else 0)
        self.tokenizer.bos_token_id = 1
        self.tokenizer.eos_token_id = 2
        template = Template(
            format_user=StringFormatter(slots=["User: {{content}}"]),
            format_assistant=StringFormatter(slots=["Assistant: {{content}}"]),
            format_system=StringFormatter(slots=["System: {{content}}"]),
            format_function=FunctionFormatter(slots=["Function: {{name}} {{arguments}}"]),
            format_observation=StringFormatter(slots=["Observation: {{content}}"]),
            format_tools=ToolFormatter(tool_format="default"),
            format_separator=EmptyFormatter(slots=["\n"]),
            format_prefix=EmptyFormatter(slots=[]),
            thought_words=("<think>", "</think>"),
            default_system="You are a helpful assistant",
            stop_words=[],
            efficient_eos=False,
            replace_eos=False,
            force_system=False,
            enable_thinking=False
        )
        

        elements = ["Hello", "World"]
        result = template._convert_elements_to_ids(self.tokenizer, elements)
        expected = [ord(c) for c in "HelloWorld"]
        assert result == expected
        
        elements = [{"token": "A"}, {"token": "B"}]
        result = template._convert_elements_to_ids(self.tokenizer, elements)
        expected = [ord("A"), ord("B")]
        assert result == expected
        
        elements = [{"bos_token"}, {"eos_token"}]
        result = template._convert_elements_to_ids(self.tokenizer, elements)
        expected = [1, 2]  # bos_token_id and eos_token_id
        assert result == expected
        
        elements = ["Hello", {"token": "A"}, {"bos_token"}, "World"]
        result = template._convert_elements_to_ids(self.tokenizer, elements)
        expected = [ord(c) for c in "Hello"] + [ord("A")] + [1] + [ord(c) for c in "World"]
        assert result == expected

    def test_template_make_pairs(self):
        template = Template(
            format_user=StringFormatter(slots=["User: {{content}}"]),
            format_assistant=StringFormatter(slots=["Assistant: {{content}}"]),
            format_system=StringFormatter(slots=["System: {{content}}"]),
            format_function=FunctionFormatter(slots=["Function: {{name}} {{arguments}}"]),
            format_observation=StringFormatter(slots=["Observation: {{content}}"]),
            format_tools=ToolFormatter(tool_format="default"),
            format_separator=EmptyFormatter(slots=["\n"]),
            format_prefix=EmptyFormatter(slots=[]),
            thought_words=("<think>", "</think>"),
            default_system="You are a helpful assistant",
            stop_words=[],
            efficient_eos=False,
            replace_eos=False,
            force_system=False,
            enable_thinking=False
        )
        
        encoded_messages = [
            [1, 2, 3, 4, 5],
            [6, 7, 8],
            [9, 10, 11, 12],
            [13, 14, 15]
        ]
        
        pairs = template._make_pairs(encoded_messages, cutoff_len=20, reserved_label_len=1)
        assert len(pairs) == 2
        assert pairs[0] == ([1, 2, 3, 4, 5], [6, 7, 8])
        assert pairs[1] == ([9, 10, 11, 12], [13, 14, 15])
        
        pairs = template._make_pairs(encoded_messages, cutoff_len=10, reserved_label_len=1)
        assert len(pairs) == 2
        assert pairs[0] == ([1, 2, 3, 4, 5], [6, 7, 8])

    def test_llama2_template(self):
        self.tokenizer = Mock()
        self.tokenizer.encode = Mock(side_effect=lambda x, **kwargs: [ord(c) for c in x])
        self.tokenizer.convert_tokens_to_ids = Mock(side_effect=lambda x: ord(x[0]) if x else 0)
        self.tokenizer.bos_token_id = 1
        self.tokenizer.eos_token_id = 2
        template = Llama2Template(
            format_user=StringFormatter(slots=["User: {{content}}"]),
            format_assistant=StringFormatter(slots=["Assistant: {{content}}"]),
            format_system=StringFormatter(slots=["System: {{content}}"]),
            format_function=FunctionFormatter(slots=["Function: {{name}} {{arguments}}"]),
            format_observation=StringFormatter(slots=["Observation: {{content}}"]),
            format_tools=ToolFormatter(tool_format="default"),
            format_separator=EmptyFormatter(slots=["\n"]),
            format_prefix=EmptyFormatter(slots=[]),
            thought_words=("<think>", "</think>"),
            default_system="You are a helpful assistant",
            stop_words=[],
            efficient_eos=False,
            replace_eos=False,
            force_system=False,
            enable_thinking=False
        )
        
        messages = [
            {"role": Role.USER.value, "content": "Hello"},
            {"role": Role.ASSISTANT.value, "content": "Hi there!"}
        ]
        
        prompt_ids, answer_ids = template.encode_oneturn(
            self.tokenizer, messages, system="Custom system"
        )

    def test_reasoning_template(self):
        self.tokenizer = Mock()
        self.tokenizer.encode = Mock(side_effect=lambda x, **kwargs: [ord(c) for c in x])
        self.tokenizer.convert_tokens_to_ids = Mock(side_effect=lambda x: ord(x[0]) if x else 0)
        self.tokenizer.bos_token_id = 1
        self.tokenizer.eos_token_id = 2
        template = ReasoningTemplate(
            format_user=StringFormatter(slots=["User: {{content}}"]),
            format_assistant=StringFormatter(slots=["Assistant: {{content}}"]),
            format_system=StringFormatter(slots=["System: {{content}}"]),
            format_function=FunctionFormatter(slots=["Function: {{name}} {{arguments}}"]),
            format_observation=StringFormatter(slots=["Observation: {{content}}"]),
            format_tools=ToolFormatter(tool_format="default"),
            format_separator=EmptyFormatter(slots=["\n"]),
            format_prefix=EmptyFormatter(slots=[]),
            thought_words=("<think>", "</think>"),
            default_system="You are a helpful assistant",
            stop_words=[],
            efficient_eos=False,
            replace_eos=False,
            force_system=False,
            enable_thinking=True
        )
        
        content = "This is a response"
        thought_content = template.add_thought(content)
        assert thought_content == "<think>\n\n</think>\n\nThis is a response"
        
        removed_content = template.remove_thought(thought_content)
        assert removed_content == "This is a response"
        
        thought_ids = template.get_thought_word_ids(self.tokenizer)
        expected_ids = [ord(c) for c in "<think>\n\n</think>\n\n"]
        assert thought_ids == expected_ids
        
        messages = [
            {"role": Role.USER.value, "content": "Hello"},
            {"role": Role.ASSISTANT.value, "content": "Hi there!"}
        ]
        
        prompt_ids, answer_ids = template.encode_oneturn(
            self.tokenizer, messages, system="Custom system"
        )

        expected_prompt = "System: Custom systemUser: Hello"
        expected_answer = [ord(c) for c in "<think>\n\n</think>\n\n"] + [ord(c) for c in "Assistant: Hi there!"]
        
        assert prompt_ids == [ord(c) for c in expected_prompt]
        assert answer_ids == expected_answer
        
        template.enable_thinking = False
        prompt_ids, answer_ids = template.encode_oneturn(
            self.tokenizer, messages, system="Custom system"
        )
        
        expected_prompt = [ord(c) for c in "System: Custom systemUser: Hello"] + [ord(c) for c in "<think>\n\n</think>\n\n"]
        expected_answer = [ord(c) for c in "Assistant: Hi there!"]
        
        assert prompt_ids == expected_prompt
        assert answer_ids == expected_answer

    def test_register_template(self):
        _register_template(
            name="test_template",
            format_user=StringFormatter(slots=["User: {{content}}"]),
            format_assistant=StringFormatter(slots=["Assistant: {{content}}"]),
            default_system="Test system",
            stop_words=["stop"],
            efficient_eos=True,
            replace_eos=False,
            force_system=True
        )
        
        templates = get_templates()
        assert "test_template" in templates
        template = templates["test_template"]
        assert template.default_system == "Test system"
        assert template.stop_words == ["stop"]
        assert template.efficient_eos is True
        assert template.force_system is True

    def test_register_custom_template(self):
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            template_config = [
                {
                    "name": "custom_test",
                    "format_user": {"slots": ["User: {{content}}"]},
                    "format_assistant": {"slots": ["Assistant: {{content}}"]},
                    "default_system": "Custom system",
                    "stop_words": ["stop"],
                    "efficient_eos": True,
                    "replace_eos": False,
                    "force_system": True,
                    "template_class": "Template"
                }
            ]
            json.dump(template_config, f)
            temp_file = f.name
        
        try:
            result = register_custom_template("custom_test", temp_file, enable_thinking=False)
            assert result == "custom_test"
            
            templates = get_templates()
            assert "custom_test" in templates
            template = templates["custom_test"]
            
            assert template.default_system == "Custom system"
            assert template.stop_words == ["stop"]
            assert template.efficient_eos is True
            assert template.force_system is True
            
            retrieved_template = get_model_template("custom_test", temp_file, enable_thinking=False)
            assert retrieved_template is template
            
        finally:

            if os.path.exists(temp_file):
                os.unlink(temp_file)

    def test_role_enum(self):
        assert Role.USER.value == "user"
        assert Role.ASSISTANT.value == "assistant"
        assert Role.SYSTEM.value == "system"
        assert Role.FUNCTION.value == "function"
        assert Role.OBSERVATION.value == "observation"

    def test_template_with_tools(self):
        self.tokenizer = Mock()
        self.tokenizer.encode = Mock(side_effect=lambda x, **kwargs: [ord(c) for c in x])
        self.tokenizer.convert_tokens_to_ids = Mock(side_effect=lambda x: ord(x[0]) if x else 0)
        self.tokenizer.bos_token_id = 1
        self.tokenizer.eos_token_id = 2
        template = Template(
            format_user=StringFormatter(slots=["User: {{content}}"]),
            format_assistant=StringFormatter(slots=["Assistant: {{content}}"]),
            format_system=StringFormatter(slots=["System: {{content}}"]),
            format_function=FunctionFormatter(slots=["Function: {{name}} {{arguments}}"]),
            format_observation=StringFormatter(slots=["Observation: {{content}}"]),
            format_tools=ToolFormatter(tool_format="default"),
            format_separator=EmptyFormatter(slots=["\n"]),
            format_prefix=EmptyFormatter(slots=[]),
            thought_words=("<think>", "</think>"),
            default_system="You are a helpful assistant",
            stop_words=[],
            efficient_eos=False,
            replace_eos=False,
            force_system=False,
            enable_thinking=False
        )
        
        template.format_tools.apply = Mock(return_value=["Available tools: test_tool"])
        
        messages = [
            {"role": Role.USER.value, "content": "Hello"},
            {"role": Role.ASSISTANT.value, "content": "Hi there!"}
        ]
        
        tools = '[{"name": "test_tool", "description": "A test tool"}]'
        
        prompt_ids, answer_ids = template.encode_oneturn(
            self.tokenizer, messages, system="Custom system", tools=tools
        )
        
        template.format_tools.apply.assert_called_once_with(content=tools)
        
        expected_prompt = "System: Custom systemAvailable tools: test_toolUser: Hello"
        assert prompt_ids == [ord(c) for c in expected_prompt]
