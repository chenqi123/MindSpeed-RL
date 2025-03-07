from unittest.mock import patch

import pytest

import pandas as pd
from datasets import Dataset
from vllm import RequestOutput, CompletionOutput

from mindspeed_rl.models.vllm_infer import InferActor
from mindspeed_rl.models.rejection_sampler import GenRM, rejection_sampling_processor
from tests.test_tools.dist_test import DistributedTest


class TestRejectionSampling(DistributedTest):

    @pytest.fixture
    def setUp(self):
        map_keys = {"prompt": "prompt", "gt_answer": "gt_answer", "response": "response"}
        self.rj = GenRM(model_path="", map_keys=map_keys)

    def test_initialization(self, setUp):
        assert self.rj.input_key == "prompt"
        assert self.rj.response_key == "response"
        assert self.rj.gt_answer_key == "gt_answer"

    @patch.object(InferActor, "generate_sequences")
    def test_get_gen_rm_rewards(self, mock_generate_sequences, setUp):
        mock_generate_sequences.return_value = [
            RequestOutput(request_id="0", prompt=None, prompt_token_ids=[0], prompt_logprobs=None, finished=True,
                          outputs=[
                              CompletionOutput(index=0, text="<score>0.5</score>", token_ids=(0, 0),
                                               cumulative_logprob=None, logprobs=None)], ),
            RequestOutput(request_id="1", prompt=None, prompt_token_ids=[0], prompt_logprobs=None, finished=True,
                          outputs=[
                              CompletionOutput(index=0, text="<score> 1 </score>", token_ids=(0, 0),
                                               cumulative_logprob=None, logprobs=None)]),
            RequestOutput(request_id="2", prompt=None, prompt_token_ids=[0], prompt_logprobs=None, finished=True,
                          outputs=[
                              CompletionOutput(index=0, text="0.8<score>", token_ids=(0, 0),
                                               cumulative_logprob=None, logprobs=None)])
        ]


        data = [{"prompt": "A", "response": "AA", "gt_answer": "AA", "judgement_prompt": "AAA"},
                {"prompt": "B", "response": "BB", "gt_answer": "BB", "judgement_prompt": "BBB"},
                {"prompt": "C", "response": "CC", "gt_answer": "CC", "judgement_prompt": "CCC"}]
        data = Dataset.from_pandas(pd.DataFrame(data))

        output = self.rj.get_gen_rm_rewards(data)

        assert output[0]["reward"] == 0.5
        assert output[1]["reward"] == 1
        assert output[2]["reward"] == -1

    def test_rejection_sampling_processor(self):
        data = [{"prompt": "A", "response": "AA", "reward": 0.8},
                {"prompt": "A", "response": "BB", "reward": 0.9},
                {"prompt": "C", "response": "CC", "reward": 1.0},
                {"prompt": "C", "response": "DD", "reward": -1},
                ]
        input_key = "prompt"
        response_key = "response"
        output = rejection_sampling_processor(data, input_key, response_key)
        output.sort(key=lambda x: x["prompt"])

        assert len(output) == 2
        assert output[0]["prompt"] == "A"
        assert output[0]["response"] == "BB"
        assert output[0]["reward"] == 0.9
        assert output[1]["prompt"] == "C"
        assert output[1]["response"] == "CC"
        assert output[1]["reward"] == 1.0
