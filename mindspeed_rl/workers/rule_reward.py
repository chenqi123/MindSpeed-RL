import ray

from mindspeed_rl.models.rule_verifier import compute_verifier_score
from mindspeed_rl.utils.loggers import Loggers
from mindspeed_rl.utils.utils import trans_batch_to_dataload

logger = Loggers()


@ray.remote(num_cpus=1)
class RuleReward(object):
    def initialize(self, megatron_config):
        self.megatron_config = megatron_config

    def init_replay_buffer(self, rb):
        self.rb = rb

    def compute_rm_score(self):
        experience_consumer_stage = 'rule_reward'
        experience_colums = ['prompts', 'responses', 'responses_ori_length']
        experience_count = self.megatron_config.micro_batch_size

        while not ray.get(self.rb.all_consumed.remote(experience_consumer_stage)):
            batch_data, index = ray.get(self.rb.get_experience.remote(experience_consumer_stage, experience_colums,
                                                                      experience_count, pad_id=128009))  # cpu数据
            data_loader = None
            if index:  # 判断是否取出数据，未取出数据为-1
                data_loader = trans_batch_to_dataload(batch_data, experience_count)  # experience_count
            if data_loader and index:
                token_level_rewards = compute_verifier_score(data_loader, self.megatron_config)
                output = {"token_level_rewards": token_level_rewards}
                self.rb.put_experience.remote(data_dict=output, indexes=index, num_responses=2)
