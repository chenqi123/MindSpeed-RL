from mindspeed_rl.config_cls.base_config import BaseConfig


class ProfilerConfig(BaseConfig):
    '''
    Profiler configuration class.
    Initialize profiling configuration from the provided config dictionary.
    All instance attributes are initialized using the dictionary keys.

    param config_dict: Dictionary containing the profiling configuration parameters
    '''

    def __init__(self, config_dict):
        self.profile = False
        self.profile_save_path = ""
        self.profile_export_type = "db"
        self.profile_iteration = 0
        self.profile_level = "level0"
        self.profile_with_memory = False
        self.profile_record_shapes = False
        self.profile_with_cpu = False
        self.profile_with_npu = False
        self.profile_with_module = False
        self.profile_step_start = 0
        self.profile_step_end = 1
        self.profile_ranks = "all"

        self.update(config_dict)