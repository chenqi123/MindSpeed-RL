# **当前位置位于 MindSpeed-RL/rl-plugin/verl_npu/prompt_reorder**
文件结构如下
* MindSpeed-RL
    * rl-plugin
        * verl_npu
            * prompt_reorder
* verl


# 代码修改部分
使用 bash move.sh修改代码
\cp -f changed_files/dapo_ray_trainer.py ../../../../verl/recipe/dapo
\cp -f changed_files/main_dapo.py ../../../../verl/recipe/dapo
\cp -f changed_files/fsdp_workers.py ../../../../verl/verl/workers/fsdp_workers.py
\cp -f changed_files/dp_actor.py ../../../../verl/verl/workers/actor/dp_actor.py
\cp -f changed_files/ray_trainer.py ../../../../verl/verl/trainer/ppo/ray_trainer.py
\cp -f changed_files/main_ppo.py ../../../../verl/verl/trainer/main_ppo.py
\cp -f ray_start.sh ../../../../verl
\cp -f test_dapo_qwen25_7b_instruct.sh ../../../../verl/recipe/dapo


ray_start.sh和test_dapo_qwen25_7b_instruct.sh是训练所用脚本


# 安装verl
git clone https://github.com/volcengine/verl.git
cd verl
git checkout 796871d7d092f7cbc6a64e7f4a3796f7a2217f5e
pip install -e .
cd ..

