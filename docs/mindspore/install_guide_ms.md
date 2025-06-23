# MindSpore 后端安装指南

## 版本配套

<table border="0">
  <tr>
    <th>软件</th>
    <th>版本</th>
    <th>安装指南</th>
  </tr>
  <tr>
    <td> Python </td>
    <td> 3.10 </td>
    <td>  </td>
  </tr>
  <tr>
    <td> Driver </td>
    <td> AscendHDK 25.0.RC1 </td>
    <td rowspan="2">《<a href="https://www.hiascend.com/document/detail/zh/canncommercial/81RC1/softwareinst/instg/instg_0003.html?Mode=PmIns&OS=Ubuntu&Software=cannToolKit">驱动固件安装指南</a> 》</td>
  </tr>
  <tr>
    <td> Firmware </td>
    <td> AscendHDK 25.0.RC1 </td>
  </tr>
  <tr>
    <td> CANN </td>
    <td> CANN 8.1.RC1 </td>
    <td>《<a href="https://www.hiascend.com/document/detail/zh/canncommercial/81RC1/softwareinst/instg/instg_0003.html">CANN 软件安装指南</a> 》</td>
  </tr>
  <tr>
    <td> MindSpore </td>
    <td> 2.7.0 </td>
    <td></td>
  </tr>
  <tr>
    <td> MSAdapter </td>
    <td> master </td>
    <td>  </td>
  </tr>
</table>

## MindSpore安装

参考[MindSpore官方安装指导](https://www.mindspore.cn/install)，根据系统类型、CANN版本及Python版本选择匹配的对应的安装命令进行安装，安装前请确保网络畅通。或执行以下命令安装：

```shell
pip install mindspore==2.7.0
```

## 代码一键适配

MindSpeed-Core-MS提供了代码、环境的一键适配功能，执行以下命令完成一键适配后，用户即可开启基于MindSpore AI框架的强化学习之旅。

```shell
git clone https://gitee.com/ascend/MindSpeed-Core-MS.git -b master
cd MindSpeed-Core-MS
source auto_convert_rl.sh
cd MindSpeed-RL
```
若在环境中PYTHONPATH等环境变量失效（例如退出容器后再进入等），可执行如下命令重新设置环境变量

```shell
# 在MindSpeed-Core-MS目录下执行
MindSpeed_Core_MS_PATH=$(pwd)
export PYTHONPATH=${MindSpeed_Core_MS_PATH}/MSAdapter/mindtorch:${MindSpeed_Core_MS_PATH}/Megatron-LM:${MindSpeed_Core_MS_PATH}/MindSpeed:${MindSpeed_Core_MS_PATH}/MindSpeed-LLM:${MindSpeed_Core_MS_PATH}/transformers/src/:${MindSpeed_Core_MS_PATH}/vllm/:${MindSpeed_Core_MS_PATH}/vllm-ascend/:${MindSpeed_Core_MS_PATH}/accelerate/src/:${MindSpeed_Core_MS_PATH}/safetensors_dir/:${MindSpeed_Core_MS_PATH}/huggingface_hub/src/:${MindSpeed_Core_MS_PATH}/MindSpeed-RL/:$PYTHONPATH
```