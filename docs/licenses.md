# 模型与依赖许可清单

代码、模型权重、MANO 资产和训练数据分别登记。代码开源不自动意味着权重可商用，也不自动授权分发标注结果或下游训练用途。当前研究阶段可以比较受限模型；没有把这些模型标成已获得商业授权。

下表在 2026-09-25 读取官方公开 LICENSE／模型卡核对。正式部署还要按实际使用的 commit 和权重 revision 固定一份记录，不能只引用会变化的 `main` 分支。

## 当前接入组件

| 组件 | 已核对的公开许可信息 | 需要单独记录的内容 |
| --- | --- | --- |
| [GeoCalib](https://github.com/cvg/GeoCalib/blob/main/LICENSE) | 仓库代码 Apache-2.0 | 实际 checkpoint 来源、版本及其附带权重条款 |
| [DROID-SLAM](https://github.com/princeton-vl/DROID-SLAM/blob/main/LICENSE) | 仓库代码 BSD-3-Clause | `droid.pth` 来源、训练资产说明、lietorch 等依赖版本 |
| [WiLoR](https://github.com/rolpotamias/WiLoR/blob/main/license.txt) | 官方 README 将模型列为 CC-BY-NC-ND-4.0，包含非商业和禁止演绎分发限制 | WiLoR 权重、检测器权重分别登记；不要把这份说明当作所有第三方代码的统一许可 |
| [MANO](https://mano.is.tue.mpg.de/license.html) | 独立 MANO 许可，官方要求注册后取得模型 | 当前取得模型时接受的许可文本、授权范围和资产版本；不会自动下载或接受条款 |
| [Ultralytics](https://github.com/ultralytics/ultralytics/blob/main/LICENSE) | 公开代码 AGPL-3.0；WiLoR 检测器依赖 | 实际代码／权重版本及是否另有许可，不把 WiLoR 权重许可替代它 |
| [ORB-SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3/blob/master/LICENSE) | 仓库代码 GPL-3.0 | 可执行文件、修改内容、词典和第三方依赖的来源及分发条件 |
| [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) | 官方模型卡 Apache-2.0 | 不可变模型 revision、具体权重文件和服务版本 |
| [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) | 官方模型卡 Apache-2.0 | 与上行相同；它是对照模型，不是自动回退结果 |

WiLoR／HaWoR 的 CC-BY-NC-ND-4.0 中，NC 是非商业，ND 是禁止分享演绎材料的限制。研究中能运行模型，并不等于可以随意再分发权重、改造后的模型或把所有输出用于商业训练；具体范围应按实际条款和使用方式核对。

## 尚未集成的对照候选

| 组件 | 官方公开信息 | 当前状态 |
| --- | --- | --- |
| [HaWoR](https://github.com/ThunderVVV/HaWoR/blob/main/license.txt) | 模型 CC-BY-NC-ND-4.0，另依赖 MANO | 待实测、待接入 |
| [HaMeR](https://github.com/geopavlakos/hamer/blob/main/LICENSE.md) | 仓库代码 MIT；MANO 单独许可 | 权重适用范围需按获取版本核验 |
| [DPVO／DPV-SLAM](https://github.com/princeton-vl/DPVO/blob/main/LICENSE) | 仓库代码 MIT | 权重与实际版本单独登记 |
| [VGGT-SLAM](https://github.com/MIT-SPARK/VGGT-SLAM/blob/main/LICENSE) | 仓库代码 BSD-2-Clause | VGGT 等基础模型权重另查，不能用 SLAM 仓库许可代替 |
| [Metric3D](https://github.com/YvanYin/Metric3D/blob/main/LICENSE) | 仓库代码 BSD-2-Clause | 深度权重、backbone 和训练数据条款另查 |

## 每次模型接入保留一条资产记录

至少记录：名称、用途、官方来源 URL、源码 commit、权重 revision／SHA256、代码许可、权重许可、依赖资产许可、已获得的额外授权（如有）、Python/Torch/CUDA 和推理服务版本。

本仓库会计算配置中本地权重、MANO 资产和上游源码的指纹，写进配置与产物追溯信息。`vllm` 与 `command` 还要求填写 `model_revision`。这些指纹用于复现和缓存失效，**不是自动许可检查或授权证明**。

Ray、vLLM、PyAV、FFmpeg、NumPy、PyArrow 等运行依赖也要按实际安装版本进入软件清单。尤其 FFmpeg 的许可取决于编译选项和链接库，不能只凭“用了 PyAV”判断整套二进制的许可。
