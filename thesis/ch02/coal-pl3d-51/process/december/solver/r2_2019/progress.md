# 2019 m 原 PL3D 续算记录

在 r2_2019 内独立续算。输入由 prepare.py 从 work/native_only/source.json 中 2019 m 所指的 z2019/native2 末接受态提取，SHA-256 为 cb15e04c62d0b106915ab063196b12ea2ed1a72d300fde37e870aad9ed42d063，与 native2_verified.json 一致。供液原始证书同 z2019/prefix 完整拼接，source 保留全部 1,925 行历史。原始时刻 61.891796857544136 s，累计新增 1.9484728300095993 m³，尾段 3.2 m³/s，目标原始时刻 62.40789909816613 s。

求解器使用原 code/accelerated_volume_v67 的 high_rate_continue_full_state.py。输入配置、前缘重建和推进、EHL、接触与供液、本构、Carter、输出证书和验收保持原程序。direct_front.py 和 anderson.py 只控制非线性外迭代的初值及试值。每一分支的执行参数和实际驱动文本分别保存在 *_launch.json、*_entry.py.txt 和 *_driver.py.txt，原程序和输入哈希保存在 continuation_manifest.json 中。重启只读取实际写出的已接受 NPZ 和对应模式定义。试算内部压力、残差及出错步骤不作为数据。限单线程，控制器可按原规则回退。

- tiny 从 source 做 1e−7 s 诊断步，独立验收结果见 tiny_verified.json，不挪作其他分支的前置状态。
- mid 从 source 试 0.063 s，局部供液反复失败，前缘试值在 9874–9876 一带不连续。未接受任何步，提前结束，保留试算记录。
- large 从 source 试 0.235 s，第一次试步局部压力恢复正值，但回溯未能降低不松弛残差。原控制器减半试 0.1175 s。只认 capture/accepted_full_index.jsonl 索引中的完整状态，并用 audit.py 再做独立复核。
## 正式终点
large 原生续算在 4 个接受步后达到 3.59999999999999 m³，全部核验通过。完整结果、验收入口和复核命令见 README.md，详细摘要见 qualified.json。最终索引为 large/capture/accepted_states/output_000004.npz。
