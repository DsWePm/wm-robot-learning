# 当前工作：新架构第一阶段

用户已确认完整配方，正在训练新架构从零正常操作训练；之后再设计RL掉落恢复。

- [完整候选配方与确认项](../learning/reports/stage-one-fresh-20261211.md)
- [已确认正式配置](../learning/configs/stage-one-fresh-20261211.yaml)
- [原始候选配置](../learning/configs/stage-one-fresh-20261211.proposal.yaml)
- [真实输入与无更新检查](../learning/reports/fresh-restart-20261211/preflight.json)
- [清理与外部归档清单](../learning/reports/fresh-restart-20261211/cleanup.json)

打开项目根目录的Job.code-workspace可查看精简代码视图。新主干不读取旧9000或失败微调权重；冻结编码器、PCA及持物判断器保留。
