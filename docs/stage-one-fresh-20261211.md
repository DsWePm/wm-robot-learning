# 当前工作：新架构第一阶段

本轮已正常完成30000次训练和20回合验收：29,000次best为2/10，30,000次latest为3/10；当前没有正在运行的训练或评估，RL仍待设计。

- [训练完成、失败与20回合结果](../learning/reports/stage-one-fresh-results-20261211.md)
- [完整已确认配方](../learning/reports/stage-one-fresh-20261211.md)
- [已确认正式配置](../learning/configs/stage-one-fresh-20261211.yaml)
- [原始候选配置](../learning/configs/stage-one-fresh-20261211.proposal.yaml)
- [真实输入与无更新检查](../learning/reports/fresh-restart-20261211/preflight.json)
- [清理与外部归档清单](../learning/reports/fresh-restart-20261211/cleanup.json)

打开项目根目录的Job.code-workspace可查看精简代码视图。新主干不读取旧9000或失败微调权重；冻结编码器、PCA及持物判断器保留。
