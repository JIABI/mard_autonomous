# Remote Lab meeting checklist - internal use only

Do not send this checklist to Juan. Send only the one-page English concept note
and the short email.

## 1. Thirty-second opening / 30秒开场

**English**

My work asks when an autonomous laboratory should pay for additional adaptive
experimental capacity and when it should remain with a simple fixed strategy.
The policy first observes a small physical pilot, then selects a nested
capacity K, or falls back if the evidence is insufficient. We have completed
the theory and simulation layers and now need a prospective physical system to
test the decision-time score, actual action execution and measured value.

**中文意思**

我的研究是判断自主实验室什么时候值得为额外的自适应实验容量付费，什么时候应继续使用简单固定策略。算法先观察少量真实 pilot，再选择嵌套容量 K；如果证据不足就回退。目前理论和模拟已经完成，现在需要前瞻物理系统验证决策时分数、真实动作执行和测量价值。

## 2. Essential clarifications / 必须确认

- Which chamber and configuration are physically most suitable?
  哪个 chamber/configuration 最适合，而不是哪个最容易让算法获胜？
- Can one real-time session support pilot -> local computation -> selected
  second-stage instructions?
  同一 real-time session 能否先测 pilot，再本地计算，再发送第二阶段动作？
- Can the chamber be independently reset between campaign families?
  每个 campaign 之间是否能独立重置？有哪些慢漂移或 carry-over？
- What is returned in the dataset: timestamps, settings, response columns,
  failed-run flags, reset state and checksums?
  数据具体包含哪些字段？
- Can a separate full-capacity characterization be performed under the same
  physical condition or a paired fresh reset?
  能否在相同条件或配对重置下做完整 characterization？
- What are the session quota, queue quota, wall time, measurement limits and
  approximate price?
  session、队列、耗时、测量限制和费用分别是多少？
- Can the measurements and metadata be released as paper source data, and what
  acknowledgement/citation is requested?
  是否允许作为论文 source data 发布，应如何引用或致谢？

## 3. Candidate mapping - not yet frozen / 候选映射，尚未冻结

- Candidate system: Light Tunnel Mk2.
- Pilot: a fixed baseline measurement before K is selected.
- K0/K1/K2: execute 1/2/4 nested polarizer or illumination settings.
- Value: measured target-matching reward minus registered pilot, settings,
  measurement and latency costs.
- Evaluation-only characterization: full K2 coverage, never available to the
  policy.

Ask Juan whether this is physically natural. Invite a better chamber/task
mapping if available. Do not defend Light Tunnel if the physics suggests
another system.

## 4. Claims and boundaries / 主张边界

- Binding intended claim: exact upper confidence bound on false activation in
  prospectively defined opportunity-absent families.
- Estimation only: active rate in positive-opportunity families.
- Randomized comparison: measured executed value for OPAL versus frozen fixed K.
- All adverse, inactive and fallback results will be sealed and reported.
- The method does not need to outperform fixed K everywhere.
- Synthetic smoke output is implementation evidence only and must not be
  presented as expected physical performance.

## 5. Scale / 规模

Explain only if asked:

At the strict planning level, 104 independent NULL families with zero false
activations are needed for a one-sided 0.005 upper bound below 0.05. This is not
yet a purchase request. The final design depends on physical variance, resets,
throughput, quota and cost. Prepare three resource tiers:

- A: binding risk certification plus randomized value;
- B: randomized estimation without a stringent sensitivity gate;
- C: small physical feasibility and constructibility study.

The tier must be selected from resource feasibility before physical outcomes
are observed.

## 6. Meeting close / 结束语

**English**

This is very helpful. I will translate the confirmed chamber capabilities into
a short fixed experimental specification and power calculation. I will send it
to you before requesting any physical run so that the actions, costs,
randomization and stopping rules are completely clear.

**中文意思**

这些信息非常有帮助。我会把确认的 chamber 能力整理成冻结的实验规格和功效计算，在申请物理运行前发给您确认，确保动作、成本、随机化和停止规则全部清楚。

