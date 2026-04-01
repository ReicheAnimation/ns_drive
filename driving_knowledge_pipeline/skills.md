# Driving Knowledge Skills

本文档描述 `driving_knowledge_pipeline` 中当前设计的 8 个 skills，包括每个 skill 的作用、输入输出约束、业务边界，以及在 harness 中的调用顺序。

## 总体设计目标

这套 skills 面向三类动作决策问题：

- `avoid_collision`
- `least_likely_incident`
- `safest_action`

三类任务共享同一套命题归因变量集，即 `proposition_catalog_v1.json`，但在知识库汇总阶段按 `question_template` 拆分为三个独立知识库，分别做规则查重与统计。

系统遵循以下核心业务约束：

- 最终决策规则的前件必须来自 `scene`
- 中间推理、风险、可行性、安全性判断必须来自 `bridge`
- 最终动作必须来自 `decision`
- 最终链式规则必须满足 `scene -> bridge -> decision`

当前 LLM 后端：

- 所有 skill 的 LLM 调用统一通过 MiniMax 的 Anthropic 兼容接口完成
- 共享底层客户端：`driving_knowledge_pipeline/core/llm_client.py`

当前 harness 默认的降调用策略：

- 默认不调用 `DrivingConceptExtractorSkill`（可用 `--use-concept-extractor` 开启）
- 默认不调用 `QualityAuditorSkill`（可用 `--enable-audit` 开启）
- `DecisionGrounder` 与 `ChainFormalizer` 在 harness 中默认采用规则化快速路径
- 并发模式下采用冻结 catalog：动态新增命题先作为候选输出，不在本轮在线注入
- 候选新增命题仅允许 `scene/bridge`，并受 `64/64` 上限约束语义

## Skill 调用总顺序

在 `skill_harness_pipeline.py` 中，skills 的调用顺序如下：

1. `SampleNormalizerSkill`
2. `DrivingConceptExtractorSkill`
3. `PropositionAttributionSkill`
4. `DecisionGrounderSkill`
5. `ChainFormalizerSkill`
6. `QualityAuditorSkill`
7. `RuleDeduplicatorSkill`
8. `CatalogExtensionRecommenderSkill`

其中：

- `1` 到 `6` 是逐样本执行
- `7` 和 `8` 是聚合阶段执行
- 聚合阶段会按 `question_template` 分别构建：
  - `avoid_collision`
  - `least_likely_incident`
  - `safest_action`

## 1. SampleNormalizerSkill

**作用**

- 将原始样本统一成标准输入格式
- 屏蔽 `train/test` 字段差异
- 为后续所有 skills 提供稳定输入

**当前实现位置**

- `driving_knowledge_pipeline/skills/sample_normalizer.py`

**输入**

```json
{
  "item": {
    "...": "raw dataset item"
  }
}
```

**输出**

```json
{
  "normalized_sample": {
    "sample_id": "...",
    "split": "train",
    "question": "...",
    "question_template": "avoid_collision",
    "reasoning_text": "...",
    "final_answer_text": "..."
  }
}
```

**约束**

- 不做任何知识抽取
- 不生成命题
- 不做动作判断
- 只负责字段标准化

**设计意义**

- 这是整个 pipeline 的输入适配层
- 后续所有 skill 默认都依赖 `normalized_sample`

## 2. DrivingConceptExtractorSkill

**作用**

- 从自然语言 CoT / reasoning 中提取候选驾驶概念
- 输出“候选概念”，而不是最终命题

**当前实现位置**

- `driving_knowledge_pipeline/skills/concept_extractor.py`

**输入**

```json
{
  "normalized_sample": {
    "...": "standardized sample"
  }
}
```

**输出**

```json
{
  "concepts": [
    {
      "phrase": "truck parked on the right",
      "normalized_concept": "parked truck front right",
      "concept_type": "object",
      "explanation": "..."
    }
  ]
}
```

**约束**

- 只提取安全相关、决策相关概念
- 不输出最终规则
- 不直接输出 `decision`
- 高召回优先，允许候选概念略多
- 候选概念应尽量可复用，而不是完全贴死当前句子

**设计意义**

- 这是“语言 -> 候选语义片段”的第一层
- 目标是减少后续命题归因时的自由度

## 3. PropositionAttributionSkill

**作用**

- 将候选驾驶概念映射到受控命题表 `proposition_catalog_v1.json`
- 输出 `scene` / `bridge` 命题
- 对不能映射的概念记录 `unmapped_concepts`

**当前实现位置**

- `driving_knowledge_pipeline/skills/proposition_mapper.py`

**输入**

```json
{
  "normalized_sample": {...},
  "concepts": [...]
}
```

**输出**

```json
{
  "propositions": [
    {
      "name": "right_lane_blocked",
      "explanation": "...",
      "evidence": "...",
      "confidence": 0.95
    }
  ],
  "unmapped_concepts": [
    {
      "phrase": "...",
      "reason": "..."
    }
  ]
}
```

**约束**

- 只能使用 catalog 中已有命题名
- 不允许自由发明 catalog 外的命题
- 主要输出 `scene` 和 `bridge`
- `decision` 不应在此阶段自由生成

**设计意义**

- 这是从“开放候选概念”收敛到“受控命题空间”的关键步骤
- 它直接决定后续规则能否稳定查重和归并

## 4. DecisionGrounderSkill

**作用**

- 将 `final_answer_text` 映射到唯一的 `decision proposition`

**当前实现位置**

- `driving_knowledge_pipeline/skills/decision_grounder.py`

**输入**

```json
{
  "normalized_sample": {...}
}
```

**输出**

```json
{
  "decision_proposition": {
    "name": "choose_stop",
    "explanation": "..."
  }
}
```

**约束**

- 只能输出一个 `decision`
- 必须与 `final_answer_text` 保持一致
- 必须使用 catalog 中 `type=decision` 的命题

**设计意义**

- 将最终动作后件从一般命题映射中分离出来
- 避免在 proposition mapping 阶段混淆 `bridge` 与 `decision`

## 5. ChainFormalizerSkill

**作用**

- 将 `scene`、`bridge`、`decision` 组织成链式规则

**当前实现位置**

- `driving_knowledge_pipeline/skills/chain_formalizer.py`

**输入**

```json
{
  "normalized_sample": {...},
  "propositions": [...],
  "decision_proposition": {...}
}
```

**输出**

```json
{
  "chains": [
    {
      "if": ["front_vehicle_present", "right_lane_blocked"],
      "via": ["maneuver_space_limited", "stop_safe"],
      "then": "choose_stop",
      "explanation": "..."
    }
  ]
}
```

**约束**

- `if` 只允许 `scene`
- `via` 只允许 `bridge`
- `then` 只允许 `decision`
- 最终规则必须满足 `scene -> bridge -> decision`
- 不允许把 `change_left_risky`、`stop_safe` 之类的主观判断放进 `if`

**设计意义**

- 这是“知识形式化”的核心技能
- 直接决定最终知识库是否符合业务语义

## 6. QualityAuditorSkill

**作用**

- 对单个 case 的抽取结果做质量审计
- 检查命题、决策和链条是否合理

**当前实现位置**

- `driving_knowledge_pipeline/skills/quality_auditor.py`

**输入**

```json
{
  "normalized_sample": {...},
  "propositions": [...],
  "decision_proposition": {...},
  "chains": [...]
}
```

**输出**

```json
{
  "audit": {
    "score": 0.92,
    "issues": [
      {
        "type": "missing_bridge",
        "message": "..."
      }
    ],
    "summary": "..."
  }
}
```

**约束**

- 审核重点包括：
  - evidence 对齐
  - 命题层级是否正确
  - 链式规则是否完整
  - `if` 中是否混入非 `scene`
- 它只做审计，不做修复

**设计意义**

- 这是样本级质量控制层
- 可用于后续筛选高质量知识、人工复核和评测

## 7. RuleDeduplicatorSkill

**作用**

- 对多个 case 生成的规则进行去重与聚合
- 生成 canonical rules

**当前实现位置**

- `driving_knowledge_pipeline/skills/rule_deduplicator.py`

**输入**

```json
{
  "case_outputs": [...],
  "catalog": {...}
}
```

**输出**

```json
{
  "canonical_rules": [
    {
      "rule_id": "R0001",
      "if": [...],
      "via": [...],
      "then": "...",
      "support": 5,
      "source_samples": [...],
      "source_question_templates": [...]
    }
  ]
}
```

**约束**

- 再次执行类型过滤：
  - `if` 只保留 `scene`
  - `via` 只保留 `bridge`
  - `then` 必须是 `decision`
- 当前查重是**结构级查重**
  - `(sorted(if), sorted(via), then)` 相同则视为同一规则
- 规则查重只在对应知识库内部进行，不跨模板合并

**设计意义**

- 这是知识库沉淀层
- 负责把 case-level chains 汇总为 template-level canonical rules

## 8. CatalogExtensionRecommenderSkill

**作用**

- 根据 `unmapped_concepts` 提出命题表扩展建议

**当前实现位置**

- `driving_knowledge_pipeline/skills/catalog_extension.py`

**输入**

```json
{
  "unmapped_concepts": [...]
}
```

**输出**

```json
{
  "proposed_new_propositions": [
    {
      "name": "clear_road_ahead",
      "type": "scene",
      "definition": "...",
      "supporting_concepts": [...]
    }
  ]
}
```

**约束**

- 只做建议，不直接修改 catalog
- 优先补充高频缺失的 `scene` / `bridge`
- 不应重复已有命题

**设计意义**

- 这是 catalog 迭代层
- 用来发现当前变量集无法完整表达的业务语义

## Harness 中的阶段划分

整个 harness 可以分为三段：

### 阶段一：单样本结构化

按样本顺序调用：

1. `SampleNormalizerSkill`
2. `DrivingConceptExtractorSkill`
3. `PropositionAttributionSkill`
4. `DecisionGrounderSkill`
5. `ChainFormalizerSkill`
6. `QualityAuditorSkill`

产出：

- 每个 case 的标准化结果
- 概念
- 命题
- 决策
- 链式规则
- 审计结果

补充行为：

- 每成功完成一个样本，会立即把该样本 `sample_id` 写入 `processed_sample_ids.json`
- 同时刷新 case checkpoint，避免重复处理已完成样本
- 下次启动 pipeline 时，会自动跳过这些已处理样本

### 阶段二：按模板拆分知识库

依据 `question_template` 将全部 case 分成：

- `avoid_collision`
- `least_likely_incident`
- `safest_action`

共享：

- 同一套 `proposition_catalog_v1.json`

分开执行：

- 规则查重
- catalog gap 统计
- 知识库导出

### 阶段三：知识库聚合

按每个知识库分别调用：

7. `RuleDeduplicatorSkill`
8. `CatalogExtensionRecommenderSkill`

最终生成：

- 每类任务自己的 `cases.json`
- 每类任务自己的 `rules.json`
- 每类任务自己的 `catalog_suggestions.json`
- 总体 `summary`

## 当前设计的优点

- skills 边界清晰，便于替换单个模块
- 共享统一命题变量集，便于跨任务复用
- 三类问题分库构建，避免跨任务错误查重
- 可以逐层评估：
  - 概念抽取是否正确
  - 命题归因是否正确
  - 决策 grounding 是否正确
  - 规则形式化是否满足业务语义

## 当前设计的局限

- `RuleDeduplicatorSkill` 目前是结构级去重，还不是语义级去重
- `CatalogExtensionRecommenderSkill` 目前只提出建议，不自动回写 catalog
- `QualityAuditorSkill` 是 LLM 审计，仍需配合 `gold_set` 才能做严谨评测
- 某些样本需要更细粒度的正向 `scene` 命题，当前 catalog 仍有缺口

## 推荐维护原则

- 新增命题前，先判断是否能映射到现有 catalog
- 若出现大量 `catalog_gaps`，优先补充 `scene` 命题
- 若最终规则中再次出现非 `scene` 前件，应优先检查：
  - `ChainFormalizerSkill`
  - `RuleDeduplicatorSkill`
  - `proposition_catalog_v1.json` 的命题类型定义
- 评估系统时，应始终以 `gold_set` 为准，而不是只看 LLM 审计分数

当前实现说明：

- 第一条已在 `PropositionAttributionSkill` 中实现：候选概念必须先尝试映射到现有 catalog，无法映射的概念才进入 `unmapped_concepts`
- 第二条已在 `skill_harness_pipeline.py` 与 `CatalogExtensionRecommenderSkill` 中实现：当某个知识库的未映射概念数量达到阈值时，会自动开启 `scene` 优先补充策略
