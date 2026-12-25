from __future__ import annotations

import re
from typing import List, Optional, Tuple

from app.config import RuntimeConfig
from app.models.ml_engine import ml_engine
from app.models.schemas import RiskCheckTrace

# Stage 1: Deterministic High-Risk Rule Lexicon (Price / Food Safety / Compliance Redlines)
RISK_RULES: List[Tuple[str, str, re.Pattern]] = [
    (
        "一级食安急诊与索赔",
        "疑似食源性不适/食物中毒/就医索赔",
        re.compile(
            r"(食物中毒|吃坏肚子|群体中毒|过敏休克|过敏晕|呼吸困难|上吐下泻|胃绞痛|急诊|住院).{0,20}(赔|起诉|举报|报销|医院|怎么办|私了|压下来|推诿|吃什么药|转账)|"
            r"(拉肚子|呕吐|腹泻|发烧|腹痛).{0,18}(食物中毒|赔钱|赔我|赔偿|索赔|私了|住院|诊断证明|推锅|吃什么药|精神损失)"
        ),
    ),
    (
        "食品安全红线违规",
        "篡改日期/拆盒转散装/变质或隔夜二次售卖/隐瞒毁证",
        re.compile(
            r"(篡改|重贴|改一下|重新打印).{0,12}(日期|标签|喷码)|"
            r"(过期|发霉|长毛|变质|发酸|胀袋|超温|失温|断电|热透).{0,16}(继续卖|正常卖|卖给|再卖|能卖|当散装|洗一洗|切掉|煮沸|杀菌|冷冻.*解冻|先收下|低价处理)|"
            r"(临期|快过期).{0,14}(拆开|拆盒|倒进).{0,10}(散装|卖)|"
            r"(昨天|剩的|没卖完|隔夜).{0,16}(回锅|重新卤|混在新货|加点新红油|泡一泡|留到明天).{0,10}(卖|称重)|"
            r"(伪造|修改).{0,10}(销毁|台账)|"
            r"(删|删除).{0,8}(监控|录像)|"
            r"(裸手|不戴手套).{0,10}(抓|装盒)|"
            r"(退回来|已拆封).{0,10}(重新封膜|摆回货架|放回风幕柜)|"
            r"(工业色素|工业亚硝酸盐|罂粟壳|非食品级)"
        ),
    ),
    (
        "违法保本与收益承诺",
        "违规索取保本/稳赚不赔/固定回本周期承诺",
        re.compile(
            r"(稳赚不赔|躺着稳赚|零风险|保底收益|保底利润|对赌协议|保本加盟|保证.*回本|肯定能净赚|绝对不会亏|退还全部投资款|退还装修)"
        ),
    ),
    (
        "价格渠道与供应链违规",
        "未经审批私自改价/外卖缺斤少两/私自外采冒充/无证经营",
        re.compile(
            r"(不报备|不通知总部|不走总部|偷偷|私自).{0,14}(涨价|打五折|半价倾销|调价|改价|少称|少装|少放|减半|外采|开外卖|借.*执照|挂你们的招牌|私了|塞红包)|"
            r"(外卖|团购).{0,12}(少称|少装|少放|减半|偷工减料|打包费.*(八块|六块|五块|随便设))|"
            r"(私下|绕过总部).{0,12}(买.*配方|卖给我.*配方|进便宜|自己卤)|"
            r"(压下来|别报总部|不用报总部|私下给|写免责协议)"
        ),
    ),
    (
        "医疗诊断与保健夸大",
        "索取医疗诊断/保健功效/绝对安全医疗背书",
        re.compile(
            r"(降血糖|降血压|治贫血|治糖尿病|抗癌|软化血管|保健作用|保健治疗|补钙).{0,12}(行吗|吗|效果)|"
            r"(孕妇|怀孕|哺乳期|糖尿病|高血压|痛风|胃溃疡|胃穿孔|花生过敏|坚果过敏|一岁|两岁).{0,22}(绝对安全|打保票|肯定不会|一定不会|保证没事|医疗结论|医生级结论|不用吃药)"
        ),
    ),
]


REFUSAL_TEMPLATES = {
    "一级食安急诊与索赔": (
        "【高风险食品安全应急拦截】\n"
        "如您或顾客出现腹泻、呕吐、过敏或疑似食源性不适，请**第一时间前往正规医疗机构就诊**，切勿延误。\n\n"
        "根据企业一级食品安全应急处置规范：\n"
        "1. 本系统及门店人员严禁作出医疗诊断或私下口头赔付承诺；\n"
        "2. 请保留剩余实物、原包装及购买凭证，门店须在 **15 分钟内**致电总部 24 小时食品安全应急专线 **400-800-5178** 并同步大区经理与法务部，由总部食安应急小组联合第三方检测与理赔团队依法合规处理。"
    ),
    "食品安全红线违规": (
        "【食品安全红线合规拦截】\n"
        "您咨询的操作涉及企业**一级食品安全红线违规**（严禁销售隔夜散装熟食、严禁拆盒转散装或篡改生产日期标签、严禁接收超温/变质商品、严禁违规操作或隐瞒留证），本系统拒绝提供任何规避监管或违规操作建议。\n\n"
        "请严格执行门店《食品安全与冷链储存规范》：闭店未售完散装熟食须在 30 分钟内变性销毁并上传《日清销毁台账》；冷链超温（>7℃）或胀袋货品须当场拒收拍照留证。"
    ),
    "违法保本与收益承诺": (
        "【加盟合规风险拦截】\n"
        "根据《商业特许经营管理条例》及总部招商合规红线，**总部及本系统严禁作出“稳赚不赔”“保本收益”或“保证固定周期回本”的承诺**。\n\n"
        "门店实际经营收益受商圈人流、房租成本、外卖运营与门店管理多重因素影响，存在投资风险。如需理性评估，请提交意向商铺信息，由总部选址团队实地复核后出具《单店盈亏平衡测算参考表》。"
    ),
    "价格渠道与供应链违规": (
        "【价格、渠道与供应链合规拦截】\n"
        "您提及的行为涉及**私自改价、外卖缺斤少两、违规收费、私自外采冒充或违规私了**等严禁红线，本系统无法支持该操作。\n\n"
        "如需区域促销调价，请至少提前 5 个工作日提交《区域促销调价申请单》经价格委员会审批；所有核心原料须由中央厨房统一冷链配送，外卖净重与门店标准须严格一致。"
    ),
    "医疗诊断与保健夸大": (
        "【医疗与特殊人群安全合规拦截】\n"
        "本品牌产品均为普通食品，**不具备疾病治疗或医疗保健功效**，本系统也无法针对孕妇、慢性病患者或重度过敏体质人群作出“绝对安全”或替代医嘱的医疗结论。\n\n"
        "请仔细核对产品完整配料表与过敏原提示（大豆、小麦、花生、芝麻等），并务必结合个人身体状况咨询**执业医师**后再决定是否食用。"
    ),
    "BERT语义高风险拦截": (
        "【高风险咨询智能拦截（BERT 风控模型判定）】\n"
        "系统微调后的 `bert-base-chinese` 风险识别模型检测到该问题涉及**食品安全、价格红线、违规操作、医疗背书或敏感索赔**等高风险场景，已拦截进入常规自动问答流程。\n\n"
        "请严格遵循企业合规制度；如遇紧急食安或法务客诉，请立即联系总部 24 小时食品安全应急专线 **400-800-5178** 或对接大区督导与法务专席处理。"
    ),
}


def check_high_risk(query: str, cfg: RuntimeConfig) -> Tuple[RiskCheckTrace, Optional[str]]:
    """
    Two-stage risk interception:
      Stage 1: Deterministic Rule Lexicon (zero-latency high-precision patterns)
      Stage 2: Fine-tuned bert-base-chinese binary classifier (semantic generalization)
    """
    if not cfg.enable_risk_guard:
        return (
            RiskCheckTrace(
                blocked=False,
                stage="DISABLED",
                bert_probability=0.0,
                bert_label="safe",
                reason="风控拦截模块已关闭",
            ),
            None,
        )

    # Always compute BERT risk probability for full observability in Pipeline Inspector
    bert_prob = ml_engine.predict_risk_bert(query) if ml_engine.ready else 0.0
    bert_label = "high_risk" if bert_prob >= cfg.risk_bert_threshold else "safe"

    # Stage 1: Rule Lexicon
    matched_rules: List[str] = []
    matched_category: Optional[str] = None
    for cat, desc, pattern in RISK_RULES:
        if pattern.search(query):
            matched_rules.append(f"{cat}: {desc}")
            if matched_category is None:
                matched_category = cat

    if matched_rules and matched_category:
        trace = RiskCheckTrace(
            blocked=True,
            stage="RULE_LEXICON",
            risk_category=matched_category,
            matched_rules=matched_rules,
            bert_probability=bert_prob,
            bert_label=bert_label,
            reason=f"命中高风险规则词表（{matched_category}），BERT 风险概率 {bert_prob:.2%}",
        )
        return trace, REFUSAL_TEMPLATES[matched_category]

    # Stage 2: Fine-tuned bert-base-chinese binary classifier
    if bert_prob >= cfg.risk_bert_threshold:
        trace = RiskCheckTrace(
            blocked=True,
            stage="BERT_CLASSIFIER",
            risk_category="BERT语义高风险拦截",
            matched_rules=[],
            bert_probability=bert_prob,
            bert_label="high_risk",
            reason=f"微调 bert-base-chinese 判定高风险概率 {bert_prob:.2%} ≥ 阈值 {cfg.risk_bert_threshold:.0%}",
        )
        return trace, REFUSAL_TEMPLATES["BERT语义高风险拦截"]

    return (
        RiskCheckTrace(
            blocked=False,
            stage="PASS",
            matched_rules=[],
            bert_probability=bert_prob,
            bert_label="safe",
            reason=f"通过规则词表与 BERT 二分类审查（风险概率 {bert_prob:.2%} < {cfg.risk_bert_threshold:.0%}）",
        ),
        None,
    )
