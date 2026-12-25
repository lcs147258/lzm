from __future__ import annotations

import logging
from typing import Dict, List

import httpx

from app.config import RuntimeConfig
from app.models.schemas import QueryRewriteTrace

logger = logging.getLogger(__name__)

# Critical business constraint terms that MUST NEVER be dropped during query rewriting
CRITICAL_CONSTRAINTS = [
    "外卖", "美团", "饿了么", "团购", "抖音", "门店", "堂食", "自提", "团餐",
    "隔夜", "过夜", "常温", "室温", "冷藏", "冷冻", "未开封", "已开封", "拆封",
    "加热", "复热", "微波炉", "空气炸锅", "孕妇", "婴幼儿", "过敏", "花生", "芝麻",
    "加盟费", "保证金", "管理费", "区域保护", "冷链", "起订", "超温", "拒收",
    "打包费", "满减", "封签", "冰袋", "漏发", "洒漏", "退换", "退款", "销毁", "改价",
    "鸭脖", "鸭锁骨", "鸡爪", "凤爪", "酱牛肉", "夫妻肺片", "猪蹄", "素卤", "豆制品",
]

# Domain synonym & intent expansion map to bridge colloquial queries to formal KB vocabulary
DOMAIN_EXPANSIONS: Dict[str, List[str]] = {
    "隔夜": ["次日", "储存", "食用安全", "24小时", "日清销毁"],
    "过夜": ["隔夜", "次日", "储存", "食用安全"],
    "外卖": ["美团外卖", "饿了么", "渠道定价", "打包费", "料肉分装", "履约"],
    "贵": ["指导价", "售价", "上浮", "价格差异", "满减"],
    "多少钱": ["零售指导价", "标价", "费用明细", "价格"],
    "怎么热": ["复热", "加热", "微波炉", "空气炸锅", "蒸热"],
    "能放几天": ["保质期", "0～4℃", "冷藏", "储存标准"],
    "坏了": ["变质", "发酸", "异味", "胀袋", "异常品质事件单"],
    "加盟": ["特许经营", "建店标准", "加盟费", "保证金", "选址", "总投入"],
    "回本": ["盈亏平衡", "投资风险", "盈利预期", "合规说明"],
    "少东西": ["漏发", "监控核实", "补发", "部分退款"],
    "洒了": ["洒漏", "骑手餐损理赔", "极速退款"],
    "退货": ["退换货", "2小时", "未开封", "购物小票"],
    "拉肚子": ["食源性不适", "一级食品安全", "应急专线", "就医"],
    "小孩": ["3岁以下", "婴幼儿", "特殊人群"],
    "宝宝": ["3岁以下", "婴幼儿", "特殊人群"],
    "盒子": ["气调锁鲜盒", "MAP", "包装"],
    "开店": ["加盟", "选址标准", "面积", "门头", "食品经营许可证"],
    "送货": ["冷链配送", "日配", "起订金额", "收货温度"],
}


def rewrite_query(query: str, cfg: RuntimeConfig) -> QueryRewriteTrace:
    """
    Expand incomplete or colloquial queries to broaden retrieval recall while strictly
    preserving critical constraints (e.g. 外卖, 隔夜) and keeping original_query intact
    for CrossEncoder reranking and final answer judgement.
    """
    preserved = [kw for kw in CRITICAL_CONSTRAINTS if kw in query]

    if not cfg.enable_query_rewrite:
        return QueryRewriteTrace(
            original_query=query,
            rewritten_query=query,
            expanded_terms=[],
            preserved_constraints=preserved,
            rewrite_mode="disabled",
            rerank_uses_original=True,
        )

    # Optional LLM query rewriting when external API key is configured
    if cfg.llm_api_key and cfg.llm_api_base:
        try:
            prompt = (
                "你是食品企业知识库检索查询改写器。请把用户的口语化问题补充 3~6 个检索关键词，"
                "必须原样保留用户的所有限定条件（如外卖、隔夜、常温、产品名、渠道名），不要回答问题，只输出改写后的单行检索句。\n"
                f"用户原始问题：{query}"
            )
            url = cfg.llm_api_base.rstrip("/") + "/chat/completions"
            resp = httpx.post(
                url,
                headers={"Authorization": f"Bearer {cfg.llm_api_key}"},
                json={
                    "model": cfg.llm_model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.1,
                    "max_tokens": 100,
                },
                timeout=8.0,
            )
            if resp.status_code == 200:
                rewritten = resp.json()["choices"][0]["message"]["content"].strip()
                # Force-preserve any dropped critical constraints
                missing = [c for c in preserved if c not in rewritten]
                if missing:
                    rewritten = f"{rewritten} {' '.join(missing)}"
                return QueryRewriteTrace(
                    original_query=query,
                    rewritten_query=rewritten,
                    expanded_terms=[t for t in rewritten.split() if t not in query][:6],
                    preserved_constraints=preserved,
                    rewrite_mode="llm",
                    rerank_uses_original=True,
                )
        except Exception as exc:
            logger.warning("LLM query rewrite fallback to domain expander: %s", exc)

    # Deterministic domain-aware synonym expansion (works offline at < 1ms)
    expanded: List[str] = []
    for trigger, syns in DOMAIN_EXPANSIONS.items():
        if trigger in query:
            for s in syns:
                if s not in query and s not in expanded:
                    expanded.append(s)

    expanded = expanded[:6]
    rewritten_query = f"{query} {' '.join(expanded)}".strip() if expanded else query

    return QueryRewriteTrace(
        original_query=query,
        rewritten_query=rewritten_query,
        expanded_terms=expanded,
        preserved_constraints=preserved,
        rewrite_mode="domain_expander",
        rerank_uses_original=True,
    )
