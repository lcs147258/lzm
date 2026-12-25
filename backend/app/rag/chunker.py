from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import jieba

# Register domain vocabulary so Jieba never fragments core food-enterprise entities
DOMAIN_TERMS = [
    "气调锁鲜盒", "锁鲜盒", "甜辣鸭脖", "香辣鸭脖", "鸭脖", "黑椒鸭锁骨", "鸭锁骨",
    "无骨藤椒鸡爪", "带骨藤椒鸡爪", "藤椒鸡爪", "五香酱牛肉", "酱牛肉", "牛腱子肉",
    "夫妻肺片", "秘制卤猪蹄", "卤猪蹄", "虎皮凤爪", "素卤拼盘", "素卤", "千页豆腐",
    "保质期", "隔夜", "未开封", "已开封", "拆封", "冷藏", "冷冻", "常温", "复热",
    "微波炉", "空气炸锅", "外卖", "美团外卖", "饿了么", "打包费", "满减", "团购券",
    "抖音团购", "美团团购", "会员日", "指导价", "加盟费", "履约保证金", "品牌保证金",
    "管理费", "区域保护", "冷链", "日配", "起订金额", "食安封签", "料肉分装", "蓄冷冰袋",
    "风幕展示柜", "日清销毁台账", "异常品质事件单", "过敏原", "防腐剂", "亚硝酸盐",
    "食物中毒", "私自改价", "缺斤少两", "保本", "回本周期", "盈亏平衡", "食品经营许可证",
]
for _term in DOMAIN_TERMS:
    jieba.add_word(_term, freq=10000)

STOPWORDS = {
    "的", "了", "呢", "吗", "啊", "吧", "呀", "和", "与", "及", "或", "在", "是", "有",
    "我", "你", "他", "她", "它", "们", "这", "那", "个", "些", "什么", "怎么", "怎样",
    "如何", "请问", "一下", "可以", "能否", "是不是", "有没有", "一般", "大概", "左右",
    "以及", "如果", "但是", "因为", "所以", "需要", "应该", "关于", "对于", "进行",
}


def tokenize_for_bm25(text: str) -> List[str]:
    """Chinese Jieba search-mode tokenization tuned for ParadeDB BM25 and FAQ matching."""
    raw = jieba.lcut_for_search(text.lower())
    tokens: List[str] = []
    for tok in raw:
        t = re.sub(r"[^\w\u4e00-\u9fff\.%-]+", "", tok).strip(".-")
        if not t or t in STOPWORDS:
            continue
        if len(t) == 1 and not t.isdigit() and not ("\u4e00" <= t <= "\u9fff"):
            continue
        tokens.append(t)
    return tokens


@dataclass
class ChildChunkSpec:
    chunk_index: int
    section_title: str
    content: str
    bm25_tokens: str
    char_count: int


@dataclass
class ParentChunkSpec:
    chunk_index: int
    section_title: str
    content: str
    char_count: int
    children: List[ChildChunkSpec] = field(default_factory=list)


def _split_markdown_sections(markdown_text: str) -> List[Tuple[str, str]]:
    """Split Markdown by # and ## chapters (keeping ### subheadings inside each chapter for 1200-char Parent chunks)."""
    lines = markdown_text.strip().splitlines()
    h1 = ""
    h2 = ""
    current_title = "正文"
    buf: List[str] = []
    sections: List[Tuple[str, str]] = []

    def flush() -> None:
        body = "\n".join(buf).strip()
        if body:
            sections.append((current_title, body))
        buf.clear()

    for line in lines:
        m = re.match(r"^(#{1,2})\s+(.+)$", line.strip())
        if m:
            flush()
            level = len(m.group(1))
            heading = m.group(2).strip()
            if level == 1:
                h1, h2 = heading, ""
            else:
                h2 = heading
            parts = [p for p in (h1, h2) if p]
            current_title = " > ".join(parts) if parts else heading
        else:
            buf.append(line)
    flush()
    return sections


def _window_split_text(text: str, max_chars: int, overlap: int) -> List[str]:
    """Sentence-aware sliding window splitter."""
    text = text.strip()
    if len(text) <= max_chars:
        return [text] if text else []

    # Split at paragraph / sentence boundaries first
    units = re.split(r"(?<=[。！？；\n])", text)
    units = [u.strip() for u in units if u.strip()]

    chunks: List[str] = []
    current = ""
    for unit in units:
        if len(current) + len(unit) + 1 <= max_chars:
            current = f"{current}\n{unit}".strip() if current else unit
        else:
            if current:
                chunks.append(current)
                tail = current[-overlap:] if overlap > 0 and len(current) > overlap else ""
                current = (tail + unit).strip() if len(tail) + len(unit) <= max_chars else unit
            else:
                # Hard slice overly long single sentence
                step = max(max_chars - overlap, 80)
                for start in range(0, len(unit), step):
                    piece = unit[start : start + max_chars].strip()
                    if piece:
                        chunks.append(piece)
                current = ""
    if current:
        chunks.append(current)
    return chunks


def split_markdown_parent_child(
    markdown_text: str,
    parent_size: int = 1200,
    parent_overlap: int = 120,
    child_size: int = 300,
    child_overlap: int = 50,
) -> List[ParentChunkSpec]:
    """
    Markdown heading-aware Parent-Child Chunker (Parent 1200 chars, Child 300 chars).
    Matches resume Project 2: retrieve fine-grained Child chunks -> return full Parent context.
    """
    sections = _split_markdown_sections(markdown_text)
    parents: List[ParentChunkSpec] = []
    parent_idx = 0

    for sec_title, sec_body in sections:
        p_texts = _window_split_text(sec_body, max_chars=parent_size, overlap=parent_overlap)
        for p_text in p_texts:
            full_parent = f"【{sec_title}】\n{p_text}"
            c_texts = _window_split_text(p_text, max_chars=child_size, overlap=child_overlap)
            children: List[ChildChunkSpec] = []
            for c_idx, c_text in enumerate(c_texts):
                child_content = f"【{sec_title}】{c_text}"
                bm25_toks = " ".join(tokenize_for_bm25(child_content))
                children.append(
                    ChildChunkSpec(
                        chunk_index=c_idx,
                        section_title=sec_title,
                        content=child_content,
                        bm25_tokens=bm25_toks,
                        char_count=len(child_content),
                    )
                )
            parents.append(
                ParentChunkSpec(
                    chunk_index=parent_idx,
                    section_title=sec_title,
                    content=full_parent,
                    char_count=len(full_parent),
                    children=children,
                )
            )
            parent_idx += 1

    return parents


def extract_domain_slots(text: str) -> Dict[str, List[str]]:
    """Extract structured food-enterprise business slots for FAQ secondary slot validation."""
    slot_lexicon: Dict[str, Dict[str, List[str]]] = {
        "product": {
            "鸭脖": ["鸭脖", "甜辣鸭脖", "香辣鸭脖"],
            "鸭锁骨": ["鸭锁骨", "锁骨", "黑椒鸭锁骨"],
            "鸡爪": ["藤椒鸡爪", "鸡爪", "无骨鸡爪", "带骨鸡爪"],
            "凤爪": ["虎皮凤爪", "凤爪"],
            "酱牛肉": ["酱牛肉", "五香酱牛肉", "牛肉", "牛腱"],
            "夫妻肺片": ["夫妻肺片", "肺片", "牛肚", "凉拌菜"],
            "猪蹄": ["卤猪蹄", "猪蹄"],
            "素卤": ["素卤", "藕片", "海带", "毛豆", "千页豆腐", "素鸡", "腐竹", "豆制品"],
        },
        "channel": {
            "外卖": ["外卖", "美团外卖", "饿了么", "骑手", "配送", "打包费", "满减"],
            "团购": ["团购", "抖音团购", "美团团购", "代金券", "核销"],
            "门店": ["门店", "到店", "堂食", "自提", "散装", "现捞", "展示柜", "闭店"],
            "团餐": ["团餐", "大宗", "企业福利", "年会采购", "批量采购"],
        },
        "time_cond": {
            "隔夜": ["隔夜", "过夜", "明天", "次日", "昨天", "第二天"],
            "未开封": ["未开封", "没拆封", "未拆封", "没开封", "原包装"],
            "已开封": ["已开封", "拆封", "开封后", "打开后", "吃剩"],
            "常温": ["常温", "室温", "外面", "桌上"],
            "冷藏": ["冷藏", "冰箱", "0～4", "0到4", "冷链"],
            "加热": ["加热", "复热", "微波炉", "空气炸锅", "蒸热", "煮热", "热吃"],
        },
        "policy_type": {
            "价格": ["多少钱", "价格", "售价", "标价", "一斤", "几折", "贵"],
            "保质期": ["保质期", "几天", "多久", "能放", "保存", "过期"],
            "加盟费": ["加盟费", "续约费", "加盟"],
            "保证金": ["保证金"],
            "区域保护": ["区域保护", "保护半径", "多少米"],
            "规格": ["多少克", "多重", "净重", "净含量", "规格", "起称"],
            "配料过敏原": ["配料", "过敏原", "花生", "芝麻", "防腐剂", "大豆"],
            "退换货": ["退换", "退货", "退款", "赔付", "补发"],
        },
    }

    found: Dict[str, List[str]] = {k: [] for k in slot_lexicon}
    for slot_name, values_map in slot_lexicon.items():
        for canonical, keywords in values_map.items():
            if any(kw in text for kw in keywords):
                found[slot_name].append(canonical)
    return found
