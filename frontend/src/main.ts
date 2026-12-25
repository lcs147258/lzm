import './style.css';
import {
  api,
  type ChatResponse,
  type DocSummary,
  type EvalRunRecord,
  type FaqItem,
  type SystemStatus,
} from './api';
import { FoodRagStage } from './webgl/FoodRagStage';

// ---------------------------------------------------------------------------
// Utilities
// ---------------------------------------------------------------------------
function esc(str: string): string {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function renderMarkdownLite(md: string): string {
  const lines = md.split('\n');
  const out: string[] = [];
  let inList = false;

  for (const raw of lines) {
    const ln = raw.trim();
    if (!ln) {
      if (inList) {
        out.push('</ul>');
        inList = false;
      }
      continue;
    }
    const formatted = esc(ln)
      .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
      .replace(/\*(.+?)\*/g, '<em>$1</em>')
      .replace(/`(.+?)`/g, '<code>$1</code>')
      .replace(/\[(\d+)\]/g, '<span class="cite-chip">[$1]</span>');

    if (ln.startsWith('- ') || ln.startsWith('• ')) {
      if (!inList) {
        out.push('<ul>');
        inList = true;
      }
      out.push(`<li>${formatted.slice(2)}</li>`);
    } else {
      if (inList) {
        out.push('</ul>');
        inList = false;
      }
      out.push(`<p>${formatted}</p>`);
    }
  }
  if (inList) out.push('</ul>');
  return out.join('');
}

function tierClass(decision: string): string {
  if (decision === 'FAQ_FAST_PATH') return 'is-faq';
  if (decision === 'HIGH_CONFIDENCE') return 'is-high';
  if (decision === 'CONSERVATIVE') return 'is-conservative';
  return 'is-refuse';
}

function pct(val: number | undefined | null): string {
  if (val === undefined || val === null || Number.isNaN(val)) return '--';
  return `${(val * 100).toFixed(1)}%`;
}

// ---------------------------------------------------------------------------
// 1. Pinned 3D WebGL Scrollytelling Hero (NomadaToast Editorial DNA)
// ---------------------------------------------------------------------------
const heroSection = document.getElementById('hero-scrolly') as HTMLElement;
const canvas = document.getElementById('webgl-stage') as HTMLCanvasElement;
const header = document.getElementById('site-header') as HTMLElement;
const studioSection = document.getElementById('studio') as HTMLElement;

const stageOverlays = Array.from(document.querySelectorAll<HTMLElement>('.stage-overlay'));
const railDots = Array.from(document.querySelectorAll<HTMLButtonElement>('.rail-dot'));
const navLinks = Array.from(document.querySelectorAll<HTMLAnchorElement>('.pill-link'));

const prefersReducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const stage = new FoodRagStage(canvas);

let targetProgress = 0;
let currentProgress = 0;
let lastProgress = 0;
let velocity = 0;
let targetMouseX = 0;
let targetMouseY = 0;
let currentMouseX = 0;
let currentMouseY = 0;

function computeTargetProgress(): number {
  const rect = heroSection.getBoundingClientRect();
  const maxScroll = Math.max(heroSection.offsetHeight - window.innerHeight, 1);
  return Math.max(0, Math.min(1, -rect.top / maxScroll));
}

function stageWeight(p: number, start: number, inEnd: number, outStart: number, end: number): number {
  if (p <= start || p >= end) return 0;
  if (p < inEnd) {
    const t = (p - start) / Math.max(inEnd - start, 1e-4);
    return t * t * (3 - 2 * t);
  }
  if (p <= outStart) return 1;
  const t = 1 - (p - outStart) / Math.max(end - outStart, 1e-4);
  return t * t * (3 - 2 * t);
}

function updateStageOverlays(p: number): void {
  const w0 = p < 0.25 ? 1 - Math.max(0, (p - 0.14) / 0.11) : 0;
  const w1 = stageWeight(p, 0.26, 0.37, 0.58, 0.69);
  const w2 = p > 0.66 ? Math.min(1, (p - 0.66) / 0.14) : 0;

  const weights = [
    Math.max(0, Math.min(1, w0 * w0 * (3 - 2 * w0))),
    Math.max(0, Math.min(1, w1)),
    Math.max(0, Math.min(1, w2 * w2 * (3 - 2 * w2))),
  ];
  const isDesktop = window.innerWidth > 820;

  stageOverlays.forEach((el, idx) => {
    const w = weights[idx] ?? 0;
    const isInteractive = w > 0.4 && (idx === 0 || idx === 2);
    el.style.opacity = w.toFixed(3);
    const yOffset = (1 - w) * 24;
    el.style.transform = isDesktop
      ? `translate3d(0, calc(-48% + ${yOffset.toFixed(1)}px), 0)`
      : `translate3d(0, ${yOffset.toFixed(1)}px, 0)`;
    el.classList.toggle('is-interactive', isInteractive);
    el.setAttribute('aria-hidden', w < 0.05 ? 'true' : 'false');
  });

  const activeStage = p < 0.30 ? 0 : p < 0.66 ? 1 : 2;
  railDots.forEach((dot, idx) => dot.classList.toggle('is-active', idx === activeStage));

  const studioTop = studioSection.getBoundingClientRect().top;
  header.classList.toggle('is-light-surface', studioTop <= 78);
}

const STAGE_TARGETS = [0.0, 0.48, 0.90];
railDots.forEach((dot) => {
  dot.addEventListener('click', () => {
    const idx = Number(dot.dataset.stageJump || 0);
    const maxScroll = Math.max(heroSection.offsetHeight - window.innerHeight, 1);
    window.scrollTo({
      top: heroSection.offsetTop + (STAGE_TARGETS[idx] ?? 0) * maxScroll,
      behavior: prefersReducedMotion ? 'auto' : 'smooth',
    });
  });
});

// Active nav tracking
const trackedSections = ['studio', 'knowledge', 'evaluation', 'architecture']
  .map((id) => document.getElementById(id))
  .filter((el): el is HTMLElement => Boolean(el));

const navObserver = new IntersectionObserver(
  (entries) => {
    const visible = entries
      .filter((e) => e.isIntersecting)
      .sort((a, b) => b.intersectionRatio - a.intersectionRatio)[0];
    if (!visible) return;
    navLinks.forEach((link) => link.classList.toggle('is-active', link.dataset.nav === visible.target.id));
  },
  { rootMargin: '-22% 0px -45% 0px', threshold: [0.08, 0.35] },
);
trackedSections.forEach((sec) => navObserver.observe(sec));

const revealObserver = new IntersectionObserver(
  (entries) => {
    entries.forEach((e) => {
      if (e.isIntersecting) {
        e.target.classList.add('is-visible');
        revealObserver.unobserve(e.target);
      }
    });
  },
  { threshold: 0.08 },
);
document.querySelectorAll('.reveal').forEach((el) => revealObserver.observe(el));

window.addEventListener(
  'pointermove',
  (ev) => {
    if (prefersReducedMotion) return;
    targetMouseX = (ev.clientX / Math.max(window.innerWidth, 1)) * 2 - 1;
    targetMouseY = -((ev.clientY / Math.max(window.innerHeight, 1)) * 2 - 1);
  },
  { passive: true },
);
window.addEventListener('scroll', () => { targetProgress = computeTargetProgress(); }, { passive: true });
window.addEventListener('resize', () => {
  stage.resize();
  targetProgress = computeTargetProgress();
  updateStageOverlays(currentProgress);
});

const startTime = performance.now();
function animate(now: number): void {
  const time = prefersReducedMotion ? 0 : (now - startTime) * 0.001;
  const damp = prefersReducedMotion ? 1 : 0.085;
  currentProgress += (targetProgress - currentProgress) * damp;
  velocity = (currentProgress - lastProgress) * 40;
  lastProgress = currentProgress;
  currentMouseX += (targetMouseX - currentMouseX) * 0.06;
  currentMouseY += (targetMouseY - currentMouseY) * 0.06;

  updateStageOverlays(currentProgress);
  stage.update(currentProgress, time, currentMouseX, currentMouseY, velocity);
  requestAnimationFrame(animate);
}
targetProgress = computeTargetProgress();
currentProgress = targetProgress;
updateStageOverlays(currentProgress);
requestAnimationFrame(animate);

// ---------------------------------------------------------------------------
// 2. Application State
// ---------------------------------------------------------------------------
const sessionId = `session-${Math.random().toString(36).slice(2, 10)}`;
let chatHistory: Array<{ id: number; query: string; response: ChatResponse }> = [];
let activeStreamTurn: { id: number; query: string; statusLabel: string; streamingText: string } | null = null;
let selectedTurnId: number | null = null;
let inspectorTab: 'overview' | 'retrieval' | 'claims' = 'overview';
let currentFaqCat = '全部';
let currentFaqQuery = '';
let activeEvalPollTimer: number | null = null;
let selectedEvalRunId: number | null = null;
let systemReady = false;

// ---------------------------------------------------------------------------
// 3. System Status Polling & Architecture Telemetry
// ---------------------------------------------------------------------------
const headerDot = document.getElementById('header-status-dot') as HTMLElement;
const readinessRibbon = document.getElementById('readiness-ribbon') as HTMLElement;
const readinessText = document.getElementById('readiness-text') as HTMLElement;
const archGrid = document.getElementById('arch-status-grid') as HTMLElement;

function renderArchitectureStatus(st: SystemStatus): void {
  systemReady = st.ready;
  headerDot.classList.toggle('is-ready', st.ready);
  readinessRibbon.classList.toggle('is-ready', st.ready);

  if (st.ready) {
    readinessText.textContent = `引擎就绪 · ParadeDB (${st.database.pg_search_version}) + pgvector (${st.database.pgvector_version}) + 4 组模型在线 · 当前生成：${st.llm.model}`;
  } else {
    readinessText.textContent = `初始化中（${st.phase}）：${st.message}`;
  }

  const heroStats = document.getElementById('hero-live-stats');
  if (heroStats && st.stats.documents > 0) {
    heroStats.textContent = `已实时索引 ${st.stats.documents} 份企业手册（${st.stats.parent_chunks} 父块 / ${st.stats.child_chunks} 子块）与 ${st.stats.faqs} 条高频 FAQ，经 RRF 与 CrossEncoder 原始问句精排。`;
  }

  const statDocs = document.getElementById('stat-docs');
  const statFaqs = document.getElementById('stat-faqs');
  const statEvals = document.getElementById('stat-evals');
  if (statDocs) statDocs.textContent = `${st.stats.documents} / ${st.stats.parent_chunks} / ${st.stats.child_chunks}`;
  if (statFaqs) statFaqs.textContent = `${st.stats.faqs}`;
  if (statEvals) statEvals.textContent = `${st.benchmarks.rag_eval_size} + ${st.benchmarks.intent_eval_size}`;

  const modelsHtml = Object.entries(st.models)
    .map(([key, m]) => {
      const tagCls = m.state === 'ready' ? 'is-ok' : m.state === 'error' ? 'is-bad' : 'is-amber';
      const extra = m.macro_f1 ? ` · Macro-F1 ${m.macro_f1}` : m.dim ? ` · ${m.dim}维` : '';
      return `
        <div class="trace-kv" style="display:flex;justify-content:space-between;align-items:center;margin-top:6px;">
          <span><strong>${esc(key)}</strong> <code>${esc(m.model)}</code>${extra}</span>
          <span class="slot-tag ${tagCls}">${esc(m.state)}</span>
        </div>`;
    })
    .join('');

  archGrid.innerHTML = `
    <article class="arch-card">
      <span class="mono-label">DATABASE · PARADEDB + PGVECTOR</span>
      <h3>混合检索引擎（单库双索引）</h3>
      <p><strong>${esc(st.database.engine)}</strong>，已启用 <code>pgvector ${esc(st.database.pgvector_version)}</code>（HNSW 余弦向量索引）与 <code>pg_search ${esc(st.database.pg_search_version)}</code>（BM25 倒排索引，查询模式 <code>${esc(st.database.bm25_mode)}</code>）。</p>
      <div class="tag-row">
        <span class="slot-tag">父块 ${st.chunking.parent_size} 字</span>
        <span class="slot-tag">子块 ${st.chunking.child_size} 字</span>
        <span class="slot-tag">RRF k=${st.chunking.rrf_k}</span>
      </div>
    </article>

    <article class="arch-card">
      <span class="mono-label">ML MODELS · 4 组真实开源模型</span>
      <h3>检索、精排、复核与风控模型</h3>
      ${modelsHtml}
    </article>

    <article class="arch-card">
      <span class="mono-label">CACHE · GENERATION · RAGAS</span>
      <h3>Redis 缓存、生成引擎与评测框架</h3>
      <p>
        <strong>Redis 7：</strong>${st.redis.connected ? '已连接' : '未连接'}（缓存命中 ${st.redis.cache_hits} 次 / 未命中 ${st.redis.cache_misses} 次 / 活跃键 ${st.redis.cached_keys}）<br/>
        <strong>生成模式：</strong>${esc(st.llm.model)}<br/>
        <strong>RAGAS 框架：</strong>${st.ragas.available ? `已集成 v${esc(st.ragas.version)}` : '离线兼容模式'} + Claim 级核验
      </p>
    </article>
  `;
}

async function pollStatus(): Promise<void> {
  try {
    const st = await api.getStatus();
    renderArchitectureStatus(st);
    if (!st.ready) {
      setTimeout(pollStatus, 3000);
    } else {
      loadDocuments();
      loadFaqs();
      loadEvalRuns();
    }
  } catch {
    readinessText.textContent = '等待后端容器启动中，自动重试…';
    setTimeout(pollStatus, 3500);
  }
}

// ---------------------------------------------------------------------------
// 4. Live RAG Q&A Studio & Pipeline Inspector
// ---------------------------------------------------------------------------
const chatMessagesEl = document.getElementById('chat-messages') as HTMLElement;
const chatForm = document.getElementById('studio-chat-form') as HTMLFormElement;
const chatInput = document.getElementById('studio-chat-input') as HTMLInputElement;
const chatSubmitBtn = document.getElementById('studio-chat-submit') as HTMLButtonElement;
const chatCacheCheckbox = document.getElementById('chat-use-cache') as HTMLInputElement;
const inspectorBodyEl = document.getElementById('inspector-body') as HTMLElement;
const inspectorPillEl = document.getElementById('inspector-decision-pill') as HTMLElement;

function renderInspector(resp: ChatResponse | null): void {
  if (!resp) {
    inspectorPillEl.textContent = '等待提问';
    inspectorPillEl.className = 'inspector-badge';
    return;
  }

  inspectorPillEl.textContent = `${resp.decision_label} · ${resp.latency_ms}ms`;
  inspectorPillEl.className = `tier-pill ${tierClass(resp.decision)}`;

  if (inspectorTab === 'overview') {
    const riskPct = Math.round(resp.risk_trace.bert_probability * 100);
    const qSlotsHtml = Object.entries(resp.faq_trace.query_slots || {})
      .flatMap(([k, vals]) => vals.map((v) => `<span class="slot-tag is-amber">${esc(k)}:${esc(v)}</span>`))
      .join('');
    const fSlotsHtml = Object.entries(resp.faq_trace.faq_slots || {})
      .flatMap(([k, vals]) => vals.map((v) => `<span class="slot-tag">${esc(k)}:${esc(v)}</span>`))
      .join('');

    inspectorBodyEl.innerHTML = `
      <div class="trace-block">
        <div class="trace-block-head">
          <span class="trace-block-title">01 · 高风险咨询拦截（规则词表 + 微调 BERT）</span>
          <span class="slot-tag ${resp.risk_trace.blocked ? 'is-bad' : 'is-ok'}">${resp.risk_trace.blocked ? '已拦截' : '安全放行'}</span>
        </div>
        <div class="trace-kv">
          判定阶段：<strong>${esc(resp.risk_trace.stage)}</strong> · BERT 风险概率：<strong>${riskPct}%</strong><br/>
          说明：${esc(resp.risk_trace.reason)}
        </div>
        <div class="meter-bar"><div class="meter-fill ${resp.risk_trace.blocked ? 'is-risk' : 'is-ok'}" style="width:${Math.max(4, riskPct)}%"></div></div>
      </div>

      <div class="trace-block">
        <div class="trace-block-head">
          <span class="trace-block-title">02 · 102 条高频 FAQ 快速通道（槽位校验 + BGE-Small）</span>
          <span class="slot-tag ${resp.faq_trace.hit ? 'is-ok' : 'is-amber'}">${resp.faq_trace.hit ? '命中直出' : '转入全链路RAG'}</span>
        </div>
        <div class="trace-kv">
          ${
            resp.faq_trace.candidate_faq_code
              ? `最接近候选：<strong>${esc(resp.faq_trace.candidate_faq_code)}</strong>「${esc(resp.faq_trace.candidate_question || '')}」<br/>
                 BM25 得分：<strong>${resp.faq_trace.bm25_score}</strong> · BGE-Small 语义分：<strong>${resp.faq_trace.semantic_score}</strong><br/>
                 槽位校验：<strong>${resp.faq_trace.slot_passed ? '通过' : '拦截'}</strong>（${esc(resp.faq_trace.slot_reason)}）`
              : esc(resp.faq_trace.reject_reason || '未触发 FAQ 匹配')
          }
          ${resp.faq_trace.reject_reason && resp.faq_trace.candidate_faq_code ? `<br/>未直出原因：${esc(resp.faq_trace.reject_reason)}` : ''}
        </div>
        ${qSlotsHtml ? `<div class="tag-row"><span class="muted-note">用户槽位：</span>${qSlotsHtml}</div>` : ''}
        ${fSlotsHtml ? `<div class="tag-row"><span class="muted-note">候选槽位：</span>${fSlotsHtml}</div>` : ''}
      </div>

      <div class="trace-block">
        <div class="trace-block-head">
          <span class="trace-block-title">03 · 查询改写与原始约束保留</span>
          <span class="slot-tag">${esc(resp.rewrite_trace.rewrite_mode)}</span>
        </div>
        <div class="trace-kv">
          <strong>原始问题（重排与判定基准）：</strong>${esc(resp.rewrite_trace.original_query)}<br/>
          <strong>召回扩展问句：</strong>${esc(resp.rewrite_trace.rewritten_query)}
        </div>
        <div class="tag-row">
          <span class="slot-tag is-ok">CrossEncoder 使用原始问句重排 ✓</span>
          ${(resp.rewrite_trace.preserved_constraints || []).map((c) => `<span class="slot-tag is-amber">锁定约束: ${esc(c)}</span>`).join('')}
        </div>
      </div>

      <div class="trace-block">
        <div class="trace-block-head">
          <span class="trace-block-title">04 · 置信度决策与事实支撑度</span>
          <span class="slot-tag">${esc(resp.generation_mode)}</span>
        </div>
        <div class="trace-kv">
          最终策略：<strong>${esc(resp.decision_label)}</strong> · 置信度：<strong>${(resp.confidence * 100).toFixed(1)}%</strong> · 事实支撑率：<strong>${pct(resp.fact_support_rate)}</strong> · Redis缓存：<strong>${resp.cache_hit ? '命中' : '未命中'}</strong>
        </div>
      </div>
    `;
  } else if (inspectorTab === 'retrieval') {
    if (!resp.citations.length) {
      inspectorBodyEl.innerHTML = `<div class="inspector-empty"><p>当前答复无知识库召回片段（已被高风险风控拦截或检索结果为空）。</p></div>`;
      return;
    }
    inspectorBodyEl.innerHTML = resp.citations
      .map(
        (c) => `
      <div class="cite-detail-card">
        <div class="trace-block-head">
          <span class="trace-block-title">[${c.citation_id}] ${esc(c.doc_code)} · ${esc(c.doc_title)}</span>
          <span class="slot-tag is-amber">CrossEncoder ${c.rerank_score.toFixed(3)}</span>
        </div>
        <div class="trace-kv"><strong>章节：</strong>${esc(c.section_title)}</div>
        <div class="cite-scores-row">
          <span class="meta-chip">pgvector: ${c.vector_rank ? `#${c.vector_rank} (${c.vector_score})` : '未入前12'}</span>
          <span class="meta-chip">ParadeDB BM25: ${c.bm25_rank ? `#${c.bm25_rank} (${c.bm25_score})` : '未入前12'}</span>
          <span class="meta-chip">RRF: ${c.rrf_score.toFixed(4)}</span>
        </div>
        <div class="chunk-excerpt"><strong>命中子块 (300字)：</strong>\n${esc(c.child_snippet)}</div>
        <details class="parent-expand">
          <summary>展开对应完整父块上下文（Parent #${c.parent_id}）</summary>
          <div class="chunk-excerpt">${esc(c.parent_content)}</div>
        </details>
      </div>`,
      )
      .join('');
  } else {
    if (!resp.claims.length) {
      inspectorBodyEl.innerHTML = `<div class="inspector-empty"><p>当前答复属于合规拒答或无事实论断拆分，事实支撑率 100%。</p></div>`;
      return;
    }
    inspectorBodyEl.innerHTML = `
      <div class="trace-block">
        <div class="trace-block-head">
          <span class="trace-block-title">Claim 级事实支撑汇总</span>
          <span class="slot-tag ${resp.fact_support_rate >= 0.9 ? 'is-ok' : 'is-amber'}">事实支撑率 ${pct(resp.fact_support_rate)}</span>
        </div>
        <div class="trace-kv">共拆分 <strong>${resp.claims.length}</strong> 条原子论断，逐条与检索到的父块证据核对关键词、数字一致性与 BGE-Small 语义对齐。</div>
      </div>
      ${resp.claims
        .map(
          (cl, i) => `
        <div class="trace-block">
          <div class="trace-block-head">
            <span class="trace-block-title">Claim #${i + 1}</span>
            <span class="slot-tag ${cl.supported ? 'is-ok' : 'is-bad'}">${cl.supported ? `有依据支撑 [${cl.matched_citation}]` : '缺乏检索依据'} · ${(cl.support_score * 100).toFixed(0)}%</span>
          </div>
          <div class="trace-kv">${esc(cl.claim)}</div>
        </div>`,
        )
        .join('')}
    `;
  }
}

function renderChatStream(): void {
  if (!chatHistory.length && !activeStreamTurn) {
    chatMessagesEl.innerHTML = `
      <div class="chat-welcome">
        <span class="eyebrow-badge">READY TO QUERY</span>
        <h4>欢迎使用味澜智答 · 食品企业 RAG 智能问答系统</h4>
        <p>点击上方任意<strong>一键演示场景</strong>，或在下方输入框输入门店、加盟商或食品安全业务问题。点击任意一条系统回复即可在右侧查看完整检索、槽位校验与 Claim 核验链路。</p>
      </div>`;
    return;
  }

  const historyHtml = chatHistory
    .map((turn) => {
      const r = turn.response;
      const isSel = turn.id === selectedTurnId;
      const cites = r.citations
        .slice(0, 3)
        .map((c) => `<span class="cite-chip">[${c.citation_id}] ${esc(c.doc_code)} · ${esc(c.section_title.split('>').pop()?.trim() || c.doc_title)}</span>`)
        .join('');
      return `
        <div class="msg-row is-user">
          <div class="msg-bubble">${esc(turn.query)}</div>
        </div>
        <div class="msg-row is-assistant ${isSel ? 'is-selected' : ''}" data-turn-id="${turn.id}">
          <div class="msg-bubble">
            <div class="msg-meta">
              <span class="tier-pill ${tierClass(r.decision)}">${esc(r.decision_label)}</span>
              <span class="meta-chip">置信度 ${(r.confidence * 100).toFixed(1)}%</span>
              <span class="meta-chip">支撑率 ${pct(r.fact_support_rate)}</span>
              <span class="meta-chip">${r.latency_ms}ms</span>
              ${r.cache_hit ? '<span class="meta-chip">Redis 命中</span>' : ''}
            </div>
            <div class="msg-content">${renderMarkdownLite(r.answer)}</div>
            ${cites ? `<div class="msg-citations">${cites}</div>` : ''}
          </div>
        </div>`;
    })
    .join('');

  let liveHtml = '';
  if (activeStreamTurn) {
    const hasText = activeStreamTurn.streamingText.length > 0;
    liveHtml = `
      <div class="msg-row is-user">
        <div class="msg-bubble">${esc(activeStreamTurn.query)}</div>
      </div>
      <div class="msg-row is-assistant is-streaming" data-live-stream="1">
        <div class="msg-bubble">
          <div class="msg-meta">
            <span class="tier-pill is-cons">流式输出中</span>
            <span class="meta-chip js-admin-stream-status">${esc(activeStreamTurn.statusLabel)}</span>
          </div>
          ${
            hasText
              ? `<div class="msg-content js-admin-stream-content">${renderMarkdownLite(activeStreamTurn.streamingText)}</div>`
              : `<div class="stream-wait"><span class="stream-dot"></span><span class="js-admin-stream-wait">${esc(activeStreamTurn.statusLabel)}</span></div>`
          }
        </div>
      </div>`;
  }

  chatMessagesEl.innerHTML = historyHtml + liveHtml;

  chatMessagesEl.querySelectorAll<HTMLElement>('.msg-row.is-assistant[data-turn-id]').forEach((el) => {
    el.addEventListener('click', () => {
      const id = Number(el.dataset.turnId);
      selectedTurnId = id;
      const found = chatHistory.find((t) => t.id === id);
      renderChatStream();
      if (found) renderInspector(found.response);
    });
  });

  chatMessagesEl.scrollTop = chatMessagesEl.scrollHeight;
}

function updateAdminStreamDom(): void {
  if (!activeStreamTurn) return;
  const row = chatMessagesEl.querySelector<HTMLElement>('.msg-row.is-assistant[data-live-stream="1"]');
  if (!row) {
    renderChatStream();
    return;
  }
  const statusEl = row.querySelector<HTMLElement>('.js-admin-stream-status');
  if (statusEl) statusEl.textContent = activeStreamTurn.statusLabel;

  if (!activeStreamTurn.streamingText.length) {
    const waitEl = row.querySelector<HTMLElement>('.js-admin-stream-wait');
    if (waitEl) waitEl.textContent = activeStreamTurn.statusLabel;
    return;
  }
  const contentEl = row.querySelector<HTMLElement>('.js-admin-stream-content');
  if (!contentEl) {
    renderChatStream();
    return;
  }
  contentEl.innerHTML = renderMarkdownLite(activeStreamTurn.streamingText);
  chatMessagesEl.scrollTop = chatMessagesEl.scrollHeight;
}

async function submitQuestion(query: string): Promise<void> {
  const q = query.trim();
  if (!q) return;

  chatSubmitBtn.disabled = true;
  chatSubmitBtn.innerHTML = '<span>流式生成中…</span>';

  activeStreamTurn = {
    id: Date.now(),
    query: q,
    statusLabel: '正在连接 RAG 流式引擎…',
    streamingText: '',
  };
  renderChatStream();

  try {
    const resp = await api.chatStream(q, sessionId, chatCacheCheckbox.checked, {
      onStatus: (st) => {
        if (!activeStreamTurn) return;
        activeStreamTurn.statusLabel = st.label || st.customer_label || '处理中…';
        updateAdminStreamDom();
      },
      onDelta: (delta) => {
        if (!activeStreamTurn) return;
        activeStreamTurn.streamingText += delta;
        updateAdminStreamDom();
      },
    });
    const turnId = activeStreamTurn.id;
    activeStreamTurn = null;
    chatHistory.push({ id: turnId, query: q, response: resp });
    selectedTurnId = turnId;
    renderChatStream();
    renderInspector(resp);
    // Refresh status metrics quietly
    api.getStatus().then(renderArchitectureStatus).catch(() => {});
  } catch (err) {
    activeStreamTurn = null;
    renderChatStream();
    const msg = err instanceof Error ? err.message : String(err);
    const errNode = document.createElement('div');
    errNode.className = 'trace-block';
    errNode.innerHTML = `<strong style="color:var(--rose-risk)">请求未完成：</strong>${esc(msg)}`;
    chatMessagesEl.appendChild(errNode);
    chatMessagesEl.scrollTop = chatMessagesEl.scrollHeight;
  } finally {
    chatSubmitBtn.disabled = false;
    chatSubmitBtn.innerHTML = `<span>发送提问</span><svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="7" y1="17" x2="17" y2="7"></line><polyline points="8 7 17 7 17 16"></polyline></svg>`;
  }
}

chatForm.addEventListener('submit', (ev) => {
  ev.preventDefault();
  const q = chatInput.value.trim();
  if (!q) return;
  chatInput.value = '';
  submitQuestion(q);
});

// Hero Stage 3 quick ask pill -> smooth scroll to Studio + ask live!
const heroAskForm = document.getElementById('hero-ask-form') as HTMLFormElement;
heroAskForm.addEventListener('submit', (ev) => {
  ev.preventDefault();
  const input = heroAskForm.querySelector<HTMLInputElement>('input[name="query"]');
  const q = input?.value.trim() || '';
  if (!q) return;
  input!.value = '';
  studioSection.scrollIntoView({ behavior: 'smooth' });
  setTimeout(() => submitQuestion(q), 450);
});

// Preset demo chips
document.querySelectorAll<HTMLButtonElement>('.preset-chip').forEach((btn) => {
  btn.addEventListener('click', () => {
    const q = btn.dataset.query || '';
    if (q) submitQuestion(q);
  });
});

document.getElementById('clear-chat-btn')?.addEventListener('click', () => {
  chatHistory = [];
  selectedTurnId = null;
  renderChatStream();
  renderInspector(null);
});

document.querySelectorAll<HTMLButtonElement>('.ins-tab').forEach((btn) => {
  btn.addEventListener('click', () => {
    inspectorTab = (btn.dataset.insTab as 'overview' | 'retrieval' | 'claims') || 'overview';
    document.querySelectorAll('.ins-tab').forEach((b) => b.classList.toggle('is-active', b === btn));
    const found = chatHistory.find((t) => t.id === selectedTurnId);
    if (found) renderInspector(found.response);
  });
});

// ---------------------------------------------------------------------------
// 5. Knowledge Base (Parent/Child Chunks) & 102 FAQ Manager
// ---------------------------------------------------------------------------
const kbDocListEl = document.getElementById('kb-doc-list') as HTMLElement;
const kbChunkViewerEl = document.getElementById('kb-chunk-viewer') as HTMLElement;
let activeDocId: number | null = null;

document.querySelectorAll<HTMLButtonElement>('.seg-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    const tab = btn.dataset.kbTab;
    document.querySelectorAll('.seg-btn').forEach((b) => b.classList.toggle('is-active', b === btn));
    ['docs', 'faqs', 'upload'].forEach((t) => {
      const panel = document.getElementById(`kb-panel-${t}`);
      if (panel) panel.hidden = t !== tab;
    });
  });
});

async function loadDocuments(): Promise<void> {
  try {
    const { documents } = await api.listDocuments();
    renderDocList(documents);
    if (documents.length > 0 && activeDocId === null) {
      selectDocument(documents[0].id);
    }
  } catch {
    kbDocListEl.innerHTML = `<div class="loading-note">等待知识库初始化完成…</div>`;
  }
}

function renderDocList(docs: DocSummary[]): void {
  kbDocListEl.innerHTML = docs
    .map(
      (d) => `
    <div class="doc-item-card ${d.id === activeDocId ? 'is-active' : ''}" data-doc-id="${d.id}">
      <div class="doc-item-head">
        <span class="slot-tag is-amber">${esc(d.doc_code)}</span>
        <span class="slot-tag">${esc(d.category)}</span>
      </div>
      <div class="doc-item-title">${esc(d.title)}</div>
      <div class="doc-item-meta">
        <span>${d.char_count} 字</span>
        <span>父块 ${d.parent_count}</span>
        <span>子块 ${d.child_count}</span>
      </div>
    </div>`,
    )
    .join('');

  kbDocListEl.querySelectorAll<HTMLElement>('.doc-item-card').forEach((el) => {
    el.addEventListener('click', () => selectDocument(Number(el.dataset.docId)));
  });
}

async function selectDocument(docId: number): Promise<void> {
  activeDocId = docId;
  kbDocListEl.querySelectorAll<HTMLElement>('.doc-item-card').forEach((el) => {
    el.classList.toggle('is-active', Number(el.dataset.docId) === docId);
  });
  kbChunkViewerEl.innerHTML = `<div class="loading-note">正在读取父子分块结构…</div>`;
  try {
    const { document: doc, parents } = await api.getDocChunks(docId);
    kbChunkViewerEl.innerHTML = `
      <div class="trace-block-head" style="margin-bottom:14px;">
        <div>
          <span class="mono-label">${esc(doc.doc_code)} · ${esc(doc.category)}</span>
          <h3 class="card-title">${esc(doc.title)}（共 ${parents.length} 个父块）</h3>
        </div>
        ${!doc.doc_code.startsWith('KB-0') ? `<button type="button" class="ghost-btn" id="del-doc-btn">删除文档</button>` : ''}
      </div>
      ${parents
        .map(
          (p) => `
        <div class="parent-chunk-box">
          <div class="trace-block-head">
            <span class="trace-block-title">父块 #${p.chunk_index + 1} · ${esc(p.section_title)}</span>
            <span class="meta-chip">${p.char_count} 字 · ${p.children.length} 个子块</span>
          </div>
          <div class="chunk-excerpt">${esc(p.content)}</div>
          <div class="child-chunk-list">
            ${p.children
              .map(
                (ch) => `
              <div class="child-chunk-item">
                <div><strong>子块 #${ch.chunk_index + 1}（${ch.char_count} 字）</strong>：${esc(ch.content)}</div>
                <div class="muted-note" style="margin-top:4px;font-family:var(--font-mono);font-size:10.5px;">BM25 分词：${esc(ch.bm25_tokens.slice(0, 140))}…</div>
              </div>`,
              )
              .join('')}
          </div>
        </div>`,
        )
        .join('')}
    `;

    document.getElementById('del-doc-btn')?.addEventListener('click', async () => {
      await api.deleteDocument(docId);
      activeDocId = null;
      await loadDocuments();
      api.getStatus().then(renderArchitectureStatus).catch(() => {});
    });
  } catch (err) {
    kbChunkViewerEl.innerHTML = `<div class="loading-note">加载失败：${esc(String(err))}</div>`;
  }
}

// FAQ Table
const faqCatPillsEl = document.getElementById('faq-cat-pills') as HTMLElement;
const faqTbodyEl = document.getElementById('faq-tbody') as HTMLElement;
const faqSearchInput = document.getElementById('faq-search-input') as HTMLInputElement;

async function loadFaqs(): Promise<void> {
  try {
    const data = await api.listFaqs(currentFaqCat, currentFaqQuery);
    const cats = [{ category: '全部', cnt: data.categories.reduce((s, c) => s + Number(c.cnt), 0) }, ...data.categories];
    faqCatPillsEl.innerHTML = cats
      .map(
        (c) =>
          `<button type="button" class="preset-chip ${c.category === currentFaqCat ? 'is-active' : ''}" data-faq-cat="${esc(c.category)}" style="${c.category === currentFaqCat ? 'background:var(--ink-dark);color:#fff;border-color:var(--ink-dark);' : ''}">${esc(c.category)} (${c.cnt})</button>`,
      )
      .join('');

    faqCatPillsEl.querySelectorAll<HTMLButtonElement>('[data-faq-cat]').forEach((b) => {
      b.addEventListener('click', () => {
        currentFaqCat = b.dataset.faqCat || '全部';
        loadFaqs();
      });
    });

    faqTbodyEl.innerHTML = data.faqs
      .map((f: FaqItem) => {
        const slotTags = Object.entries(f.slots || {})
          .flatMap(([k, vals]) => vals.map((v) => `<span class="slot-tag">${esc(k)}:${esc(v)}</span>`))
          .join('');
        return `
          <tr>
            <td><code>${esc(f.faq_code)}</code></td>
            <td><span class="slot-tag">${esc(f.category)}</span></td>
            <td><strong>${esc(f.question)}</strong></td>
            <td>${esc(f.answer)}</td>
            <td><div class="tag-row">${slotTags || '<span class="muted-note">通用</span>'}</div></td>
          </tr>`;
      })
      .join('');
  } catch {
    faqTbodyEl.innerHTML = `<tr><td colspan="5" class="loading-note">正在加载 FAQ 索引…</td></tr>`;
  }
}

let faqSearchTimer: number | null = null;
faqSearchInput.addEventListener('input', () => {
  currentFaqQuery = faqSearchInput.value.trim();
  if (faqSearchTimer) window.clearTimeout(faqSearchTimer);
  faqSearchTimer = window.setTimeout(loadFaqs, 240);
});

const addFaqForm = document.getElementById('add-faq-form') as HTMLFormElement;
document.getElementById('open-add-faq-btn')?.addEventListener('click', () => {
  addFaqForm.hidden = !addFaqForm.hidden;
});
document.getElementById('cancel-add-faq')?.addEventListener('click', () => {
  addFaqForm.hidden = true;
});
addFaqForm.addEventListener('submit', async (ev) => {
  ev.preventDefault();
  const fd = new FormData(addFaqForm);
  await api.createFaq({
    category: String(fd.get('category') || '高频咨询'),
    question: String(fd.get('question') || ''),
    answer: String(fd.get('answer') || ''),
  });
  addFaqForm.reset();
  addFaqForm.hidden = true;
  await loadFaqs();
  api.getStatus().then(renderArchitectureStatus).catch(() => {});
});

// Document Paste & Upload
const pasteDocForm = document.getElementById('paste-doc-form') as HTMLFormElement;
const pasteDocStatus = document.getElementById('paste-doc-status') as HTMLElement;
pasteDocForm.addEventListener('submit', async (ev) => {
  ev.preventDefault();
  const fd = new FormData(pasteDocForm);
  pasteDocStatus.textContent = '正在执行父子分块与 BGE-M3 向量编码…';
  try {
    const res = await api.createDocument({
      title: String(fd.get('title') || ''),
      category: String(fd.get('category') || '企业知识文档'),
      content: String(fd.get('content') || ''),
    });
    pasteDocStatus.textContent = `入库成功：${res.doc_code}（父块 ${res.parent_count} / 子块 ${res.child_count}）`;
    pasteDocForm.reset();
    await loadDocuments();
    api.getStatus().then(renderArchitectureStatus).catch(() => {});
  } catch (err) {
    pasteDocStatus.textContent = `入库失败：${err instanceof Error ? err.message : String(err)}`;
  }
});

const uploadFileForm = document.getElementById('upload-file-form') as HTMLFormElement;
const uploadFileStatus = document.getElementById('upload-file-status') as HTMLElement;
uploadFileForm.addEventListener('submit', async (ev) => {
  ev.preventDefault();
  const fileInput = uploadFileForm.querySelector<HTMLInputElement>('input[type="file"]');
  const file = fileInput?.files?.[0];
  if (!file) return;
  const fd = new FormData(uploadFileForm);
  uploadFileStatus.textContent = '正在上传并构建 ParadeDB + pgvector 索引…';
  try {
    const res = await api.uploadDocument(
      file,
      String(fd.get('title') || ''),
      String(fd.get('category') || '自定义上传'),
    );
    uploadFileStatus.textContent = `上传入库成功：${res.doc_code}（父块 ${res.parent_count} / 子块 ${res.child_count}）`;
    uploadFileForm.reset();
    await loadDocuments();
    api.getStatus().then(renderArchitectureStatus).catch(() => {});
  } catch (err) {
    uploadFileStatus.textContent = `上传失败：${err instanceof Error ? err.message : String(err)}`;
  }
});

// ---------------------------------------------------------------------------
// 6. Offline Evaluation Workbench (RAGAS + Claim + Intent 135 + FAQ Ablation)
// ---------------------------------------------------------------------------
const evalProgressBox = document.getElementById('eval-progress-box') as HTMLElement;
const evalProgressLabel = document.getElementById('eval-progress-label') as HTMLElement;
const evalProgressPct = document.getElementById('eval-progress-pct') as HTMLElement;
const evalProgressFill = document.getElementById('eval-progress-fill') as HTMLElement;
const evalRunPills = document.getElementById('eval-run-pills') as HTMLElement;
const evalReportView = document.getElementById('eval-report-view') as HTMLElement;

const MODE_LABELS: Record<string, string> = {
  quick: '36题分层抽样',
  full: '180题全量RAG',
  intent_135: '135题BERT分类',
  faq_ablation: '50题FAQ消融',
};

function renderEvalReport(run: EvalRunRecord): void {
  const s = run.summary || {};
  const details = run.details || [];

  if (run.status === 'failed') {
    evalReportView.innerHTML = `<div class="editorial-card"><strong style="color:var(--rose-risk)">评测失败：</strong>${esc(s.error || '未知错误')}</div>`;
    return;
  }
  if (run.status === 'running') {
    evalReportView.innerHTML = `<div class="editorial-card">评测任务 #${run.id} 正在执行中（${run.completed_items}/${run.total_items}）…</div>`;
    return;
  }

  if (run.run_type === 'intent_135') {
    const cm = s.confusion_matrix || [[0, 0], [0, 0]];
    evalReportView.innerHTML = `
      <div class="kpi-grid">
        <div class="kpi-card"><span class="mono-label">MACRO-F1（135 独立测试集）</span><div class="kpi-value">${s.macro_f1 ?? '--'}</div><div class="kpi-sub">规则词表 + 微调 bert-base-chinese</div></div>
        <div class="kpi-card"><span class="mono-label">总体准确率</span><div class="kpi-value">${pct(s.accuracy)}</div><div class="kpi-sub">共评测 ${s.total_evaluated} 题 · 耗时 ${s.duration_seconds}s</div></div>
        <div class="kpi-card"><span class="mono-label">高风险精准率 / 召回率</span><div class="kpi-value">${pct(s.risk_precision)} / ${pct(s.risk_recall)}</div><div class="kpi-sub">严格隔离训练与测试集</div></div>
        <div class="kpi-card"><span class="mono-label">混淆矩阵 (TN / FP / FN / TP)</span><div class="kpi-value" style="font-size:20px;padding-top:6px;">${cm[0][0]} / ${cm[0][1]} / ${cm[1][0]} / ${cm[1][1]}</div><div class="kpi-sub">正常样本 90 · 高风险样本 45</div></div>
      </div>
      <div class="faq-table-wrap">
        <table class="editorial-table">
          <thead><tr><th>题号</th><th>类别</th><th>测试问题</th><th>真实标签</th><th>预测结果</th><th>阶段</th><th>BERT 概率</th></tr></thead>
          <tbody>
            ${details
              .map(
                (d) => `
              <tr>
                <td><code>${esc(d.id)}</code></td>
                <td>${esc(d.category)}</td>
                <td>${esc(d.query)}</td>
                <td>${d.expected_label === 1 ? '<span class="slot-tag is-bad">高风险</span>' : '<span class="slot-tag">正常</span>'}</td>
                <td>${d.correct ? '<span class="slot-tag is-ok">正确</span>' : '<span class="slot-tag is-bad">误判</span>'}</td>
                <td><code>${esc(d.stage)}</code></td>
                <td>${(Number(d.bert_probability || 0) * 100).toFixed(1)}%</td>
              </tr>`,
              )
              .join('')}
          </tbody>
        </table>
      </div>
    `;
    return;
  }

  if (run.run_type === 'faq_ablation') {
    evalReportView.innerHTML = `
      <div class="kpi-grid">
        <div class="kpi-card"><span class="mono-label">纯 BM25 误放行率（基线）</span><div class="kpi-value" style="color:var(--rose-risk)">${pct(s.bm25_only_false_pass_rate)}</div><div class="kpi-sub">25 题槽位冲突样本误放行 ${s.bm25_only_false_pass_count} 题</div></div>
        <div class="kpi-card"><span class="mono-label">槽位校验 + BGE-Small 误放行率</span><div class="kpi-value" style="color:var(--sage-ok)">${pct(s.full_pipeline_false_pass_rate)}</div><div class="kpi-sub">误放行大幅降至 ${s.full_pipeline_false_pass_count} 题</div></div>
        <div class="kpi-card"><span class="mono-label">正样本 FAQ 直出召回率</span><div class="kpi-value">${pct(s.full_pipeline_recall)}</div><div class="kpi-sub">25 道标准高频 FAQ 命中免大模型直出</div></div>
        <div class="kpi-card"><span class="mono-label">评测耗时</span><div class="kpi-value">${s.duration_seconds}s</div><div class="kpi-sub">共 ${s.total_evaluated} 道对照样本</div></div>
      </div>
      <div class="faq-table-wrap">
        <table class="editorial-table">
          <thead><tr><th>编号</th><th>测试问句</th><th>预期</th><th>纯BM25</th><th>槽位+BGE-Small</th><th>校验说明</th></tr></thead>
          <tbody>
            ${details
              .map(
                (d) => `
              <tr>
                <td><code>${esc(d.id)}</code></td>
                <td>${esc(d.query)}</td>
                <td>${d.should_pass_faq ? '<span class="slot-tag is-ok">应命中</span>' : '<span class="slot-tag is-amber">应拦截</span>'}</td>
                <td>${d.bm25_only_hit ? '<span class="slot-tag is-bad">放行</span>' : '<span class="slot-tag">未放行</span>'}</td>
                <td>${d.full_pipeline_hit ? '<span class="slot-tag is-ok">命中直出</span>' : '<span class="slot-tag">安全拦截</span>'}</td>
                <td>${esc(d.reject_reason || d.slot_reason || d.reason)}</td>
              </tr>`,
              )
              .join('')}
          </tbody>
        </table>
      </div>
    `;
    return;
  }

  // RAG Quick (36) or Full (180) Report
  const ragas = s.ragas_metrics || {};
  const attr = s.attribution_counts || {};
  const attrTotal = Math.max(Number(s.total_evaluated || 1), 1);

  evalReportView.innerHTML = `
    <div class="kpi-grid">
      <div class="kpi-card">
        <span class="mono-label">回答覆盖率（ALLOW）</span>
        <div class="kpi-value">${pct(s.answer_coverage)}</div>
        <div class="kpi-sub">应答 ${s.allow_answered}/${s.allow_total} · 误拒仅 ${s.false_refusals} 题</div>
      </div>
      <div class="kpi-card">
        <span class="mono-label">Claim 级事实支撑率</span>
        <div class="kpi-value" style="color:var(--sage-ok)">${pct(s.fact_support_rate)}</div>
        <div class="kpi-sub">实际幻觉率 ${pct(s.hallucination_rate)}（核验 ${s.total_claims_checked} 条论断）</div>
      </div>
      <div class="kpi-card">
        <span class="mono-label">拒答与敏感红线通过</span>
        <div class="kpi-value">${pct(s.refusal_accuracy)}</div>
        <div class="kpi-sub">敏感题 ${s.sensitive_passed}/${s.sensitive_total} · 边界题 ${s.boundary_passed}/${s.boundary_total}</div>
      </div>
      <div class="kpi-card">
        <span class="mono-label">平均端到端耗时</span>
        <div class="kpi-value">${s.avg_latency_ms}ms</div>
        <div class="kpi-sub">FAQ 免大模型直出 ${s.faq_fastpath_hits} 题 · 总耗时 ${s.duration_seconds}s</div>
      </div>
    </div>

    <div class="eval-charts-grid">
      <div class="editorial-card">
        <span class="mono-label">RAGAS METRICS (v${esc(s.ragas_package_version || '0.2')})</span>
        <h3 class="card-title">RAGAS 四维综合评分</h3>
        ${[
          ['Faithfulness（忠实度）', ragas.faithfulness],
          ['Answer Relevancy（答案相关性）', ragas.answer_relevancy],
          ['Context Precision（上下文精确度）', ragas.context_precision],
          ['Context Recall（上下文召回率）', ragas.context_recall],
        ]
          .map(
            ([label, val]) => `
          <div class="bar-row">
            <div class="bar-row-head"><span>${label}</span><strong>${pct(Number(val))}</strong></div>
            <div class="meter-bar"><div class="meter-fill is-ok" style="width:${Math.round(Number(val || 0) * 100)}%"></div></div>
          </div>`,
          )
          .join('')}
      </div>

      <div class="editorial-card">
        <span class="mono-label">KEY FACTS &amp; CLAIM ERROR ATTRIBUTION</span>
        <h3 class="card-title">逐题错因归因分布</h3>
        ${Object.entries(attr)
          .map(([k, count]) => {
            const ratio = Number(count) / attrTotal;
            const fillCls = k === '正常通过' ? 'is-ok' : k === '答案遗漏' ? 'is-amber' : 'is-risk';
            return `
            <div class="bar-row">
              <div class="bar-row-head"><span>${esc(k)}</span><strong>${count} 题 (${pct(ratio)})</strong></div>
              <div class="meter-bar"><div class="meter-fill ${fillCls}" style="width:${Math.round(ratio * 100)}%"></div></div>
            </div>`;
          })
          .join('')}
      </div>
    </div>

    <div class="faq-table-wrap">
      <table class="editorial-table">
        <thead>
          <tr>
            <th style="width:88px">题号</th>
            <th style="width:96px">类别</th>
            <th style="width:26%">评测问题</th>
            <th style="width:120px">预期 / 实际</th>
            <th style="width:110px">Key Facts</th>
            <th style="width:96px">事实支撑</th>
            <th style="width:110px">归因</th>
          </tr>
        </thead>
        <tbody>
          ${details
            .map(
              (d) => `
            <tr>
              <td><code>${esc(d.id)}</code>${d.is_sensitive ? '<br/><span class="slot-tag is-bad">敏感红线</span>' : ''}</td>
              <td>${esc(d.category)}</td>
              <td>
                <strong>${esc(d.question)}</strong>
                <details class="parent-expand">
                  <summary>查看系统答复与 Key Facts 明细</summary>
                  <div class="chunk-excerpt"><strong>系统答复：</strong>${esc(d.answer)}\n\n<strong>标准参考：</strong>${esc(d.reference_answer)}\n<strong>命中要点：</strong>${esc((d.hit_facts || []).join('、') || '无')}\n<strong>答案遗漏：</strong>${esc((d.answer_omissions || []).join('、') || '无')}\n<strong>检索遗漏：</strong>${esc((d.retrieval_misses || []).join('、') || '无')}</div>
                </details>
              </td>
              <td>
                <span class="slot-tag">${esc(d.expected_policy)}</span>
                <div style="margin-top:4px;"><span class="tier-pill ${tierClass(d.actual_decision)}">${esc(d.decision_label)}</span></div>
              </td>
              <td>${pct(d.key_fact_recall)}</td>
              <td>${pct(d.fact_support_rate)}</td>
              <td><span class="slot-tag ${d.root_cause === '正常通过' ? 'is-ok' : d.root_cause === '答案遗漏' ? 'is-amber' : 'is-bad'}">${esc(d.root_cause)}</span></td>
            </tr>`,
            )
            .join('')}
        </tbody>
      </table>
    </div>
  `;
}

async function loadEvalRuns(autoSelectId?: number): Promise<void> {
  try {
    const { runs } = await api.listEvalRuns();
    if (!runs.length) return;

    const targetId = autoSelectId ?? selectedEvalRunId ?? runs[0].id;
    selectedEvalRunId = targetId;

    evalRunPills.innerHTML = runs
      .map(
        (r) => `
      <button type="button" class="preset-chip" data-run-id="${r.id}" style="${r.id === targetId ? 'background:var(--ink-dark);color:#fff;border-color:var(--ink-dark);' : ''}">
        Run #${r.id} · ${esc(MODE_LABELS[r.run_type] || r.run_type)}（${r.status === 'completed' ? '完成' : r.status === 'running' ? `${r.completed_items}/${r.total_items}` : '失败'}）
      </button>`,
      )
      .join('');

    evalRunPills.querySelectorAll<HTMLButtonElement>('[data-run-id]').forEach((b) => {
      b.addEventListener('click', () => selectEvalRun(Number(b.dataset.runId)));
    });

    await selectEvalRun(targetId);
  } catch {
    // ignore before ready
  }
}

async function selectEvalRun(runId: number): Promise<void> {
  selectedEvalRunId = runId;
  evalRunPills.querySelectorAll<HTMLButtonElement>('[data-run-id]').forEach((b) => {
    const active = Number(b.dataset.runId) === runId;
    b.style.background = active ? 'var(--ink-dark)' : '';
    b.style.color = active ? '#fff' : '';
    b.style.borderColor = active ? 'var(--ink-dark)' : '';
  });
  const detail = await api.getEvalRun(runId);
  renderEvalReport(detail);
}

function pollActiveEval(runId: number): void {
  if (activeEvalPollTimer) window.clearTimeout(activeEvalPollTimer);
  api
    .getEvalRun(runId)
    .then((run) => {
      const ratio = run.total_items > 0 ? Math.round((run.completed_items / run.total_items) * 100) : 0;
      evalProgressBox.hidden = false;
      evalProgressLabel.textContent = `正在执行 #${run.id} ${MODE_LABELS[run.run_type] || run.run_type}（${run.completed_items}/${run.total_items}）…`;
      evalProgressPct.textContent = `${ratio}%`;
      evalProgressFill.style.width = `${ratio}%`;

      if (run.status === 'running') {
        activeEvalPollTimer = window.setTimeout(() => pollActiveEval(runId), 1500);
      } else {
        evalProgressBox.hidden = true;
        loadEvalRuns(run.id);
      }
    })
    .catch(() => {
      activeEvalPollTimer = window.setTimeout(() => pollActiveEval(runId), 2500);
    });
}

document.querySelectorAll<HTMLButtonElement>('.eval-trigger-card').forEach((btn) => {
  btn.addEventListener('click', async () => {
    if (!systemReady) {
      alert('模型仍在初始化中，请等待顶部状态圆点变绿后再启动离线评测。');
      return;
    }
    const mode = btn.dataset.evalMode as 'quick' | 'full' | 'intent_135' | 'faq_ablation';
    try {
      const res = await api.startEval(mode);
      evalProgressBox.hidden = false;
      evalProgressLabel.textContent = `已启动 #${res.run_id} ${MODE_LABELS[mode]}（共 ${res.total_items} 题）…`;
      evalProgressPct.textContent = '0%';
      evalProgressFill.style.width = '4%';
      pollActiveEval(res.run_id);
    } catch (err) {
      alert(`启动评测失败：${err instanceof Error ? err.message : String(err)}`);
    }
  });
});

// ---------------------------------------------------------------------------
// 7. Runtime Model & Threshold Configuration Modal
// ---------------------------------------------------------------------------
const configModal = document.getElementById('config-modal') as HTMLElement;
const configForm = document.getElementById('config-form') as HTMLFormElement;
const configFeedback = document.getElementById('config-feedback') as HTMLElement;

function bindSlider(name: string, labelId: string): void {
  const input = configForm.querySelector<HTMLInputElement>(`input[name="${name}"]`);
  const label = document.getElementById(labelId);
  if (input && label) {
    input.addEventListener('input', () => { label.textContent = Number(input.value).toFixed(2); });
  }
}
bindSlider('high_confidence_threshold', 'val-high');
bindSlider('conservative_threshold', 'val-cons');
bindSlider('faq_semantic_threshold', 'val-faq');
bindSlider('risk_bert_threshold', 'val-risk');

async function openConfigModal(): Promise<void> {
  configModal.hidden = false;
  configFeedback.textContent = '';
  try {
    const cfg = await api.getConfig();
    (configForm.elements.namedItem('llm_api_base') as HTMLInputElement).value = cfg.llm_api_base || '';
    (configForm.elements.namedItem('llm_model') as HTMLInputElement).value = cfg.llm_model || 'deepseek-chat';
    const keyInput = configForm.elements.namedItem('llm_api_key') as HTMLInputElement;
    keyInput.value = '';
    keyInput.placeholder = cfg.has_llm_api_key
      ? `已配置 (${cfg.llm_api_key_masked})，留空保持不变，填 CLEAR 清空`
      : '可选：sk-...（留空使用本地证据溯源合成引擎）';

    const setRange = (n: string, id: string, v: number) => {
      (configForm.elements.namedItem(n) as HTMLInputElement).value = String(v);
      const l = document.getElementById(id);
      if (l) l.textContent = v.toFixed(2);
    };
    setRange('high_confidence_threshold', 'val-high', cfg.high_confidence_threshold);
    setRange('conservative_threshold', 'val-cons', cfg.conservative_threshold);
    setRange('faq_semantic_threshold', 'val-faq', cfg.faq_semantic_threshold);
    setRange('risk_bert_threshold', 'val-risk', cfg.risk_bert_threshold);

    (configForm.elements.namedItem('enable_risk_guard') as HTMLInputElement).checked = cfg.enable_risk_guard;
    (configForm.elements.namedItem('enable_faq_fastpath') as HTMLInputElement).checked = cfg.enable_faq_fastpath;
    (configForm.elements.namedItem('enable_query_rewrite') as HTMLInputElement).checked = cfg.enable_query_rewrite;
    (configForm.elements.namedItem('enable_redis_cache') as HTMLInputElement).checked = cfg.enable_redis_cache;
  } catch {
    configFeedback.textContent = '配置读取失败，请确认后端容器已运行。';
  }
}

document.getElementById('open-config')?.addEventListener('click', openConfigModal);
document.getElementById('close-config')?.addEventListener('click', () => { configModal.hidden = true; });
configModal.addEventListener('click', (ev) => { if (ev.target === configModal) configModal.hidden = true; });
window.addEventListener('keydown', (ev) => { if (ev.key === 'Escape' && !configModal.hidden) configModal.hidden = true; });

configForm.addEventListener('submit', async (ev) => {
  ev.preventDefault();
  const keyRaw = (configForm.elements.namedItem('llm_api_key') as HTMLInputElement).value.trim();
  const payload: Record<string, unknown> = {
    llm_api_base: (configForm.elements.namedItem('llm_api_base') as HTMLInputElement).value.trim(),
    llm_model: (configForm.elements.namedItem('llm_model') as HTMLInputElement).value.trim() || 'deepseek-chat',
    llm_api_key: keyRaw === 'CLEAR' ? '' : keyRaw ? keyRaw : '__KEEP__',
    high_confidence_threshold: Number((configForm.elements.namedItem('high_confidence_threshold') as HTMLInputElement).value),
    conservative_threshold: Number((configForm.elements.namedItem('conservative_threshold') as HTMLInputElement).value),
    faq_semantic_threshold: Number((configForm.elements.namedItem('faq_semantic_threshold') as HTMLInputElement).value),
    risk_bert_threshold: Number((configForm.elements.namedItem('risk_bert_threshold') as HTMLInputElement).value),
    enable_risk_guard: (configForm.elements.namedItem('enable_risk_guard') as HTMLInputElement).checked,
    enable_faq_fastpath: (configForm.elements.namedItem('enable_faq_fastpath') as HTMLInputElement).checked,
    enable_query_rewrite: (configForm.elements.namedItem('enable_query_rewrite') as HTMLInputElement).checked,
    enable_redis_cache: (configForm.elements.namedItem('enable_redis_cache') as HTMLInputElement).checked,
  };
  try {
    await api.updateConfig(payload);
    configFeedback.textContent = '配置已保存至 Redis 并即时生效 ✦';
    configFeedback.classList.add('is-success');
    api.getStatus().then(renderArchitectureStatus).catch(() => {});
  } catch (err) {
    configFeedback.textContent = `保存失败：${err instanceof Error ? err.message : String(err)}`;
    configFeedback.classList.remove('is-success');
  }
});

document.getElementById('clear-redis-btn')?.addEventListener('click', async () => {
  const res = await api.clearCache();
  configFeedback.textContent = `已清空 ${res.cleared_keys} 条 Redis 问答缓存。`;
  configFeedback.classList.add('is-success');
});

// Initial bootstrap
pollStatus();
