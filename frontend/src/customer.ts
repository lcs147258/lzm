import './customer.css';
import { api, type ChatResponse } from './api';
import { FoodRagStage } from './webgl/FoodRagStage';

function esc(str: string): string {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function renderCustomerMarkdown(md: string): string {
  // Strip raw bracket citations like [1] in customer prose for cleaner reading; sources appear neatly below
  const cleaned = md.replace(/\s*\[\d+\]/g, '');
  const lines = cleaned.split('\n');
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
      .replace(/\*(.+?)\*/g, '<em>$1</em>');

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

// ---------------------------------------------------------------------------
// 1. Pinned 3D WebGL Scrollytelling Hero
// ---------------------------------------------------------------------------
const heroSection = document.getElementById('hero-scrolly') as HTMLElement;
const canvas = document.getElementById('webgl-stage') as HTMLCanvasElement;
const glassVeil = document.getElementById('hero-glass-veil') as HTMLElement | null;
const scrollCueLabel = document.getElementById('hero-scroll-cue-label') as HTMLElement | null;
const header = document.getElementById('site-header') as HTMLElement;
const assistantSection = document.getElementById('assistant') as HTMLElement;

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
  // Interactive frosted glass veil: blurred boutique glass at top (p = 0), clears into razor-sharp focus on slight scroll (p >= 0.13)
  if (glassVeil) {
    const clearT = Math.max(0, Math.min(1, (p - 0.008) / 0.125));
    const frost = prefersReducedMotion ? 0 : 1 - clearT * clearT * (3 - 2 * clearT);
    if (frost <= 0.005) {
      glassVeil.style.opacity = '0';
      glassVeil.style.backdropFilter = 'none';
      (glassVeil.style as CSSStyleDeclaration & { webkitBackdropFilter?: string }).webkitBackdropFilter = 'none';
      glassVeil.style.visibility = 'hidden';
    } else {
      const blurPx = (frost * 14).toFixed(2);
      const filterStr = `blur(${blurPx}px) saturate(${(1 + frost * 0.05).toFixed(3)})`;
      glassVeil.style.visibility = 'visible';
      glassVeil.style.opacity = frost.toFixed(3);
      glassVeil.style.backdropFilter = filterStr;
      (glassVeil.style as CSSStyleDeclaration & { webkitBackdropFilter?: string }).webkitBackdropFilter = filterStr;
    }
    if (scrollCueLabel) {
      scrollCueLabel.textContent = frost > 0.35 ? '轻滑褪雾 · 清晰赏味' : '继续下滑 · 切开见筋';
    }
  }

  const w0 = p < 0.33 ? 1 - Math.max(0, (p - 0.24) / 0.09) : 0;
  const w1 = stageWeight(p, 0.33, 0.42, 0.59, 0.68);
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

  const activeStage = p < 0.35 ? 0 : p < 0.66 ? 1 : 2;
  railDots.forEach((dot, idx) => dot.classList.toggle('is-active', idx === activeStage));

  const assistantTop = assistantSection.getBoundingClientRect().top;
  header.classList.toggle('is-light-surface', assistantTop <= 78);
}

const STAGE_TARGETS = [0.16, 0.50, 0.90];
railDots.forEach((dot) => {
  dot.addEventListener('click', () => {
    const idx = Number(dot.dataset.stageJump || 0);
    const maxScroll = Math.max(heroSection.offsetHeight - window.innerHeight, 1);
    const targetTop = Math.round(heroSection.offsetTop + (STAGE_TARGETS[idx] ?? 0.16) * maxScroll);
    window.scrollTo({
      top: targetTop,
      behavior: prefersReducedMotion ? 'auto' : 'smooth',
    });
  });
});

// Off-screen Hero performance guard: pause WebGL/2D rendering & video when scrolled below Hero
let heroInViewport = true;
const heroObserver = new IntersectionObserver(
  (entries) => {
    heroInViewport = entries[0]?.isIntersecting ?? true;
    stage.setVisible(heroInViewport);
  },
  { rootMargin: '120px 0px 120px 0px', threshold: 0 },
);
heroObserver.observe(heroSection);

const trackedSections = ['assistant', 'guide', 'promise', 'contact']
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
  if (heroInViewport) {
    const time = prefersReducedMotion ? 0 : (now - startTime) * 0.001;
    const damp = prefersReducedMotion ? 1 : 0.085;
    currentProgress += (targetProgress - currentProgress) * damp;
    velocity = (currentProgress - lastProgress) * 40;
    lastProgress = currentProgress;
    currentMouseX += (targetMouseX - currentMouseX) * 0.06;
    currentMouseY += (targetMouseY - currentMouseY) * 0.06;

    updateStageOverlays(currentProgress);
    stage.update(currentProgress, time, currentMouseX, currentMouseY, velocity);
  }
  requestAnimationFrame(animate);
}
window.addEventListener(
  'scroll',
  () => {
    targetProgress = computeTargetProgress();
    // Always keep header light/dark transition synced even when scrolled past hero
    const assistantTop = assistantSection.getBoundingClientRect().top;
    header.classList.toggle('is-light-surface', assistantTop <= 78);
  },
  { passive: true },
);
targetProgress = computeTargetProgress();
currentProgress = targetProgress;
updateStageOverlays(currentProgress);
requestAnimationFrame(animate);

// ---------------------------------------------------------------------------
// 2. Pure Customer Intelligent Concierge Logic (Zero Developer Clutter)
// ---------------------------------------------------------------------------
const sessionId = `guest-${Math.random().toString(36).slice(2, 10)}`;
const chatStream = document.getElementById('chat-stream') as HTMLElement;
const chatForm = document.getElementById('customer-chat-form') as HTMLFormElement;
const chatInput = document.getElementById('customer-chat-input') as HTMLInputElement;
const sendBtn = document.getElementById('customer-send-btn') as HTMLButtonElement;
const statusLine = document.getElementById('customer-status-line') as HTMLElement;

interface CustomerTurn {
  id: number;
  query: string;
  response?: ChatResponse;
  loading?: boolean;
  statusLabel?: string;
  streamingText?: string;
  error?: string;
}

let turns: CustomerTurn[] = [];
let turnSeq = 1;

function customerTrustTag(resp: ChatResponse): { cls: string; label: string } {
  if (resp.risk_trace.blocked) {
    return { cls: 'is-safety', label: '✦ 食品安全与合规提醒' };
  }
  if (resp.decision === 'REFUSE') {
    return { cls: 'is-gentle', label: '✦ 温馨提示 · 建议人工核实' };
  }
  if (resp.decision === 'CONSERVATIVE') {
    return { cls: 'is-gentle', label: '✦ 参考答复 · 具体以门店为准' };
  }
  if (resp.decision === 'FAQ_FAST_PATH') {
    return { cls: 'is-official', label: '✦ 常见咨询 · 官方标准答复' };
  }
  return { cls: 'is-official', label: '✦ 已核对官方规范手册' };
}

function renderTurns(): void {
  if (!turns.length) {
    chatStream.innerHTML = `
      <div class="welcome-stage">
        <div class="welcome-emblem" aria-hidden="true">✦</div>
        <p class="welcome-greeting">您好，欢迎来到味澜食光。</p>
        <p class="welcome-copy">
          点击下方高频话题或左侧菜单，即可由官方顾问依据现行产品与食安手册为您实时作答。
        </p>
        <div class="starter-grid">
          <button type="button" class="starter-card" data-starter-query="酱牛肉怎么复热比较好吃？">
            <span class="starter-kicker">赏味吃法</span>
            <strong>五香酱牛肉怎么复热最好吃？</strong>
            <span class="starter-hint">了解微波、蒸热与保鲜建议 →</span>
          </button>
          <button type="button" class="starter-card" data-starter-query="未开封的鸭脖锁鲜盒保质期是几天？要放冰箱吗？">
            <span class="starter-kicker">冷链锁鲜</span>
            <strong>鸭脖锁鲜盒怎么保存？能放几天？</strong>
            <span class="starter-hint">查看 0～4℃ 冷藏保质期标准 →</span>
          </button>
          <button type="button" class="starter-card" data-starter-query="为什么美团外卖比门店贵？鸭脖和夫妻肺片外卖标价分别是多少？">
            <span class="starter-kicker">透明定价</span>
            <strong>为什么外卖标价比门店略贵？</strong>
            <span class="starter-hint">查看满减活动与同净重标准 →</span>
          </button>
          <button type="button" class="starter-card" data-starter-query="加盟你们品牌需要多少加盟费和保证金？">
            <span class="starter-kicker">合作咨询</span>
            <strong>单店加盟费与保证金是多少？</strong>
            <span class="starter-hint">了解 3 年合约费用与退还规则 →</span>
          </button>
        </div>
      </div>`;
    chatStream.querySelectorAll<HTMLButtonElement>('.starter-card').forEach((btn) => {
      btn.addEventListener('click', () => {
        const q = btn.dataset.starterQuery || '';
        if (q) askCustomerQuestion(q);
      });
    });
    return;
  }

  chatStream.innerHTML = turns
    .map((t) => {
      const userHtml = `
        <div class="msg-row is-user">
          <div class="msg-bubble">${esc(t.query)}</div>
        </div>`;

      if (t.loading) {
        const hasStream = Boolean(t.streamingText && t.streamingText.length > 0);
        if (!hasStream) {
          return `${userHtml}
            <div class="msg-row is-assistant is-streaming" data-turn-id="${t.id}">
              <div class="msg-bubble">
                <div class="thinking-bubble"><span class="thinking-dot"></span><span class="js-stream-status">${esc(t.statusLabel || '正在为您核对官方产品与服务手册…')}</span></div>
              </div>
            </div>`;
        }
        return `${userHtml}
          <div class="msg-row is-assistant is-streaming" data-turn-id="${t.id}">
            <div class="msg-bubble">
              <div class="trust-tag is-official is-live">✦ 正在为您整理官方答复…</div>
              <div class="msg-content js-stream-content">${renderCustomerMarkdown(t.streamingText || '')}</div>
            </div>
          </div>`;
      }

      if (t.error || !t.response) {
        return `${userHtml}
          <div class="msg-row is-assistant" data-turn-id="${t.id}">
            <div class="msg-bubble">
              <div class="trust-tag is-gentle">✦ 服务暂时繁忙</div>
              <div class="msg-content"><p>${esc(t.error || '请稍后再试，或拨打 24 小时服务热线 400-800-5178。')}</p></div>
            </div>
          </div>`;
      }

      const r = t.response;
      const tag = customerTrustTag(r);

      const formatDocTitle = (title: string) =>
        title.replace(/企业高频\s*FAQ\s*知识库/g, '官方常见咨询手册');
      const visibleCites = r.decision === 'REFUSE' ? [] : r.citations.slice(0, 2);
      const uniqueTitles = Array.from(new Set(visibleCites.map((c) => formatDocTitle(c.doc_title))));
      const sourcesHtml = visibleCites.length
        ? `
          <details class="source-disclosure">
            <summary>参考依据：《${esc(uniqueTitles.join('》《'))}》 ▾</summary>
            <div class="source-list">
              ${visibleCites
                .map(
                  (c) => `
                <div class="source-item">
                  <strong>${esc(formatDocTitle(c.doc_title))} · ${esc(c.section_title.split('>').pop()?.trim() || '')}</strong>
                  <span>${esc(c.child_snippet.replace(/^【[^】]+】\s*/, ''))}</span>
                </div>`,
                )
                .join('')}
            </div>
          </details>`
        : '';

      return `${userHtml}
        <div class="msg-row is-assistant" data-turn-id="${t.id}">
          <div class="msg-bubble">
            <div class="trust-tag ${tag.cls}">${tag.label}</div>
            <div class="msg-content">${renderCustomerMarkdown(r.answer)}</div>
            ${sourcesHtml}
          </div>
        </div>`;
    })
    .join('');

  chatStream.scrollTop = chatStream.scrollHeight;
}

function updateActiveStreamDom(turn: CustomerTurn): void {
  const row = chatStream.querySelector<HTMLElement>(`.msg-row.is-assistant[data-turn-id="${turn.id}"]`);
  if (!row) {
    renderTurns();
    return;
  }
  const hasStream = Boolean(turn.streamingText && turn.streamingText.length > 0);
  if (!hasStream) {
    const statusEl = row.querySelector<HTMLElement>('.js-stream-status');
    if (statusEl && turn.statusLabel) {
      statusEl.textContent = turn.statusLabel;
    }
    return;
  }
  const contentEl = row.querySelector<HTMLElement>('.js-stream-content');
  if (!contentEl) {
    renderTurns();
    return;
  }
  contentEl.innerHTML = renderCustomerMarkdown(turn.streamingText || '');
  chatStream.scrollTop = chatStream.scrollHeight;
}

async function askCustomerQuestion(query: string): Promise<void> {
  const q = query.trim();
  if (!q) return;

  const turn: CustomerTurn = {
    id: turnSeq++,
    query: q,
    loading: true,
    statusLabel: '正在为您核对官方产品与服务手册…',
    streamingText: '',
  };
  turns.push(turn);
  renderTurns();
  sendBtn.disabled = true;

  try {
    const resp = await api.chatStream(q, sessionId, true, {
      onStatus: (st) => {
        if (st.customer_label) {
          turn.statusLabel = st.customer_label;
          updateActiveStreamDom(turn);
        }
      },
      onDelta: (delta) => {
        turn.streamingText = (turn.streamingText || '') + delta;
        updateActiveStreamDom(turn);
      },
    });
    turn.loading = false;
    turn.response = resp;
  } catch (err) {
    turn.loading = false;
    turn.error = err instanceof Error ? err.message : '服务正在启动中，请稍后再试。';
  } finally {
    sendBtn.disabled = false;
    renderTurns();
  }
}

chatForm.addEventListener('submit', (ev) => {
  ev.preventDefault();
  const q = chatInput.value.trim();
  if (!q) return;
  chatInput.value = '';
  askCustomerQuestion(q);
});

const heroAskForm = document.getElementById('hero-ask-form') as HTMLFormElement;
heroAskForm.addEventListener('submit', (ev) => {
  ev.preventDefault();
  const input = heroAskForm.querySelector<HTMLInputElement>('input[name="query"]');
  const q = input?.value.trim() || '';
  if (!q) return;
  input!.value = '';
  assistantSection.scrollIntoView({ behavior: 'smooth' });
  setTimeout(() => askCustomerQuestion(q), 420);
});

document.querySelectorAll<HTMLButtonElement>('.guide-question').forEach((btn) => {
  btn.addEventListener('click', () => {
    const q = btn.dataset.query || '';
    if (q) askCustomerQuestion(q);
  });
});

document.querySelectorAll<HTMLButtonElement>('.card-ask-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    const q = btn.dataset.query || '';
    if (!q) return;
    assistantSection.scrollIntoView({ behavior: 'smooth' });
    setTimeout(() => askCustomerQuestion(q), 380);
  });
});

document.getElementById('new-chat-btn')?.addEventListener('click', () => {
  turns = [];
  renderTurns();
});

// Initial welcome canvas render (binds starter cards immediately)
renderTurns();

// Quiet background check to show natural customer-friendly service line
api
  .getStatus()
  .then((st) => {
    const label = st.ready
      ? '在线服务中 · 依据官方产品与食安规范实时作答'
      : '智能服务正在预热准备中，请稍候片刻…';
    statusLine.innerHTML = `<span class="status-online-dot" aria-hidden="true"></span><span>${esc(label)}</span>`;
  })
  .catch(() => {
    statusLine.innerHTML = `<span class="status-online-dot" aria-hidden="true"></span><span>正在连接官方客服中心…</span>`;
  });
