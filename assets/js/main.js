// DCGFormer project page v4 (critic pass applied): nav state, lazy videos, walkthrough chapters, tabs, Table II view, before/after slider,
// lightbox, back-to-top. The teaser picks its 16:9 or 4:5 file in an inline script next to the video.
(function () {
  'use strict';
  const $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const mq = window.matchMedia ? window.matchMedia('(prefers-reduced-motion: reduce)') : null;
  const reduce = !!(mq && mq.matches);
  const hasIO = 'IntersectionObserver' in window;

  // ---------------------------------------------------------------- nav: border after scrolling, current section, back-to-top
  const nav = $('#topnav'), toTop = $('.to-top');
  const links = $$('.navlinks a[href^="#"]');
  const targets = links.map(a => ({ a, el: document.getElementById(a.getAttribute('href').slice(1)) })).filter(t => t.el);
  const navList = $('.navlinks');
  let current = null, ticking = false;
  function navFade() {
    if (!navList) return;
    const over = navList.scrollWidth > navList.clientWidth + 2;
    navList.classList.toggle('fade-l', over && navList.scrollLeft > 2);
    navList.classList.toggle('fade-r', over && navList.scrollLeft + navList.clientWidth < navList.scrollWidth - 2);
  }
  function update() {
    ticking = false;
    const y = window.scrollY, vh = window.innerHeight;
    if (nav) nav.classList.toggle('scrolled', y > 8);
    if (toTop) toTop.classList.toggle('show', y > vh * 0.9);
    const line = (nav ? nav.offsetHeight : 54) + vh * 0.32;
    let best = null, bestTop = -Infinity;
    for (const t of targets) {
      const r = t.el.getBoundingClientRect();
      if (r.top <= line && r.bottom > line && r.top > bestTop) { best = t; bestTop = r.top; }   // innermost section under the line
    }
    if (!best && y + vh >= document.documentElement.scrollHeight - 4) best = targets[targets.length - 1];
    if (best !== current) {
      current = best;
      links.forEach(a => { const on = !!best && a === best.a; a.classList.toggle('current', on); if (on) a.setAttribute('aria-current', 'location'); else a.removeAttribute('aria-current'); });
      if (navList && navList.scrollWidth > navList.clientWidth) {   // keep the current link visible in the scrollable phone nav
        const beh = reduce ? 'auto' : 'smooth';
        if (!best) navList.scrollTo({ left: 0, behavior: beh });
        else {
          const a = best.a, left = a.offsetLeft - navList.offsetLeft;
          if (left < navList.scrollLeft || left + a.offsetWidth > navList.scrollLeft + navList.clientWidth) navList.scrollTo({ left: Math.max(0, left - 28), behavior: beh });
        }
      }
    }
  }
  const onScroll = () => { if (!ticking) { ticking = true; requestAnimationFrame(update); } };
  window.addEventListener('scroll', onScroll, { passive: true });
  window.addEventListener('resize', () => { onScroll(); navFade(); });
  if (navList) navList.addEventListener('scroll', navFade, { passive: true });
  update(); navFade();

  // ---------------------------------------------------------------- videos
  // Below-the-fold videos carry data-src and get their src only when they come into view (lazy).
  // They play muted while visible; when they leave the view they pause once fully buffered, so no half-finished download is left open.
  // With reduced motion nothing autoplays: videos get controls and load only when the viewer presses play.
  const autoVids = $$('video[data-autoplay]');
  const isShown = v => !v.closest('[hidden]');
  const tryPlay = v => { const p = v.play(); if (p && p.catch) p.catch(() => {}); };
  const activate = v => {
    if (v.dataset.src && !v.getAttribute('src')) { if (reduce) v.preload = 'none'; v.src = v.dataset.src; }
  };
  const fullyBuffered = v => { const b = v.buffered; return v.duration > 0 && b.length > 0 && b.end(b.length - 1) >= v.duration - 0.3; };
  function softPause(v) {
    if (v.paused) return;
    // a video that has started loading keeps playing (off screen) until its file is complete, then pauses
    if (!v.getAttribute('src') || fullyBuffered(v)) { v.pause(); return; }
    if (v._waitBuf) return;
    v._waitBuf = true;
    const EV = ['progress', 'suspend', 'timeupdate'];
    const done = () => { v._waitBuf = false; EV.forEach(n => v.removeEventListener(n, check)); clearTimeout(v._bufT); };
    const check = () => { if (v._vis) { done(); return; } if (fullyBuffered(v)) { done(); v.pause(); } };
    EV.forEach(n => v.addEventListener(n, check));
    v._bufT = setTimeout(() => { done(); if (!v._vis) v.pause(); }, 20000);
  }
  if (reduce) {
    autoVids.forEach(v => { v.controls = true; activate(v); });
  } else if (hasIO) {
    const vio = new IntersectionObserver(es => es.forEach(e => {
      const v = e.target; v._vis = e.isIntersecting && e.intersectionRatio >= 0.2 && isShown(v);
      if (v._vis) { activate(v); tryPlay(v); } else softPause(v);
    }), { threshold: [0, 0.2] });
    autoVids.forEach(v => vio.observe(v));
  } else autoVids.forEach(v => { if (isShown(v)) { activate(v); tryPlay(v); } });
  // click on a looping result video pauses / resumes it
  $$('.stage video').forEach(v => v.addEventListener('click', () => { if (v.controls) return; if (v.paused) { activate(v); tryPlay(v); } else v.pause(); }));

  // ---------------------------------------------------------------- walkthrough: play button, chapter chips (jump to a step), current step
  const walk = $('#walk'), walkFig = walk ? walk.closest('.walk') : null;
  if (walk && walkFig) {
    const chips = $$('.chapter[data-t]');
    const starts = chips.map(c => +c.dataset.t);
    const playW = () => { walkFig.classList.add('playing'); const p = walk.play(); if (p && p.catch) p.catch(() => {}); };
    const seekTo = t => {
      const go = () => { try { walk.currentTime = t; } catch (_) { /* ignore */ } };
      if (walk.readyState >= 1) go(); else walk.addEventListener('loadedmetadata', go, { once: true });
      playW();
    };
    const btn = $('.walk-play', walkFig);
    if (btn) btn.addEventListener('click', playW);
    walk.addEventListener('play', () => walkFig.classList.add('playing'));
    chips.forEach(c => c.addEventListener('click', () => seekTo(+c.dataset.t + 0.5)));
    const mark = () => {
      let k = -1;
      for (let i = 0; i < starts.length; i++) if (walk.currentTime + 0.01 >= starts[i]) k = i;
      const on = walk.currentTime > 0 || !walk.paused;
      chips.forEach((c, i) => c.setAttribute('aria-current', on && i === k ? 'true' : 'false'));
    };
    walk.addEventListener('timeupdate', mark); walk.addEventListener('seeked', mark);
  }

  // ---------------------------------------------------------------- tabs (qualitative videos)
  const tabs = $$('.tabs [role="tab"]');
  function selectTab(tab, focus) {
    tabs.forEach(t => {
      const on = t === tab, panel = document.getElementById(t.getAttribute('aria-controls'));
      t.setAttribute('aria-selected', on ? 'true' : 'false'); t.tabIndex = on ? 0 : -1;
      if (!panel) return;
      panel.hidden = !on;
      const v = $('video', panel);
      if (!v) return;
      if (on) { activate(v); if (!reduce && !hasIO) tryPlay(v); }   // otherwise the observer starts it once it is laid out and visible
      else softPause(v);
    });
    if (focus) tab.focus();
  }
  tabs.forEach((t, i) => {
    t.addEventListener('click', () => selectTab(t, false));
    t.addEventListener('keydown', e => {
      let j = null;
      if (e.key === 'ArrowRight' || e.key === 'ArrowDown') j = (i + 1) % tabs.length; else if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') j = (i - 1 + tabs.length) % tabs.length;
      else if (e.key === 'Home') j = 0; else if (e.key === 'End') j = tabs.length - 1;
      if (j !== null) { e.preventDefault(); selectTab(tabs[j], true); }
    });
  });

  // ---------------------------------------------------------------- Table II: all columns / overall only, edge fade while more columns are hidden
  const t2 = $('.t2'), t2s = $('.t2-scroll');
  if (t2 && t2s) {
    const fade = document.createElement('div'); fade.className = 't2-fade';
    t2s.parentNode.insertBefore(fade, t2s); fade.appendChild(t2s);
    const edge = () => fade.classList.toggle('more-right', t2s.scrollLeft + t2s.clientWidth < t2s.scrollWidth - 4);
    t2s.addEventListener('scroll', edge, { passive: true }); window.addEventListener('resize', edge);
    // the table is narrower once the web fonts are in: measure again then, and whenever the table or its box changes size
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(edge);
    if ('ResizeObserver' in window) { const ro = new ResizeObserver(edge); ro.observe(t2); ro.observe(t2s); }
    window.addEventListener('load', edge);
    const btns = $$('[data-t2]');
    const setView = mode => {
      t2.classList.toggle('compact', mode === 'compact');
      btns.forEach(b => b.setAttribute('aria-pressed', b.dataset.t2 === mode ? 'true' : 'false'));
      t2s.scrollLeft = 0; edge();
    };
    btns.forEach(b => b.addEventListener('click', () => setView(b.dataset.t2)));
    setView('compact');   // overall metrics first, at every width; 'All columns' adds the eleven per-layer Dice columns
  }

  // ---------------------------------------------------------------- before / after slider
  $$('.ba').forEach(ba => {
    const top = $('.ba-top', ba), handle = $('.ba-handle', ba), range = $('.ba-range', ba);
    let drag = false;
    const set = p => { p = Math.max(0, Math.min(100, p)); top.style.clipPath = `inset(0 ${100 - p}% 0 0)`; handle.style.left = p + '%'; range.value = p; };
    const fromEvent = e => { const r = ba.getBoundingClientRect(); return 100 * (e.clientX - r.left) / r.width; };
    ba.addEventListener('pointerdown', e => { drag = true; try { ba.setPointerCapture(e.pointerId); } catch (_) { /* ignore */ } set(fromEvent(e)); });
    ba.addEventListener('pointermove', e => { if (drag) set(fromEvent(e)); });
    ['pointerup', 'pointercancel'].forEach(n => ba.addEventListener(n, () => { drag = false; }));
    range.addEventListener('input', () => set(+range.value));
    set(50);
    if (!reduce && hasIO) {   // one gentle hint swing when it first comes into view
      const hint = new IntersectionObserver(es => {
        if (!es[0].isIntersecting) return; hint.disconnect();
        const t0 = performance.now();
        const step = now => { const u = (now - t0) / 1600; if (u > 1 || drag) { if (!drag) set(50); return; } set(50 + 20 * Math.sin(u * Math.PI * 2)); requestAnimationFrame(step); };
        requestAnimationFrame(step);
      }, { threshold: 0.6 });
      hint.observe(ba);
    }
  });
  $$('[data-ba-swap]').forEach(b => b.addEventListener('click', () => {
    const ba = $(b.dataset.baTarget); if (!ba) return;
    $$('[data-ba-swap]').forEach(x => { const on = x === b; x.classList.toggle('active', on); x.setAttribute('aria-pressed', on ? 'true' : 'false'); });
    $('.ba-bottom img', ba).src = b.dataset.baSwap;
    const lab = $('.ba-label.right', ba); lab.textContent = b.dataset.label;
    if (b.dataset.dice) { const s = document.createElement('span'); s.className = 'ba-dice'; s.textContent = ' · ' + b.dataset.dice; lab.appendChild(s); }
  }));

  // ---------------------------------------------------------------- lightbox for the paper figures
  const lb = $('#lightbox');
  if (lb) {
    const img = $('img', lb), closeBtn = $('.lb-close', lb);
    let opener = null;
    const close = () => { if (lb.hidden) return; lb.hidden = true; img.removeAttribute('src'); document.body.style.overflow = ''; if (opener) opener.focus(); };
    $$('[data-zoom]').forEach(el => el.addEventListener('click', () => {
      const fig = el.closest('figure'), src = fig ? $('img', fig) : null;
      opener = el.tagName === 'BUTTON' ? el : (fig && $('.zoom-btn', fig)) || el;
      img.src = el.dataset.zoom; img.alt = src ? src.alt : '';
      lb.hidden = false; document.body.style.overflow = 'hidden'; closeBtn.focus();
    }));
    lb.addEventListener('click', close);
    document.addEventListener('keydown', e => { if (e.key === 'Escape') close(); else if (e.key === 'Tab' && !lb.hidden) { e.preventDefault(); closeBtn.focus(); } });
  }
})();
