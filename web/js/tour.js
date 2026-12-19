const tour = document.querySelector('.tour');
const stage = tour.querySelector('.tour-stage');
const steps = [...tour.querySelectorAll('nav button')];
const panels = [...tour.querySelectorAll('article')];
const reduced = matchMedia('(prefers-reduced-motion: reduce)');
const clamp = n => Math.max(0, Math.min(1, n));
const percent = n => n * 100 + '%';
let active = 0;
let frame = 0;
let previous = -1;

function paint(p) {
  if (previous === p) return;
  previous = p;
  const scrub = tour.classList.contains('scrub');
  const range = (start, end) => clamp((p - start) / (end - start));
  const round = scrub ? range(.02, .24) : 1;
  const cat = range(.3, .48);
  const wipe = p < .28 ? round : cat;
  const vote = range(.72, .95);
  const set = (key, value) => stage.style.setProperty('--' + key, value);
  set('round', percent(round));
  set('cat', percent(cat));
  set('line-x', percent(wipe));
  set('sweep', Math.sin(Math.PI * wipe));
  set('fit', range(.4, .49) * (1 - range(.59, .7)));
  set('vote', vote);
  set('lift', percent((1 - vote) * .35));
  set('zoom', scrub ? 1 + .09 * Math.sin(p * Math.PI) : 1);

  active = p < .33 ? 0 : p < .69 ? 1 : 2;
  steps.forEach((button, i) => {
    if (active === i) button.setAttribute('aria-current', 'step');
    else button.removeAttribute('aria-current');
    button.style.setProperty('--progress', scrub ? clamp((p - i / 3) * 3) : Number(i <= active));
    const panel = panels[i];
    panel.inert = i !== active;
    const offset = i === 0 ? range(.26,.33) : i === 1
      ? range(.62,.69) - (1 - range(.33,.4)) : range(.69,.76) - 1;
    panel.style.opacity = i === active ? 1 - .45 * Math.abs(offset) : 0;
    panel.style.transform = scrub ? 'translateY(' + (-offset * 20) + 'px)' : '';
  });
}

function update() {
  frame = 0;
  if (!tour.classList.contains('scrub') || !tour.offsetHeight) return;
  const top = parseFloat(getComputedStyle(stage).top);
  paint(clamp((top - tour.getBoundingClientRect().top) / (tour.offsetHeight - stage.offsetHeight)));
}

function layout() {
  if (!tour.offsetHeight) return;
  // Use a manual walkthrough if sticky content would extend below the viewport.
  const height = parseFloat(getComputedStyle(stage).minHeight);
  const room = innerHeight - document.querySelector('.topbar').offsetHeight - 18;
  tour.classList.toggle('scrub', !reduced.matches && height <= room &&
    height >= tour.querySelector('.tour-copy').offsetHeight + (innerWidth <= 740 ? 235 : 0));
  previous = -1;
  if (tour.classList.contains('scrub')) update();
  else paint(active / 2);
}

steps.forEach((button, i) => button.onclick = () => {
  if (!tour.classList.contains('scrub')) return paint(i / 2);
  const top = parseFloat(getComputedStyle(stage).top);
  const travel = tour.offsetHeight - stage.offsetHeight;
  window.scrollBy({ top: tour.getBoundingClientRect().top - top + [0.25, .53, 1][i] * travel, behavior: 'smooth' });
});
tour.querySelectorAll('[data-action]').forEach(button => {
  button.onclick = () => document.getElementById(button.dataset.action).click();
});
document.querySelector('#skipTour').onclick = () => {
  const gallery = document.querySelector('.models');
  gallery.focus({ preventScroll: true });
  gallery.scrollIntoView({ behavior: reduced.matches ? 'instant' : 'smooth' });
};
window.addEventListener('scroll', () => {
  if (!frame && tour.classList.contains('scrub')) frame = requestAnimationFrame(update);
}, { passive: true });
new ResizeObserver(layout).observe(tour.querySelector('.tour-copy'));
window.addEventListener('resize', layout);
reduced.addEventListener('change', layout);
layout();
