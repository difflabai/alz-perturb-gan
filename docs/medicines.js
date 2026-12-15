// The static table remains available even when scripts are blocked.
(() => {
  const root = document.getElementById('panel');
  const body = root.querySelector('tbody');
  const rows = Array.from(body.rows, tr => ({
    tr,
    ranks: tr.dataset.ranks.split(' ').map(Number),
    name: tr.querySelector('.drug').textContent.toLowerCase(),
    main: tr.cells[1].classList.contains('call-pass'),
    growth: tr.cells[1].classList.contains('call-pass') && tr.cells[4].classList.contains('call-clear'),
    dose: tr.dataset.dose === 'pass',
    peak: tr.dataset.peak === 'pass'
  }));
  const query = document.getElementById('query');
  const ranking = document.getElementById('ranking');
  const subset = document.getElementById('subset');
  const status = document.getElementById('selection');
  const viewport = root.querySelector('.panel-scroll');
  const normalize = value => value.trim().toLowerCase().replace(/[\s-]+/g, '');
  function render() {
    const idx = Number(ranking.value);
    const term = normalize(query.value);
    const filter = subset.value;
    rows.sort((a, b) => a.ranks[idx] - b.ranks[idx]);
    const fragment = document.createDocumentFragment();
    let shown = 0;
    for (const row of rows) {
      const rank = row.ranks[idx];
      row.tr.querySelector('.ordinal').textContent = String(rank);
      const keep = filter === 'all' || (filter === 'ten' ? rank <= 10 : row[filter]);
      row.tr.hidden = !(keep && normalize(row.name).includes(term));
      if (!row.tr.hidden) shown += 1;
      fragment.appendChild(row.tr);
    }
    body.replaceChildren(fragment);
    viewport.scrollTop = 0;
    status.textContent = shown ? 'Showing ' + shown + ' of ' + rows.length + ' medicines.' :
      'No medicines match these filters. Try another name or show all medicines.';
  }
  query.addEventListener('input', () => {
    if (query.value.trim()) subset.value = 'all';
    render();
  });
  ranking.addEventListener('change', render);
  subset.addEventListener('change', render);
  root.querySelector('#reset-panel').addEventListener('click', () => {
    query.value = '';
    ranking.selectedIndex = subset.selectedIndex = 0;
    render();
    query.focus();
  });
  function locate() {
    if (location.hash === '#medicines' || location.hash === '#panel') {
      root.open = true;
      return;
    }
    const target = rows.find(row => row.tr.id === location.hash.slice(1));
    if (!target) return;
    root.open = true;
    query.value = '';
    subset.value = 'all';
    render();
    target.tr.scrollIntoView({block: 'center'});
  }
  document.querySelectorAll('a[href="#medicines"]').forEach(link =>
    link.addEventListener('click', () => { root.open = true; })
  );
  root.querySelector('.filters').hidden = false;
  render();
  locate();
  window.addEventListener('hashchange', locate);
})();
