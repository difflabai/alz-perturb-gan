// The static table remains available even when scripts are blocked.
(() => {
  const root = document.getElementById('panel');
  const body = root.querySelector('tbody');
  const rows = Array.from(body.rows, tr => ({
    tr,
    ranks: tr.dataset.ranks ? tr.dataset.ranks.split(' ').map(Number) : [],
    added: !tr.dataset.ranks,
    follow: tr.dataset.follow === '1',
    gap: tr.dataset.gap,
    one: tr.dataset.needed === '1',
    nextpairs: tr.dataset.nextpairs === '1',
    lowerpairs: tr.dataset.lowerpairs === '1',
    flagged: tr.dataset.flagged === '1',
    cellgap: tr.dataset.cellgap === '1',
    cellfit: tr.dataset.cellfit === '1',
    celltested: tr.dataset.celltested === '1',
    cellsignal: tr.dataset.cellsignal === '1',
    cellwarning: tr.dataset.cellwarning === '1',
    flagpair: tr.dataset.flagpair === '1',
    recovered: tr.dataset.recovered === '1',
    twoadded: tr.dataset.twoadded === '1',
    newtests: tr.dataset.newtests === '1',
    caution: tr.dataset.caution === '1',
    backed: tr.dataset.backed === '1',
    recent: tr.dataset.recent === '1',
    reviewed: tr.dataset.reviewed === '1',
    matched: tr.dataset.matched === '1',
    repeated: tr.dataset.repeated === '1',
    replaced: tr.dataset.replaced === '1',
    recheck: tr.dataset.recheck === '1',
    nearby: tr.dataset.nearby === '1',
    fixed: tr.dataset.fixed === '1',
    peakgroup: tr.dataset.peakgroup === '1',
    peaknew: tr.dataset.peaknew === '1',
    clockpair: tr.dataset.clockpair === '1',
    clocknew: tr.dataset.clocknew === '1',
    clockmissing: tr.dataset.clockmissing === '1',
    markerpair: tr.dataset.markerpair === '1',
    markerflag: tr.dataset.markerflag === '1',
    markerwarn: tr.dataset.markerwarn === '1',
    markerblood: tr.dataset.markerblood === '1',
    againfirst: tr.dataset.againfirst === '1',
    againboth: tr.dataset.againboth === '1',
    formmatch: tr.dataset.formmatch === '1',
    formpair: tr.dataset.formpair === '1',
    formrepeat: tr.dataset.formrepeat === '1',
    formhold: tr.dataset.formhold === '1',
    hiddenall: tr.dataset.hiddenall === '1',
    hiddennew: tr.dataset.hiddennew === '1',
    hiddenitem: tr.dataset.hiddenitem === '1',
    exposurepeak: tr.dataset.exposurepeak === '1',
    exposurefits: tr.dataset.exposurefits === '1',
    exposurerobust: tr.dataset.exposurerobust === '1',
    exposurefluid: tr.dataset.exposurefluid === '1',
    proteinmatch: tr.dataset.proteinmatch === '1',
    proteintwo: tr.dataset.proteintwo === '1',
    proteinstable: tr.dataset.proteinstable === '1',
    dosechecked: tr.dataset.dosechecked === '1',
    doseover: tr.dataset.doseover === '1',
    doserepeat: tr.dataset.doserepeat === '1',
    doseskip: tr.dataset.doseskip === '1',
    rawextra: tr.dataset.rawextra === '1',
    rawflag: tr.dataset.rawflag === '1',
    rawnew: tr.dataset.rawnew === '1',
    screenfirst: tr.dataset.screenfirst === '1',
    screenknown: tr.dataset.screenknown === '1',
    screensalt: tr.dataset.screensalt === '1',
    screensignal: tr.dataset.screensignal === '1',
    humanfirst: tr.dataset.humanfirst === '1',
    humantarget: tr.dataset.humantarget === '1',
    anytrial: tr.dataset.anytrial === '1',
    gaptrial: tr.dataset.gaptrial === '1',
    firsttrial: tr.dataset.firsttrial === '1',
    wider: tr.dataset.wider === '1',
    seriousterms: tr.dataset.seriousterms === '1',
    comparable: tr.dataset.comparable === '1',
    openPair: tr.dataset.openPair === '1',
    trial: tr.dataset.trial === '1',
    retest: tr.dataset.retest === '1',
    alone: tr.dataset.alone === '1',
    fitsame: tr.dataset.fit === 'same',
    fitlower: tr.dataset.fit === 'lower',
    fitpause: tr.dataset.fit === 'pause',
    fitunknown: tr.dataset.fit === 'unknown',
    fitstrict: tr.dataset.fitstrict === '1',
    costtwonew: tr.dataset.cost === 'twonew',
    costanother: tr.dataset.cost === 'another',
    costrecheck: tr.dataset.cost === 'recheck',
    costverify: tr.dataset.cost === 'verify',
    timed: tr.dataset.timed === '1',
    paired: tr.dataset.paired === '1',
    donors: tr.dataset.donors === '1',
    sourcecheck: tr.dataset.sourcecheck === '1',
    changes: tr.dataset.changes === '1',
    name: tr.querySelector('.drug').textContent.toLowerCase(),
    result: tr.querySelector('.result').textContent,
    main: tr.dataset.main === 'pass',
    growth: tr.dataset.main === 'pass' && tr.dataset.growth === 'clear',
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
    const byName = ranking.value === 'name';
    const idx = Number(ranking.value);
    const term = normalize(query.value);
    const filter = subset.value;
    rows.sort((a, b) => {
      if (byName || (a.added && b.added)) return a.name.localeCompare(b.name, 'en');
      return (a.ranks[idx] ?? Infinity) - (b.ranks[idx] ?? Infinity);
    });
    const fragment = document.createDocumentFragment();
    let shown = 0;
    for (const row of rows) {
      const rank = row.ranks[idx];
      const ordinal = row.tr.querySelector('.ordinal');
      ordinal.hidden = byName;
      ordinal.textContent = byName ? '' : row.added ? 'No rank ' : String(rank);
      const keep = filter === 'all' || row.result === filter || row.gap === filter || (filter === 'ten' ? !row.added && rank <= 10 : row[filter]);
      const matches = term.startsWith('chembl')
        ? normalize(row.tr.id.slice(5)) === term
        : normalize(row.name).includes(term);
      row.tr.hidden = !(keep && matches);
      if (!row.tr.hidden) shown += 1;
      fragment.appendChild(row.tr);
    }
    body.replaceChildren(fragment);
    viewport.scrollTop = 0;
    const notice = byName ? '' : ' Rank shows the model’s prediction. Added medicines have no rank and appear last.';
    status.textContent = shown ? 'Showing ' + shown + ' of ' + rows.length + ' medicines.' + notice :
      'No medicines match these filters. Try another name or show all medicines.';
  }
  query.addEventListener('input', () => {
    if (query.value.trim()) subset.value = 'all';
    render();
  });
  ranking.addEventListener('change', () => {
    if (ranking.value === 'name' && subset.value === 'ten') subset.value = 'all';
    render();
  });
  subset.addEventListener('change', () => {
    if (subset.value === 'ten' && ranking.value === 'name') ranking.value = '0';
    render();
  });
  root.querySelector('#reset-panel').addEventListener('click', () => {
    query.value = '';
    ranking.selectedIndex = subset.selectedIndex = 0;
    root.querySelector('.key').open = false;
    render();
    query.focus();
  });
  function locate() {
    if (['#study-peaks', '#later-check', '#second-reading', '#repeat-value', '#active-forms', '#recovered-trials', '#exposure', '#proteins', '#lower-dose', '#growth-records', '#other-screens', '#more-trials', '#blood-fit', '#repeat-cost', '#time-check', '#missing-tests', '#paired-checks', '#needed', '#donor-check', '#source-check'].includes(location.hash)) {
      const block = document.getElementById(location.hash.slice(1));
      block.open = true;
      block.scrollIntoView({block: 'start'});
      return;
    }
    const filterName = location.hash.slice(1);
    const hasSubset = (filterName.startsWith('peak') || filterName.startsWith('clock') || filterName.startsWith('marker') || filterName.startsWith('again') || filterName.startsWith('form') || filterName.startsWith('hidden') || filterName.startsWith('exposure') || filterName.startsWith('protein') || filterName.startsWith('dose') || filterName.startsWith('raw') || filterName.startsWith('screen') || filterName.startsWith('human') || filterName.startsWith('cost') || filterName.startsWith('fit')) && Array.from(subset.options).some(o => o.value === filterName);
    if (hasSubset || ['#other-times', '#need-new', '#one-level', '#paired-list', '#next-pairs', '#cell-results', '#other-lab'].includes(location.hash)) {
      root.open = true;
      query.value = '';
      ranking.value = 'name';
      subset.value = hasSubset ? filterName : {'#other-times':'timed', '#need-new':'retest', '#one-level':'alone', '#paired-list':'paired', '#next-pairs':'nextpairs', '#cell-results':'celltested', '#other-lab':'donors'}[location.hash];
      render();
      root.scrollIntoView({block: 'start'});
      return;
    }
    if (['#drug-form', '#flags', '#individual', '#growth-model', '#growth-data', '#binding', '#blood-data', '#people', '#compare', '#repeats', '#first-result'].includes(location.hash)) {
      document.getElementById(location.hash.slice(1)).open = true;
      return;
    }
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
