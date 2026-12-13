// Keep this local evaluator in lockstep with backend/reading_match.py,
// backend/malayalam_sandhi.py and the shared Malayalam fixtures.
const partialThreshold = 0.70;
const alignReadingDP = (() => {
  const shortOnsetThreshold = 0.85, minClusterOverlap = 0.40, prefixClusters = 4;
  const skipCost = 33, retryCost = 95, substitutionCost = 100;
  const SKIP = 0, EXTRA = 1, MATCH = 2, CLOSE = 3, REPLACE = 4, JOIN = 5, SPLIT = 6,
    RETRY = 7, DIRECTIONAL = 8, GAP_JOIN = 9;
  const variants = [
    ['nta', /ന്റ/g, 'ൻ്റ'],
    ['au', /([ക-ഺ])ൌ/g, '$1ൗ'],
    ['dot-reph', /ൎ(?=[ക-ഺ])/g, 'ർ'],
    ['half-u', /([ക-ഺ])ു്$/u, '$1്'],
    ['rtha', /ർത്ഥ/g, 'ർഥ'],
    ['dhyap', /^അദ്ധ്യാപ/u, 'അധ്യാപ'],
    ['povuka', /^പോവുക(?=യ|$)/u, 'പോകുക']
  ];

  function form(token, rules) {
    for (const [name, pattern, replacement] of variants) {
      const changed = token.replace(pattern, replacement);
      if (rules && changed !== token) rules.add(name);
      token = changed;
    }
    return token;
  }

  // Keep the same consonant + virama + consonant and mark boundaries
  // across browsers regardless of the installed Intl.Segmenter version.
  function graphemes(token) {
    const parts = [];
    for (const c of token) {
      if (parts.length && (/\p{M}/u.test(c) || (parts.at(-1).endsWith('്') && /[ക-ഺ]/u.test(c)))) {
        parts[parts.length - 1] += c;
      } else parts.push(c);
    }
    return parts;
  }

  // RapidFuzz normalized Indel similarity on either code points or clusters.
  function ratio(a, b) {
    if (a === b) return 1;
    const lengths = new Uint32Array(b.length + 1);
    for (const c of a) {
      let diagonal = 0;
      for (let k = 1; k <= b.length; k++) {
        const above = lengths[k];
        lengths[k] = c === b[k - 1] ? diagonal + 1 : Math.max(above, lengths[k - 1]);
        diagonal = above;
      }
    }
    return Number((2 * lengths[b.length] / (a.length + b.length)).toFixed(10));
  }

  function profile(token) {
    const key = form(token);
    return { key, chars: Array.from(key), clusters: graphemes(key) };
  }

  function penalty(left, right, threshold) {
    if (left.key === right.key) return 0;
    const fuzzy = ratio(left.chars, right.chars);
    if (fuzzy < threshold && (0.9 * fuzzy + 0.1 < threshold ||
        Math.min(left.clusters.length, right.clusters.length) <= prefixClusters ||
        !left.clusters.slice(0, prefixClusters).every((c, i) => c === right.clusters[i]))) {
      return substitutionCost;
    }
    if (Math.max(left.clusters.length, right.clusters.length) <= 3 &&
        left.chars[0] !== right.chars[0] && fuzzy < shortOnsetThreshold) return substitutionCost;
    const overlap = ratio(left.clusters, right.clusters);
    if (overlap < minClusterOverlap) return substitutionCost;
    return 68 + Math.round((1 - (fuzzy + overlap) / 2) * 30);
  }

  function directionalSandhi(left, right, following) {
    return /^[ക-ഺ]/u.test(following) && left.length >= 6 && left.slice(0, -1) === right.slice(0, -1) &&
      /(ോട്ട|േക്ക)[ു്]$/u.test(left) && 'ു്'.includes(right.at(-1)) && left !== right;
  }

  const vowels = { അ:'', ആ:'ാ', ഇ:'ി', ഈ:'ീ', ഉ:'ു', ഊ:'ൂ', എ:'െ', ഏ:'േ', ഐ:'ൈ', ഒ:'ൊ', ഓ:'ോ', ഔ:'ൗ' };
  const stems = { '്':'', 'ം':'മ', ൻ:'ന', ർ:'ര', ൾ:'ള', ൽ:'ല', ൺ:'ണ', ൿ:'ക' };
  function joins(left, right) {
    const forms = new Map([[left + right, 'word-boundary']]);
    const first = right[0], last = left.slice(-1);
    if (first in vowels) {
      const ending = vowels[first] + right.slice(1);
      if (last in stems) forms.set(left.slice(0, -1) + stems[last] + ending, 'vowel-join');
      else if (/[ാിീെേൈോക-ഺ]/u.test(last)) forms.set(left + 'യ' + ending, 'ya-glide');
      else if ('ുൂ'.includes(last)) {
        forms.set(left + 'വ' + ending, 'va-glide');
        if (right === 'ഇല്ല' && /(ന്നു|ത്തു|ച്ചു|ഞ്ഞു|ണ്ടു|യ്തു)$/u.test(left)) {
          forms.set(left.slice(0, -1) + ending, 'negative-verb');
        }
      }
    }
    if ('കചടതപശ'.includes(first) && left.length >= 2 && right.length >= 2 &&
        right[1] !== '്' && /[ക-ഺാിീെേൈോൺൻർൽൾം]/u.test(last)) {
      const stem = last === 'ം' ? left.slice(0, -1) : left;
      if (stem.length >= 2) forms.set(stem + first + '്' + right, 'boundary-doubling');
    }
    return forms;
  }

  function joinsAcrossOmissions(targets) {
    return targets.map((right, end) => {
      const forms = new Map();
      if (right.clusters.length < 2) return forms;
      for (const gap of [1, 2]) {
        const left = targets[end - gap - 1];
        if (!left || left.clusters.length < 2) continue;
        for (const [key, rule] of joins(left.key, right.key)) {
          if (!forms.has(key) && ['vowel-join', 'ya-glide', 'va-glide', 'boundary-doubling'].includes(rule)) {
            forms.set(key, {gap, rule});
          }
        }
      }
      return forms;
    });
  }

  function diagnostic(trace, expected, spoken, i, endI, j, endJ, status, sandhi, retry) {
    const a = expected.slice(i, endI).join(' '), b = spoken.slice(j, endJ).join(' ');
    const left = (trace.expected || expected).slice(i, endI).join(' ');
    const right = (trace.spoken || spoken).slice(j, endJ).join(' ');
    const rules = new Set();
    const first = a.split(' ').map(token => form(token, rules)).join(' ');
    const second = b.split(' ').map(token => form(token, rules)).join(' ');
    if (a === b) rules.clear();
    const reasons = { skipped:'later-anchor', extra:'insertion', partial:'approximate', incorrect:'substitution' };
    return {
      expected_index: left ? i : null, spoken_index: right ? j : null,
      expected: left, recognized: right, normalized_expected: a, normalized_recognized: b,
      comparison_expected: first, comparison_recognized: second,
      grapheme_similarity: a && b ? ratio(graphemes(first), graphemes(second)) : null,
      fuzzy_similarity: a && b ? ratio(Array.from(first), Array.from(second)) : null,
      sandhi, rules: [...rules], previous_attempt: retry ? (trace.spoken || spoken)[j - 1] : null,
      transcript: trace.transcript || 'final', status,
      reason: reasons[status] || (retry ? 'self-correction' : sandhi ? 'sandhi' :
        rules.size ? 'variant' : left !== right ? 'normalized' : 'exact')
    };
  }

  return function alignReadingDP(expected, spoken, threshold = partialThreshold, cache = null, trace = null) {
    const m = expected.length, n = spoken.length;
    // Reuse only committed rows whose token prefix is unchanged.
    const append = cache?.expected === expected && cache.threshold === threshold &&
      cache.spoken.length <= n && cache.spoken.every((word, i) => word === spoken[i]);
    const targets = append ? cache.targets : expected.map(profile);
    const heard = append ? cache.heard.slice() : [];
    const expectedJoins = append ? cache.expectedJoins :
      targets.map(({key}, i) => i ? joins(targets[i - 1].key, key) : null);
    const gapJoins = append ? cache.gapJoins : joinsAcrossOmissions(targets);
    const spokenJoins = append ? cache.spokenJoins.slice() : [];
    const path = append ? cache.path.slice() : [new Uint8Array(m + 1)];
    let older = append ? cache.older : null;
    let previous = append ? cache.previous : Int32Array.from({length: m + 1}, (_, i) => i * skipCost);
    const rows = append ? cache.rows : new Map();
    for (let j = path.length; j <= n; j++) {
      const current = profile(spoken[j - 1]), last = heard.at(-1);
      heard.push(current);
      spokenJoins.push(last ? joins(last.key, current.key) : null);
      let penalties = rows.get(current.key);
      if (!penalties) {
        penalties = new Uint8Array(m + 1);
        penalties[m] = substitutionCost;
        const costs = new Map();
        for (let i = 0; i < m; i++) {
          const t = targets[i];
          if (!costs.has(t.key)) costs.set(t.key, penalty(t, current, threshold));
          penalties[i] = costs.get(t.key);
        }
        if (rows.size >= 128) rows.delete(rows.keys().next().value);
        rows.set(current.key, penalties);
      }
      const insertion = next => last?.key === current.key ? 30 : next && next < substitutionCost ? 190 : 115;
      const row = new Int32Array(m + 1), steps = new Uint8Array(m + 1);
      row[0] = previous[0] + insertion(penalties[0]);
      steps[0] = EXTRA;
      for (let i = 1; i <= m; i++) {
        const target = targets[i - 1];
        const p = penalties[i - 1];
        let cost = previous[i - 1] + p;
        let step = p === 0 ? MATCH : p < substitutionCost ? CLOSE : REPLACE;
        if (step === MATCH && last && last.key !== current.key &&
            older[i - 1] + retryCost < cost && penalty(target, last, threshold) < substitutionCost) {
          cost = older[i - 1] + retryCost; step = RETRY;
        }
        if (p === 0 && i >= 2 && j >= 2 && older[i - 2] < cost &&
            directionalSandhi(targets[i - 2].key, last.key, target.key)) {
          cost = older[i - 2]; step = DIRECTIONAL;
        }
        if (i >= 2 && expectedJoins[i - 1].has(current.key) && previous[i - 2] < cost) {
          cost = previous[i - 2]; step = JOIN;
        }
        const across = gapJoins[i - 1].get(current.key);
        if (across) {
          const candidate = previous[i - across.gap - 2] + across.gap * skipCost;
          if (candidate < cost) { cost = candidate; step = GAP_JOIN; }
        }
        if (j >= 2 && spokenJoins[j - 1].has(target.key) && older[i - 1] < cost) {
          cost = older[i - 1]; step = SPLIT;
        }
        if (row[i - 1] + skipCost <= cost) {
          cost = row[i - 1] + skipCost; step = SKIP;
        }
        const extra = previous[i] + insertion(penalties[i]);
        if (extra <= cost) { cost = extra; step = EXTRA; }
        steps[i] = step;
        row[i] = cost;
      }
      path.push(steps);
      older = previous;
      previous = row;
    }
    if (cache) Object.assign(cache, {expected, threshold, spoken, targets, heard, expectedJoins, gapJoins, spokenJoins, rows,
      path, previous, older});
    let cursor = 0;
    for (let i = 1; i <= m; i++) if (previous[i] < previous[cursor]) cursor = i;
    const expectedStatus = Array(m).fill('unread'), spokenStatus = Array(n).fill('extra');
    const diagnostics = [];
    let i = cursor, j = n;
    while (i || j) {
      const step = path[j][i], endI = i, endJ = j;
      let rule = null;
      if (step === SKIP) expectedStatus[--i] = 'skipped';
      else if (step === EXTRA) j--;
      else if (step === JOIN || step === GAP_JOIN) {
        const key = heard[--j].key;
        const joined = step === GAP_JOIN ? gapJoins[i - 1].get(key) :
          {gap: 0, rule: expectedJoins[i - 1].get(key)};
        spokenStatus[j] = 'correct';
        i -= joined.gap + 2;
        for (let k = endI - 1; k >= i; k--) {
          const matched = k === i || k === endI - 1;
          expectedStatus[k] = matched ? 'correct' : 'skipped';
          if (trace) diagnostics.push(diagnostic(trace, expected, spoken, k, k + 1, j,
            matched ? endJ : j, expectedStatus[k], matched ? joined.rule : null, false));
        }
        continue;
      } else {
        if (step === SPLIT) rule = spokenJoins[j - 1].get(targets[i - 1].key);
        const state = step === CLOSE ? 'partial' : step === REPLACE ? 'incorrect' : 'correct';
        expectedStatus[--i] = state;
        spokenStatus[--j] = state;
        if (step === SPLIT) spokenStatus[--j] = state;
      }
      if (trace) diagnostics.push(diagnostic(trace, expected, spoken, i, endI, j, endJ,
        i < endI ? expectedStatus[i] : 'extra', rule, step === RETRY));
      if (step === RETRY) spokenStatus[--j] = 'retry';
      if (step === DIRECTIONAL) {
        expectedStatus[--i] = spokenStatus[--j] = 'correct';
        if (trace) diagnostics.push(diagnostic(trace, expected, spoken, i, i + 1, j, j + 1,
          'correct', 'directional-u', false));
      }
    }
    const result = {expected_status: expectedStatus, spoken_status: spokenStatus, current_index: cursor};
    if (trace) result.diagnostics = diagnostics.reverse();
    return result;
  };
})();
