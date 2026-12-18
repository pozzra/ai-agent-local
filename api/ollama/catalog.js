'use strict';

function decodeHtmlEntities(value) {
  const named = { amp: '&', apos: "'", gt: '>', lt: '<', nbsp: ' ', quot: '"' };
  return value.replace(/&(#x[\da-f]+|#\d+|[a-z]+);/gi, (entity, code) => {
    if (code[0] !== '#') return named[code.toLowerCase()] || entity;
    const number = code[1].toLowerCase() === 'x'
      ? parseInt(code.slice(2), 16)
      : Number(code.slice(1));
    return Number.isFinite(number) && number <= 0x10ffff
      ? String.fromCodePoint(number)
      : entity;
  });
}

function htmlText(value) {
  return decodeHtmlEntities(value.replace(/<[^>]*>/g, ' ')).replace(/\s+/g, ' ').trim();
}

function parseCatalog(html, page) {
  const models = [];
  for (const match of html.matchAll(/<a\b[^>]*href="\/([^"?#]+)"[^>]*>([\s\S]*?)<\/a>/gi)) {
    const path = decodeHtmlEntities(match[1]);
    const id = path.startsWith('library/') ? path.slice(8) : path;
    const card = match[2];
    const title = card.match(/<h2\b[^>]*title="([^"]+)"/i);
    const description = card.match(/<p\b[^>]*>([\s\S]*?)<\/p>/i);
    if (!title || !description || id.split('/').length > 3 ||
        id.split('/').some((part) => !/^[a-z0-9][a-z0-9._-]*$/i.test(part))) continue;
    const sizes = [];
    for (const badge of card.matchAll(/<span\b([^>]*)>([\s\S]*?)<\/span>/gi)) {
      const className = badge[1].match(/\bclass="([^"]*)"/i);
      const size = htmlText(badge[2]);
      if (className && className[1].includes('bg-[#ddf4ff]') && /^\d+(?:\.\d+)?[mb]$/i.test(size)) sizes.push(size);
    }
    const downloads = card.match(/title="([\d,]+) downloads"/i);
    models.push({ id, name: htmlText(title[1]), description: htmlText(description[1]).slice(0, 500), sizes: sizes.slice(0, 12), downloads: downloads ? Number(downloads[1].replace(/,/g, '')) : 0 });
  }
  const next = html.match(/hx-get="\/search\?page=(\d+)/i);
  return { models, page, hasMore: Boolean(next && Number(next[1]) > page) };
}

module.exports = async function handler(req, res) {
  if (req.method !== 'GET') {
    res.setHeader('Allow', 'GET');
    return res.status(405).json({ error: 'Method not allowed.' });
  }
  const query = typeof req.query.q === 'string' ? req.query.q.trim().slice(0, 80) : '';
  const rawPage = Number(req.query.page || 1);
  const page = Number.isInteger(rawPage) ? Math.max(1, Math.min(rawPage, 1000)) : 1;
  const sorts = new Set(['popular', 'newest', 'name', 'price', 'context']);
  const sort = sorts.has(req.query.sort) ? req.query.sort : 'popular';
  const url = new URL('https://ollama.com/search');
  url.searchParams.set('c', 'local');
  if (page > 1) url.searchParams.set('page', String(page));
  if (sort !== 'popular') url.searchParams.set('o', sort);
  if (query) url.searchParams.set('q', query);
  try {
    const upstream = await fetch(url, { headers: { Accept: 'text/html', 'User-Agent': 'RXAA-LLM/1.0', ...(page > 1 ? { 'HX-Request': 'true' } : {}) }, signal: AbortSignal.timeout(15000) });
    if (!upstream.ok) throw new Error(`Ollama catalog returned HTTP ${upstream.status}.`);
    const html = await upstream.text();
    if (Buffer.byteLength(html, 'utf8') > 2 * 1024 * 1024) throw new Error('Ollama catalog response exceeded the size limit.');
    res.setHeader('Cache-Control', 's-maxage=300, stale-while-revalidate=600');
    return res.status(200).json(parseCatalog(html, page));
  } catch (error) {
    return res.status(502).json({ error: `Could not load Ollama’s model catalog: ${error.message}` });
  }
};
