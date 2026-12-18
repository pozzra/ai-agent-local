'use strict';

const { groqFetch, validateChatPayload } = require('./shared');

module.exports = async function handler(req, res) {
  if (req.method !== 'POST') {
    res.setHeader('Allow', 'POST');
    return res.status(405).json({ error: 'Method not allowed.' });
  }

  const controller = new AbortController();
  req.on('aborted', () => controller.abort());
  res.on('close', () => {
    if (!res.writableEnded) controller.abort();
  });

  try {
    const payload = validateChatPayload(req.body);
    const upstream = await groqFetch('/chat/completions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });

    if (!upstream.ok) {
      const body = await upstream.text();
      res.setHeader('Content-Type', upstream.headers.get('content-type') || 'application/json; charset=utf-8');
      res.setHeader('Cache-Control', 'no-store');
      return res.status(upstream.status).send(body);
    }

    res.setHeader('Content-Type', upstream.headers.get('content-type') || 'text/event-stream; charset=utf-8');
    res.setHeader('Cache-Control', 'no-store');
    res.setHeader('X-Content-Type-Options', 'nosniff');
    for await (const chunk of upstream.body) {
      if (res.destroyed) break;
      res.write(chunk);
    }
    return res.end();
  } catch (error) {
    if (res.destroyed) return;
    if (res.headersSent) {
      res.destroy(error);
      return;
    }
    const status = error.statusCode || 502;
    return res.status(status).json({ error: error.message || 'Could not connect to Groq.' });
  }
};
