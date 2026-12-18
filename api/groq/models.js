'use strict';

const { chatModels, groqFetch } = require('./shared');

module.exports = async function handler(req, res) {
  if (req.method !== 'GET') {
    res.setHeader('Allow', 'GET');
    return res.status(405).json({ error: 'Method not allowed.' });
  }

  try {
    const upstream = await groqFetch('/models', { signal: AbortSignal.timeout(15000) });
    const payload = await upstream.json();
    if (!upstream.ok) {
      const message = payload && payload.error && payload.error.message;
      return res.status(upstream.status).json({ error: message || 'Groq model discovery failed.' });
    }
    res.setHeader('Cache-Control', 'no-store');
    return res.status(200).json({ models: chatModels(payload) });
  } catch (error) {
    return res.status(error.statusCode || 502).json({ error: error.message || 'Could not load Groq models.' });
  }
};
