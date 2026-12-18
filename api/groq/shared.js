'use strict';

const GROQ_API_BASE = 'https://api.groq.com/openai/v1';
const MAX_CHAT_BODY_BYTES = 10 * 1024 * 1024;
const NON_CHAT_MODEL = /whisper|transcrib|speech|tts|guard/i;

function getApiKey() {
  const key = process.env.GROQ_API_KEY;
  if (!key) {
    const error = new Error('Groq is not configured. Set GROQ_API_KEY on the server and restart it.');
    error.statusCode = 503;
    throw error;
  }
  return key;
}

function validateChatPayload(payload) {
  if (!payload || typeof payload !== 'object' || Array.isArray(payload) ||
      typeof payload.model !== 'string' || payload.model.length > 128 ||
      !Array.isArray(payload.messages) || payload.messages.length < 1 ||
      payload.messages.length > 100) {
    const error = new Error('A valid model and chat message list are required.');
    error.statusCode = 400;
    throw error;
  }

  if (Buffer.byteLength(JSON.stringify(payload), 'utf8') > MAX_CHAT_BODY_BYTES) {
    const error = new Error('Chat request is too large.');
    error.statusCode = 413;
    throw error;
  }

  return payload;
}

function chatModels(payload) {
  const models = Array.isArray(payload && payload.data) ? payload.data : [];
  return models
    .filter((model) =>
      model &&
      typeof model.id === 'string' &&
      model.id.length <= 128 &&
      model.active !== false &&
      !NON_CHAT_MODEL.test(model.id)
    )
    .map((model) => ({
      id: model.id,
      name: model.id,
      ctx: Number.isFinite(model.context_window) ? model.context_window : 0,
      vision: /llama-4|vision|llava|pixtral/i.test(model.id),
      score: /llama-4|llama-3\.3-70b|qwen3-32b/i.test(model.id) ? 10 : 0,
    }))
    .sort((a, b) => b.score - a.score || b.ctx - a.ctx || a.id.localeCompare(b.id))
    .slice(0, 100);
}

async function groqFetch(path, options) {
  return fetch(GROQ_API_BASE + path, {
    ...options,
    headers: {
      Authorization: 'Bearer ' + getApiKey(),
      Accept: 'application/json',
      ...(options && options.headers),
    },
  });
}

module.exports = { chatModels, getApiKey, groqFetch, validateChatPayload };
