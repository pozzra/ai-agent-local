'use strict';

const http = require('http');
const fs = require('fs');
const path = require('path');
const https = require('https');
const os = require('os');
const { randomBytes } = require('crypto');
const { spawn } = require('child_process');
const { chatModels, groqFetch, validateChatPayload } = require('./api/groq/shared');

const root = __dirname;
const port = Number(process.env.PORT) || 5173;
const imageOutputRoot = path.join(
  process.env.LOCALAPPDATA || path.join(os.homedir(), '.local', 'share'),
  'RXAA LLM',
  'generated-images'
);
const IMAGE_WORKER_PATH = path.join(root, 'local_image_model.py');
const IMAGE_WORKER_TIMEOUT_MS = 30 * 60 * 1000;
const IMAGE_WORKER_MAX_OUTPUT_BYTES = 24 * 1024 * 1024;
const IMAGE_MODEL_ID = 'segmind/tiny-sd';
const OLLAMA_CHAT_MAX_WAITERS = 32;
const imageJobs = new Map();
const ollamaChatWaiters = [];
let imageWorkerAction = '';
let activeImageJob = null;
let imageModelDownloaded = false;
let ollamaChatActive = false;

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.ico': 'image/x-icon',
  '.woff2': 'font/woff2',
  '.txt': 'text/plain; charset=utf-8',
  '.md': 'text/markdown; charset=utf-8',
};

const OLLAMA_CATALOG_SORTS = new Set(['popular', 'newest', 'name', 'price', 'context']);
const OLLAMA_CATALOG_MAX_BYTES = 2 * 1024 * 1024;
const OLLAMA_PROXY_ROUTES = new Map([
  ['/api/ollama/tags', { method: 'GET', path: '/api/tags' }],
  ['/api/ollama/chat', { method: 'POST', path: '/v1/chat/completions' }],
  ['/api/ollama/pull', { method: 'POST', path: '/api/pull' }],
  ['/api/ollama/delete', { method: 'DELETE', path: '/api/delete' }],
]);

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
  return decodeHtmlEntities(value.replace(/<[^>]*>/g, ' '))
    .replace(/\s+/g, ' ')
    .trim();
}

function parseOllamaCatalog(html, page) {
  const models = [];
  const links = html.matchAll(/<a\b[^>]*href="\/([^"?#]+)"[^>]*>([\s\S]*?)<\/a>/gi);

  for (const match of links) {
    const path = decodeHtmlEntities(match[1]);
    const id = path.startsWith('library/') ? path.slice('library/'.length) : path;
    const card = match[2];
    const title = card.match(/<h2\b[^>]*title="([^"]+)"/i);
    const description = card.match(/<p\b[^>]*>([\s\S]*?)<\/p>/i);
    const idParts = id.split('/');
    if (
      idParts.length > 3 ||
      idParts.some((part) => !/^[a-z0-9][a-z0-9._-]*$/i.test(part)) ||
      !title ||
      !description
    ) continue;

    const sizes = [];
    for (const badge of card.matchAll(/<span\b([^>]*)>([\s\S]*?)<\/span>/gi)) {
      const className = badge[1].match(/\bclass="([^"]*)"/i);
      if (className && className[1].includes('bg-[#ddf4ff]')) {
        const size = htmlText(badge[2]);
        if (/^\d+(?:\.\d+)?[mb]$/i.test(size)) sizes.push(size);
      }
    }

    const downloads = card.match(/title="([\d,]+) downloads"/i);
    models.push({
      id,
      name: htmlText(title[1]),
      description: htmlText(description[1]).slice(0, 500),
      sizes: sizes.slice(0, 12),
      downloads: downloads ? Number(downloads[1].replace(/,/g, '')) : 0,
    });
  }

  const next = html.match(/hx-get="\/search\?page=(\d+)/i);
  return {
    models,
    page,
    hasMore: Boolean(next && Number(next[1]) > page),
  };
}

function fetchOllamaCatalogPage(searchParams) {
  const query = (searchParams.get('q') || '').trim().slice(0, 80);
  const requestedPage = Number(searchParams.get('page') || 1);
  const page = Number.isInteger(requestedPage)
    ? Math.max(1, Math.min(requestedPage, 1000))
    : 1;
  const requestedSort = searchParams.get('sort') || 'popular';
  const sort = OLLAMA_CATALOG_SORTS.has(requestedSort) ? requestedSort : 'popular';
  const url = new URL('https://ollama.com/search');
  url.searchParams.set('c', 'local');
  if (page > 1) url.searchParams.set('page', String(page));
  if (sort !== 'popular') url.searchParams.set('o', sort);
  if (query) url.searchParams.set('q', query);

  return new Promise((resolve, reject) => {
    const request = https.get(
      url,
      {
        headers: {
          Accept: 'text/html',
          'User-Agent': 'RXAA-LLM/1.0',
          ...(page > 1 ? { 'HX-Request': 'true' } : {}),
        },
      },
      (response) => {
        if (response.statusCode !== 200) {
          response.resume();
          reject(new Error(`Ollama catalog returned HTTP ${response.statusCode || 'unknown'}.`));
          return;
        }

        let html = '';
        response.setEncoding('utf8');
        response.on('data', (chunk) => {
          html += chunk;
          if (Buffer.byteLength(html, 'utf8') > OLLAMA_CATALOG_MAX_BYTES) {
            response.destroy(new Error('Ollama catalog response exceeded the size limit.'));
          }
        });
        response.on('end', () => resolve(parseOllamaCatalog(html, page)));
        response.on('error', reject);
      }
    );
    request.setTimeout(15000, () => {
      request.destroy(new Error('Ollama catalog request timed out.'));
    });
    request.on('error', reject);
  });
}

function sendJson(res, status, payload) {
  res.writeHead(status, {
    'Content-Type': 'application/json; charset=utf-8',
    'Cache-Control': 'no-store',
    'X-Content-Type-Options': 'nosniff',
  });
  res.end(JSON.stringify(payload));
}

function imagePythonExecutable() {
  if (process.env.RXAA_PYTHON) return process.env.RXAA_PYTHON;
  const venvPython = path.join(
    root,
    '.venv',
    process.platform === 'win32' ? 'Scripts' : 'bin',
    process.platform === 'win32' ? 'python.exe' : 'python'
  );
  if (fs.existsSync(venvPython)) return venvPython;
  return process.env.PYTHON || (process.platform === 'win32' ? 'python' : 'python3');
}

function runImageWorker(action, payload) {
  return new Promise((resolve, reject) => {
    const child = spawn(imagePythonExecutable(), [IMAGE_WORKER_PATH, action], {
      cwd: root,
      windowsHide: true,
      env: {
        ...process.env,
        RXAA_IMAGE_OUTPUT_DIR: imageOutputRoot,
        HF_HUB_DISABLE_TELEMETRY: '1',
      },
    });
    let stdout = '';
    let stderr = '';
    let settled = false;
    const timeout = setTimeout(() => {
      child.kill();
      finishError(new Error('The local image task exceeded the 30-minute time limit.'));
    }, IMAGE_WORKER_TIMEOUT_MS);

    function finishError(error) {
      if (settled) return;
      settled = true;
      clearTimeout(timeout);
      reject(error);
    }

    child.stdout.setEncoding('utf8');
    child.stdout.on('data', (chunk) => {
      stdout += chunk;
      if (Buffer.byteLength(stdout, 'utf8') > IMAGE_WORKER_MAX_OUTPUT_BYTES) {
        child.kill();
        finishError(new Error('The local image worker returned too much output.'));
      }
    });
    child.stderr.setEncoding('utf8');
    child.stderr.on('data', (chunk) => {
      stderr = (stderr + chunk).slice(-16000);
    });
    child.on('error', (error) => {
      finishError(
        new Error(
          'Could not start the Python image worker. Check Python setup and image-requirements.txt. ' +
            error.message
        )
      );
    });
    child.on('close', (code) => {
      if (settled) return;
      clearTimeout(timeout);
      const lastLine = stdout.trim().split(/\r?\n/).pop();
      let result;
      try {
        result = lastLine ? JSON.parse(lastLine) : null;
      } catch {
        finishError(
          new Error(
            stderr.trim() ||
              'The local image worker did not return valid JSON. Check the Python image runtime.'
          )
        );
        return;
      }
      if (code !== 0 || !result || result.ok !== true) {
        finishError(
          new Error(
            (result && result.error) ||
              stderr.trim() ||
              'The local image worker failed without returning an error message.'
          )
        );
        return;
      }
      settled = true;
      resolve(result);
    });
    child.stdin.on('error', (error) => {
      if (error.code !== 'EPIPE') finishError(error);
    });
    child.stdin.end(JSON.stringify(payload || {}));
  });
}

async function runImageOperation(action, payload) {
  if (imageWorkerAction) {
    const error = new Error(
      'The local image model is busy with ' + imageWorkerAction + '. Try again when it finishes.'
    );
    error.statusCode = 409;
    throw error;
  }
  imageWorkerAction = action;
  try {
    return await runImageWorker(action, payload);
  } finally {
    imageWorkerAction = '';
  }
}

function startImageJob(action, payload) {
  if (imageWorkerAction) {
    const error = new Error(
      'The local image model is busy with ' + imageWorkerAction + '. Try again when it finishes.'
    );
    error.statusCode = 409;
    throw error;
  }
  const job = {
    id: randomBytes(16).toString('hex'),
    action,
    done: false,
    result: null,
    error: '',
  };
  imageWorkerAction = action;
  activeImageJob = job;
  imageJobs.set(job.id, job);
  while (imageJobs.size > 20) {
    imageJobs.delete(imageJobs.keys().next().value);
  }

  runImageWorker(action, payload)
    .then((result) => {
      if (action === 'generate') {
        if (typeof result.filename !== 'string' || !/^[a-f0-9]{32}\.png$/i.test(result.filename)) {
          throw new Error('The local image worker returned an invalid image filename.');
        }
        imageModelDownloaded = true;
        job.result = {
          model: result.model,
          image_url: '/api/image/generated/' + encodeURIComponent(result.filename),
        };
      } else {
        imageModelDownloaded = true;
        job.result = result;
      }
      job.done = true;
    })
    .catch((error) => {
      job.error = error.message || 'The local image task failed.';
      job.done = true;
    })
    .finally(() => {
      imageWorkerAction = '';
      if (activeImageJob === job) activeImageJob = null;
    });

  return job;
}

function checkImageMethod(req, res, method) {
  if (req.method === method) return true;
  res.setHeader('Allow', method);
  sendJson(res, 405, { ok: false, error: 'Method not allowed.' });
  return false;
}

async function handleImageStatus(req, res) {
  if (!checkImageMethod(req, res, 'GET')) return;
  if (activeImageJob) {
    sendJson(res, 200, {
      ok: true,
      model: IMAGE_MODEL_ID,
      runtime_available: true,
      model_downloaded: imageModelDownloaded,
      operation: activeImageJob.action,
    });
    return;
  }
  try {
    const status = await runImageOperation('status');
    imageModelDownloaded = status.model_downloaded === true;
    sendJson(res, 200, status);
  } catch (error) {
    sendJson(res, error.statusCode || 503, { ok: false, error: error.message });
  }
}

async function handleImageDownload(req, res) {
  if (!checkImageMethod(req, res, 'POST')) return;
  try {
    const job = startImageJob('download');
    sendJson(res, 202, { ok: true, job_id: job.id });
  } catch (error) {
    sendJson(res, error.statusCode || 500, { ok: false, error: error.message });
  }
}

function readJsonBody(req, maxBytes) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let totalBytes = 0;
    let rejected = false;
    req.on('data', (chunk) => {
      totalBytes += chunk.length;
      if (totalBytes > maxBytes) {
        if (!rejected) {
          rejected = true;
          reject(Object.assign(new Error('Request body is too large.'), { statusCode: 413 }));
        }
        return;
      }
      if (!rejected) chunks.push(chunk);
    });
    req.on('end', () => {
      if (rejected) return;
      try {
        const body = Buffer.concat(chunks).toString('utf8');
        resolve(body ? JSON.parse(body) : {});
      } catch {
        reject(Object.assign(new Error('Request body must contain valid JSON.'), { statusCode: 400 }));
      }
    });
    req.on('error', (error) => {
      if (!rejected) reject(error);
    });
  });
}

async function handleImageGenerate(req, res) {
  if (!checkImageMethod(req, res, 'POST')) return;
  try {
    const body = await readJsonBody(req, 8192);
    const prompt = typeof body.prompt === 'string' ? body.prompt.trim() : '';
    const negativePrompt =
      typeof body.negative_prompt === 'string' ? body.negative_prompt.trim() : '';
    if (!prompt || prompt.length > 2000 || negativePrompt.length > 2000) {
      sendJson(res, 400, {
        ok: false,
        error: 'Prompt is required and both prompts must be 2000 characters or fewer.',
      });
      return;
    }
    const job = startImageJob('generate', {
      prompt,
      negative_prompt: negativePrompt,
    });
    sendJson(res, 202, { ok: true, job_id: job.id });
  } catch (error) {
    sendJson(res, error.statusCode || 500, { ok: false, error: error.message });
  }
}

function handleImageJob(req, res, pathname) {
  if (!checkImageMethod(req, res, 'GET')) return;
  const match = pathname.match(/^\/api\/image\/jobs\/([a-f0-9]{32})$/i);
  const job = match && imageJobs.get(match[1]);
  if (!job) {
    sendJson(res, 404, { ok: false, error: 'Image task not found.' });
    return;
  }
  if (job.error) {
    sendJson(res, 200, { ok: false, done: true, error: job.error });
    return;
  }
  if (!job.done) {
    sendJson(res, 200, { ok: true, done: false, action: job.action });
    return;
  }
  sendJson(res, 200, { ok: true, done: true, result: job.result });
}

function handleGeneratedImage(pathname, res) {
  const match = pathname.match(/^\/api\/image\/generated\/([a-f0-9]{32}\.png)$/i);
  if (!match) {
    sendJson(res, 404, { ok: false, error: 'Generated image not found.' });
    return;
  }
  fs.readFile(path.join(imageOutputRoot, match[1]), (error, data) => {
    if (error) {
      sendJson(res, error.code === 'ENOENT' ? 404 : 500, {
        ok: false,
        error: error.code === 'ENOENT' ? 'Generated image not found.' : 'Could not read the generated image.',
      });
      return;
    }
    res.writeHead(200, {
      'Content-Type': 'image/png',
      'Cache-Control': 'private, max-age=31536000, immutable',
      'X-Content-Type-Options': 'nosniff',
    });
    res.end(data);
  });
}

function releaseOllamaChatSlot() {
  const next = ollamaChatWaiters.shift();
  if (next) {
    next.grant();
    return;
  }
  ollamaChatActive = false;
}

function acquireOllamaChatSlot(req, res) {
  return new Promise((resolve) => {
    const makeRelease = () => {
      let released = false;
      return () => {
        if (released) return;
        released = true;
        releaseOllamaChatSlot();
      };
    };

    if (req.aborted || res.destroyed) {
      resolve(null);
      return;
    }
    if (!ollamaChatActive) {
      ollamaChatActive = true;
      resolve(makeRelease());
      return;
    }
    if (ollamaChatWaiters.length >= OLLAMA_CHAT_MAX_WAITERS) {
      resolve(false);
      return;
    }

    let queued = true;
    const cleanup = () => {
      req.removeListener('aborted', waiter.cancel);
      res.removeListener('close', waiter.cancel);
    };
    const waiter = {
      grant() {
        if (!queued) return;
        queued = false;
        cleanup();
        resolve(makeRelease());
      },
      cancel() {
        if (!queued) return;
        queued = false;
        cleanup();
        const index = ollamaChatWaiters.indexOf(waiter);
        if (index !== -1) ollamaChatWaiters.splice(index, 1);
        resolve(null);
      },
    };
    req.once('aborted', waiter.cancel);
    res.once('close', waiter.cancel);
    ollamaChatWaiters.push(waiter);
  });
}

function isLoopbackHost(hostname) {
  return hostname === 'localhost' || hostname === '127.0.0.1' || hostname === '[::1]';
}

function isLocalOllamaProxyRequest(req) {
  try {
    const requestHost = req.headers['x-forwarded-host'] || req.headers.host || '';
    const requestHostname = new URL('http://' + requestHost.split(',')[0].trim()).hostname;
    if (!isLoopbackHost(requestHostname)) return false;

    const caller = req.headers.origin || req.headers.referer;
    return Boolean(caller) && isLoopbackHost(new URL(caller).hostname);
  } catch {
    return false;
  }
}

function handleOllamaProxy(req, res, route) {
  if (!isLocalOllamaProxyRequest(req)) {
    sendJson(res, 403, {
      error: 'Server Ollama proxy is only available at localhost. Remote websites must use the visitor’s own Ollama.',
    });
    return;
  }
  if (req.method !== route.method) {
    res.setHeader('Allow', route.method);
    sendJson(res, 405, { error: 'Method not allowed.' });
    return;
  }

  const forward = (releaseChatSlot) => {
    let slotReleased = false;
    let upstreamResponseReceived = false;
    const releaseSlot = () => {
      if (slotReleased || !releaseChatSlot) return;
      slotReleased = true;
      releaseChatSlot();
    };
    const headers = {};
    if (req.headers.accept) headers.Accept = req.headers.accept;
    if (req.headers['content-type']) headers['Content-Type'] = req.headers['content-type'];
    if (req.headers['content-length']) headers['Content-Length'] = req.headers['content-length'];

    const upstream = http.request(
      {
        hostname: '127.0.0.1',
        port: 11434,
        path: route.path,
        method: req.method,
        headers,
      },
      (upstreamResponse) => {
        upstreamResponseReceived = true;
        const responseHeaders = {
          'Cache-Control': 'no-store',
          'X-Content-Type-Options': 'nosniff',
        };
        if (upstreamResponse.headers['content-type']) {
          responseHeaders['Content-Type'] = upstreamResponse.headers['content-type'];
        }
        if (upstreamResponse.headers['content-length']) {
          responseHeaders['Content-Length'] = upstreamResponse.headers['content-length'];
        }

        res.writeHead(upstreamResponse.statusCode || 502, responseHeaders);
        upstreamResponse.on('end', releaseSlot);
        upstreamResponse.on('aborted', releaseSlot);
        upstreamResponse.on('error', (error) => {
          releaseSlot();
          res.destroy(error);
        });
        upstreamResponse.pipe(res);
      }
    );

    upstream.on('error', (error) => {
      releaseSlot();
      if (res.destroyed) return;
      if (res.headersSent) {
        res.destroy(error);
        return;
      }
      sendJson(res, 502, {
        error: 'Could not connect to local Ollama at 127.0.0.1:11434. Make sure Ollama is running.',
      });
    });
    upstream.on('close', () => {
      if (!upstreamResponseReceived) releaseSlot();
    });
    req.on('aborted', () => {
      upstream.destroy();
      releaseSlot();
    });
    res.on('close', () => {
      if (!res.writableEnded) {
        upstream.destroy();
        releaseSlot();
      }
    });
    res.on('finish', releaseSlot);
    req.pipe(upstream);
  };

  if (route.path !== '/v1/chat/completions') {
    forward(null);
    return;
  }

  acquireOllamaChatSlot(req, res).then((releaseChatSlot) => {
    if (releaseChatSlot === false) {
      req.resume();
      sendJson(res, 503, {
        error: 'The local AI request queue is full. Wait for a response and try again.',
      });
      return;
    }
    if (!releaseChatSlot) return;
    if (req.aborted || res.destroyed) {
      releaseChatSlot();
      return;
    }
    forward(releaseChatSlot);
  });
}

async function handleOllamaCatalog(req, res, searchParams) {
  if (req.method !== 'GET') {
    res.setHeader('Allow', 'GET');
    sendJson(res, 405, { error: 'Method not allowed.' });
    return;
  }

  try {
    const catalog = await fetchOllamaCatalogPage(searchParams);
    sendJson(res, 200, catalog);
  } catch (error) {
    sendJson(res, 502, {
      error: `Could not load Ollama’s model catalog: ${error.message}`,
    });
  }
}

async function handleGroqModels(req, res) {
  if (!isLocalOllamaProxyRequest(req)) {
    sendJson(res, 403, { error: 'The local Groq API is only available to browsers on this computer.' });
    return;
  }
  if (req.method !== 'GET') {
    res.setHeader('Allow', 'GET');
    sendJson(res, 405, { error: 'Method not allowed.' });
    return;
  }

  try {
    const upstream = await groqFetch('/models', { signal: AbortSignal.timeout(15000) });
    const payload = await upstream.json();
    if (!upstream.ok) {
      const message = payload && payload.error && payload.error.message;
      sendJson(res, upstream.status, { error: message || 'Groq model discovery failed.' });
      return;
    }
    sendJson(res, 200, { models: chatModels(payload) });
  } catch (error) {
    sendJson(res, error.statusCode || 502, { error: error.message || 'Could not load Groq models.' });
  }
}

async function handleGroqChat(req, res) {
  if (!isLocalOllamaProxyRequest(req)) {
    sendJson(res, 403, { error: 'The local Groq API is only available to browsers on this computer.' });
    return;
  }
  if (req.method !== 'POST') {
    res.setHeader('Allow', 'POST');
    sendJson(res, 405, { error: 'Method not allowed.' });
    return;
  }

  const controller = new AbortController();
  req.on('aborted', () => controller.abort());
  res.on('close', () => {
    if (!res.writableEnded) controller.abort();
  });

  try {
    const payload = validateChatPayload(await readJsonBody(req, 10 * 1024 * 1024));
    const upstream = await groqFetch('/chat/completions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });

    if (!upstream.ok) {
      const body = await upstream.text();
      res.writeHead(upstream.status, {
        'Content-Type': upstream.headers.get('content-type') || 'application/json; charset=utf-8',
        'Cache-Control': 'no-store',
      });
      res.end(body);
      return;
    }

    res.writeHead(upstream.status, {
      'Content-Type': upstream.headers.get('content-type') || 'text/event-stream; charset=utf-8',
      'Cache-Control': 'no-store',
      'X-Content-Type-Options': 'nosniff',
    });
    for await (const chunk of upstream.body) {
      if (res.destroyed) break;
      res.write(chunk);
    }
    res.end();
  } catch (error) {
    if (res.destroyed) return;
    if (res.headersSent) {
      res.destroy(error);
      return;
    }
    sendJson(res, error.statusCode || 502, { error: error.message || 'Could not connect to Groq.' });
  }
}

const server = http.createServer((req, res) => {
  let pathname;
  let requestUrl;

  try {
    requestUrl = new URL(req.url, 'http://localhost');
    pathname = decodeURIComponent(requestUrl.pathname);
  } catch {
    res.writeHead(400, { 'Content-Type': 'text/plain; charset=utf-8' });
    res.end('Bad request');
    return;
  }

  const ollamaRoute = OLLAMA_PROXY_ROUTES.get(pathname);
  if (ollamaRoute) {
    handleOllamaProxy(req, res, ollamaRoute);
    return;
  }

  if (pathname === '/api/groq/models') {
    handleGroqModels(req, res);
    return;
  }

  if (pathname === '/api/groq/chat') {
    handleGroqChat(req, res);
    return;
  }

  if (pathname === '/api/ollama/catalog') {
    handleOllamaCatalog(req, res, requestUrl.searchParams);
    return;
  }

  if (pathname === '/api/image/status') {
    handleImageStatus(req, res);
    return;
  }

  if (pathname === '/api/image/download') {
    handleImageDownload(req, res);
    return;
  }

  if (pathname === '/api/image/generate') {
    handleImageGenerate(req, res);
    return;
  }

  if (pathname.startsWith('/api/image/jobs/')) {
    handleImageJob(req, res, pathname);
    return;
  }

  if (pathname.startsWith('/api/image/generated/')) {
    handleGeneratedImage(pathname, res);
    return;
  }

  if (pathname === '/') pathname = '/index.html';

  const filePath = path.join(root, pathname);
  const relative = path.relative(root, filePath);

  if (relative.startsWith('..') || path.isAbsolute(relative)) {
    res.writeHead(403, { 'Content-Type': 'text/plain; charset=utf-8' });
    res.end('Forbidden');
    return;
  }

  fs.readFile(filePath, (error, data) => {
    if (error) {
      res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
      res.end('Not found');
      return;
    }

    res.writeHead(200, {
      'Content-Type': MIME[path.extname(filePath).toLowerCase()] || 'application/octet-stream',
      'Cache-Control': 'no-store',
      'X-Content-Type-Options': 'nosniff',
    });
    res.end(data);
  });
});

server.listen(port, () => {
  console.log('AI RXAA LLM is running at http://localhost:' + port + ' · Created by Rxaa');
});
