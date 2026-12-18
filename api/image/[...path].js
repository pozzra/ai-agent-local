'use strict';

module.exports = function handler(_req, res) {
  res.setHeader('Cache-Control', 'no-store');
  return res.status(501).json({
    ok: false,
    error: 'Image generation needs the local Python Tiny-SD worker and is unavailable on Vercel serverless hosting. Run the app locally to generate images.',
  });
};
