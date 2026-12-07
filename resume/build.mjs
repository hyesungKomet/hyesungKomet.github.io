// Usage: node resume/build.mjs ko [--public] [--out <path.pdf>]
// --public 이면 사진, 생년월일, 연락처, 주소를 뺀다 (웹 공개용)
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { css, renderResume, esc } from './render.mjs';
const dir = path.dirname(new URL(import.meta.url).pathname);
const lang = process.argv[2] || 'ko';
const pub = process.argv.includes('--public');
const oi = process.argv.indexOf('--out');
const d = JSON.parse(fs.readFileSync(path.join(dir, `resume.${lang}.json`), 'utf8'));
const privPath = path.join(dir, 'private', 'private.json');
const p = !pub && fs.existsSync(privPath) ? JSON.parse(fs.readFileSync(privPath, 'utf8')) : {};
const photoDataUri = p.photo ? 'data:image/jpeg;base64,' + fs.readFileSync(path.join(dir, 'private', p.photo)).toString('base64') : '';
const html = `<!doctype html><html lang="${lang}"><head><meta charset="utf-8"><title>${esc(d.name_ko)} 이력서</title>
<style>@page { size: A4; margin: 0; } body { margin: 0; } ${css}</style></head><body>
${renderResume(d, { p, photoDataUri, pub, print: true })}
</body></html>`;
const out = path.join(dir, 'out'); fs.mkdirSync(out, { recursive: true });
const base = path.join(out, `${lang}${pub ? '-public' : ''}`);
fs.writeFileSync(base + '.html', html);
const pdf = oi > 0 ? path.resolve(process.argv[oi + 1]) : base + '.pdf';
const chrome = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
execFileSync(chrome, ['--headless=new', '--disable-gpu', '--no-pdf-header-footer', `--print-to-pdf=${pdf}`, `file://${base}.html`], { stdio: 'ignore' });
console.log(pdf);
