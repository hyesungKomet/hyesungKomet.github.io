// 이력서 마크업과 CSS. build.mjs(PDF)와 src/pages/resume.astro(웹)가 같이 쓴다.
// 모든 CSS는 .rs 아래로 묶어 사이트 스타일과 섞이지 않게 한다.
export const esc = s => String(s ?? '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
const md = s => esc(s).replace(/\*\*(.+?)\*\*/g,'<b>$1</b>').replace(/\n/g,'<br>');

export const css = `
.rs { --accent: #1f4e9c; --side: #f2f3f5; --ink: #16181d; --muted: #5b6270; word-break: keep-all; overflow-wrap: break-word; font-family: "Pretendard", "Apple SD Gothic Neo", "Malgun Gothic", sans-serif; font-size: 8.7pt; color: var(--ink); line-height: 1.42; }
.rs *, .rs *::before { box-sizing: border-box; }
.rs-page { width: 210mm; max-width: 100%; background: #fff; display: grid; grid-template-rows: auto 1fr; }
.rs.print .rs-page { height: 297mm; overflow: hidden; }
.rs-head { display: grid; grid-template-columns: 32mm 1fr 60mm; gap: 6mm; align-items: center; padding: 10mm 14mm 6mm; }
.rs .nophoto { grid-column: span 2; }
.rs .photo { width: 32mm; height: 32mm; border-radius: 50%; overflow: hidden; background: #ddd; }
.rs .photo img { width: 100%; height: 125%; object-fit: cover; object-position: 50% 20%; margin: 0; }
.rs .name { font-size: 30pt; font-weight: 800; letter-spacing: 0.04em; line-height: 1.05; }
.rs .name small { font-size: 9pt; font-weight: 500; color: var(--muted); letter-spacing: 0; margin-left: 2mm; }
.rs .en { font-size: 12pt; font-weight: 700; margin-top: 1.5mm; letter-spacing: 0.05em; }
.rs .role { margin-top: 3mm; font-size: 10.5pt; font-weight: 700; color: var(--accent); }
.rs .hl { margin-top: 1.5mm; color: var(--muted); font-size: 8.4pt; line-height: 1.5; }
.rs .contact { list-style: none; margin: 0; padding: 0; font-size: 8.4pt; }
.rs .contact li { display: grid; grid-template-columns: 6mm 1fr; margin: 1mm 0; }
.rs .contact .i { color: var(--accent); font-weight: 700; font-size: 7.5pt; }
.rs .contact a { color: inherit; text-decoration: none; }
.rs-body { display: grid; grid-template-columns: 62mm 1fr; }
.rs-side { background: var(--side); padding: 6mm 6mm 5mm 14mm; }
.rs-main { padding: 6mm 14mm 5mm 7mm; }
.rs h2 { font-size: 10.5pt; font-weight: 700; color: var(--accent); margin: 0 0 2mm; padding: 0 0 1.2mm; border-bottom: 1px solid #c9ced8; line-height: 1.3; }
.rs-sec { margin-bottom: 4.2mm; }
.rs-side p { margin: 0 0 0.9mm; }
.rs .k { font-weight: 700; }
.rs .m { color: var(--muted); }
.rs .gpa { display: grid; grid-template-columns: 22mm 1fr; margin-top: 1.5mm; }
.rs .cl { display: flex; justify-content: space-between; align-items: baseline; gap: 2mm; margin: 0.8mm 0; }
.rs .cl > span:first-child { font-size: 8.4pt; }
.rs .cl .m { white-space: nowrap; font-size: 8pt; }
.rs .sk { margin-bottom: 2.2mm; }
.rs .sk ul { margin: 0.5mm 0 0; padding-left: 0; list-style: none; }
.rs .sk li { margin: 0; }
.rs .sk li::before { content: "- "; color: var(--muted); }
.rs .ln { display: grid; grid-template-columns: 27mm 1fr; gap: 2mm; margin: 0.8mm 0; }
.rs .ln .d { color: var(--muted); font-size: 8pt; font-variant-numeric: tabular-nums; white-space: nowrap; }
.rs .pj { margin-bottom: 3mm; break-inside: avoid; }
.rs .pj .h { display: grid; grid-template-columns: 27mm 1fr; gap: 2mm; }
.rs .pj .t { font-weight: 700; }
.rs .pj .s { color: var(--muted); font-size: 8.2pt; }
.rs .pj ul { margin: 0.8mm 0 0 29mm; padding-left: 3.4mm; list-style: disc; }
.rs .pj li { margin: 0.3mm 0; padding: 0; }
@media screen and (max-width: 820px) {
  .rs { font-size: 10pt; }
  .rs-page { width: 100%; }
  .rs-head { grid-template-columns: 1fr; padding: 6mm 5mm; gap: 4mm; }
  .rs .nophoto { grid-column: auto; }
  .rs-body { grid-template-columns: 1fr; }
  .rs-side, .rs-main { padding: 5mm; }
  .rs .pj ul { margin-left: 0; }
  .rs .ln, .rs .pj .h { grid-template-columns: 1fr; gap: 0; }
}
`;

export function renderResume(d, { p = {}, photoDataUri = '', pub = false, print = false } = {}) {
  const contact = [
    ['e', `<a href="mailto:${esc(d.email)}">${esc(d.email)}</a>`],
    ...(p.phone ? [['h', esc(p.phone)]] : []),
    ['g', `<a href="https://${esc(d.links[0][1])}">${esc(d.links[0][1])}</a>`],
    ['l', `<a href="https://${esc(d.links[1][1])}">${esc(d.links[1][1])}</a>`],
    ...(p.address ? [['a', esc(p.address)]] : []),
  ];
  const ico = {e:'✉', h:'☎', g:'GH', l:'in', a:'⌂'};
  const line = (date, body) => `<div class="ln"><span class="d">${date}</span><span>${body}</span></div>`;
  return `<div class="rs${print ? ' print' : ''}"><div class="rs-page">
<div class="rs-head">
  ${!pub && photoDataUri ? `<div class="photo"><img src="${photoDataUri}" alt="${esc(d.name_ko)} 사진"></div>` : ''}
  <div${pub ? ' class="nophoto"' : ''}>
    <div class="name">${esc(d.name_ko)}${p.birth ? `<small>${esc(p.birth)}</small>` : ''}</div>
    <div class="en">${esc(d.name_en.toUpperCase())}</div>
    <div class="role">${esc(d.role)}</div>
    <div class="hl">${esc(d.headline)}</div>
  </div>
  <ul class="contact">${contact.map(([k,v]) => `<li><span class="i">${ico[k]}</span><span>${v}</span></li>`).join('')}</ul>
</div>
<div class="rs-body">
<div class="rs-side">
  <div class="rs-sec"><h2>학력사항</h2>
    <p class="k">${esc(d.education.school)}</p><p>${esc(d.education.major)}</p><p class="m">${esc(d.education.period)}</p>
    ${d.education.gpa.map(([k,v]) => `<div class="gpa"><span>${esc(k)}</span><span class="k">${esc(v)}</span></div>`).join('')}
  </div>
  <div class="rs-sec"><h2>병역사항</h2>
    <p class="k">${esc(d.military.branch)}, ${esc(d.military.status)}</p><p>${esc(d.military.duty)}</p><p class="m">${esc(d.military.period)}</p>
  </div>
  <div class="rs-sec"><h2>자격증 및 어학</h2>
    ${d.certs.map(([n,dt]) => `<div class="cl"><span>${esc(n)}</span><span class="m">${esc(dt)}</span></div>`).join('')}
    <div style="height:1.5mm"></div>
    ${d.languages.map(([n,dt]) => `<div class="cl"><span>${esc(n)}</span><span class="m">${esc(dt)}</span></div>`).join('')}
  </div>
  <div class="rs-sec"><h2>활용 및 경험 기술</h2>
    ${d.skills.map(([k,items]) => `<div class="sk"><div class="k">${esc(k)}</div><ul>${items.map(i=>`<li>${esc(i)}</li>`).join('')}</ul></div>`).join('')}
  </div>
</div>
<div class="rs-main">
  <div class="rs-sec"><h2>주요 프로젝트</h2>
    ${d.projects.map(x => `<div class="pj"><div class="h"><span class="m" style="font-size:8pt">${esc(x.period)}</span><span><span class="t">${esc(x.title)}</span><br><span class="s">${esc(x.sub)}</span></span></div><ul>${x.items.map(i=>`<li>${md(i)}</li>`).join('')}</ul></div>`).join('')}
  </div>
  <div class="rs-sec"><h2>대외활동 및 교육</h2>
    ${d.activities.map(([dt,n,note]) => line(esc(dt), `<b>${esc(n)}</b> <span class="m">${esc(note)}</span>`)).join('')}
  </div>
  <div class="rs-sec"><h2>수상 및 장학</h2>
    ${d.awards.map(([dt,n]) => line(esc(dt), esc(n))).join('')}
  </div>
</div>
</div></div></div>`;
}
