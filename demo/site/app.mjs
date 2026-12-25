const $ = selector => document.querySelector(selector)
const page = $('#page')
const fmt = n => n?.toLocaleString('en-AU') ?? '—'
const pct = (n, digits=1) => n == null ? '—' : n.toFixed(digits) + '%'
const escape = value => String(value).replaceAll('&','&amp;').replaceAll('<','&lt;')
  .replaceAll('>','&gt;').replaceAll('"','&quot;')
const modes = ['Car','Walking','Public Transport','Cycling','Other']
const colors = ['#2864dc','#008a79','#ee9416','#8354ce','#8498b1']
const period = { MorningPeak:'Morning peak', OffPeak:'Off-peak', EveningPeak:'Evening peak' }
const pages = {overview:'Travel overview', complexity:'Trip complexity', quality:'Data quality',
  evaluation:'Model evaluation', predict:'Predict a trip'}
const paths = {
  overview:'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
  complexity:'M9 5a3 3 0 1 0-6 0 3 3 0 1 0 6 0m6 14a3 3 0 1 0 6 0 3 3 0 1 0-6 0M9 5h8.5a3.5 3.5 0 1 1 0 7h-11a3.5 3.5 0 1 0 0 7H15',
  quality:'M12 2 4 5v6q0 7 8 11 8-4 8-11V5ZM8.5 11.5l2.5 2.5 5-5',
  evaluation:'M3 3v18h18M8 16v-5m5 5V5m5 11V9',
  home:'M2 11 12 3l10 8M5 9v12h5v-7h4v7h5V9',
  pin:'M20 10c0 5.3-8 12-8 12S4 15.3 4 10a8 8 0 1 1 16 0m-5 0a3 3 0 1 0-6 0 3 3 0 1 0 6 0',
  Car:'M3 12l2-6q.35-1 2-1h10q1.65 0 2 1l2 6v6H3zm0 0h18M5 18v2m14-2v2M6 15h1m10 0h1M2 10h2m16 0h2',
  Walking:'M16 4a1.7 1.7 0 1 1-3.4 0A1.7 1.7 0 0 1 16 4M5 12l2-3 5-1 4 4h3m-7-4-2 7 4 2 1 5m-5-7-2 4-4 2',
  'Public Transport':'M5 16V5q0-3 7-3t7 3v11q0 2-2 2H7q-2 0-2-2M5 6h14m-14 6h14M8 15h.5m7 0h.5M9 18l-3 4m9-4 3 4M8 20h8',
  Cycling:'M9 16a4 4 0 1 1-8 0 4 4 0 1 1 8 0m14 0a4 4 0 1 1-8 0 4 4 0 1 1 8 0M5 16l4-8h7l-5 8-4-11H5m0 11h6m8 0L15 4h3M5 5h4',
  Other:'M4 12h2m5 0h2m5 0h2',
  info:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M12 11v5m0-9v.3',
}
const icon = name => `<svg aria-hidden="true" width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="${paths[name]}"/></svg>`
$('nav').innerHTML = Object.entries(pages).slice(0,4).map(([id,name]) =>
  `<a href="#${id}">${icon(id)}${id==='overview'?'Overview':name}</a>`).join('')

let data
const values = field => [...new Set(data.complexity.map(r=>r[field]).filter(Boolean))].sort()
const count = (metric, detail) => data.quality.find(x=>x.metric===metric && (!detail||x.detail===detail))?.row_count
const drop = (id,label,all,options) => `<label>${label}<select id="${id}">
  ${all?`<option value="">${all}</option>`:''}${options.map(v=>
  `<option value="${escape(v)}">${escape(period[v]||v)}</option>`).join('')}</select></label>`
const table = (headers, rows, cls='') => `<div class="scroller" tabindex="0"><table class="${cls}">
  <thead><tr>${headers.map(v=>`<th scope="col">${v}</th>`).join('')}</tr></thead>
  <tbody>${rows.map(row=>`<tr><th scope="row">${row[0]}</th>${row.slice(1).map(v=>`<td>${v}</td>`).join('')}</tr>`).join('')}</tbody>
  </table></div>`
const note = content => `<div class="note">${icon('info')}<div>${content}</div></div>`
const tiles = rows => `<div class="tiles">${rows.map(([label,n])=>`<div><span>${label}</span><strong>${n}</strong></div>`).join('')}</div>`
const small = n => n>0 && n<100 ? '<small>Small sample</small>' : ''

function overview() {
  page.innerHTML = `<section class="panel">
    <div class="panel-head">
      <h2>Mode share by home region</h2>
      <div class="toggle" role="group" aria-label="Measure">
        <button aria-pressed="true">Sample</button><button aria-pressed="false">Survey weighted</button>
      </div>
    </div>
    <div class="filters">${drop('period','Departure time','All times',Object.keys(period))}
      ${drop('purpose','Trip purpose','All purposes',values('trip_purpose'))}
      <div id="selected" aria-live="polite"></div>
    </div>
    <div class="legend" role="group" aria-label="Select a mode to compare shares">
      ${modes.map((m,i)=>`<button aria-pressed="false" style="--c:${colors[i]}">${icon(m)}${m}</button>`).join('')}
    </div>
    <div id="chart"></div>
    ${note('Home region is where the traveller lives. Shares include every mode. School buses count as public transport. Other covers modes outside the four prediction classes.')}
  </section>
  <section class="panel" id="comparison"></section>
  <details class="panel"><summary>How to read these figures</summary>
    <p>Sample share divides trips by all trips in the same group. Weighted share divides the sum of trip weights for a mode by the sum for all modes in that group. Each trip contributes once, regardless of how many stops it contains.</p>
    <p>Morning peak covers 06:00–09:59 and evening peak covers 16:00–19:59. After-midnight trips keep their assigned survey day. A dash means no estimate is available. Small samples below 100 trips warrant extra caution. Figures are descriptive and rounded independently.</p></details>`
  let weighted=false, focus=-1
  const toggles = [...page.querySelectorAll('.toggle button')]
  const keys = [...page.querySelectorAll('.legend button')]
  toggles.forEach((b,i)=>b.onclick=()=>{weighted=!!i; draw()})
  keys.forEach((b,i)=>b.onclick=()=>{focus=focus===i?-1:i; draw()})
  $('#period').onchange=$('#purpose').onchange=draw

  function draw() {
    toggles.forEach((b,i)=>b.setAttribute('aria-pressed',weighted===!!i))
    keys.forEach((b,i)=>b.setAttribute('aria-pressed',focus===i))
    const subset=data.shares.filter(r=>r.home_region && r.day_type &&
      r.time_period===($('#period').value||null) && r.trip_purpose===($('#purpose').value||null))
    const groups=values('home_region').flatMap(region=>values('day_type').map(day=>{
      const rows=subset.filter(r=>r.home_region===region && r.day_type===day)
      const stats=modes.map(mode=>{
        const r=rows.find(x=>x.travel_mode===mode)
        return {sample:rows.length?(r?.sample_share_pct??0):null,
          weighted:rows[0]?.weighted_share_pct==null?null:(r?.weighted_share_pct??0)}
      })
      return {region,day,n:rows[0]?.total_trips||0,stats}
    }))
    $('#selected').innerHTML=`<b>${fmt(groups.reduce((s,r)=>s+r.n,0))}</b> trips selected`
    const rate = stat => weighted?stat.weighted:stat.sample
    $('#chart').innerHTML=values('home_region').map(region=>`<div class="region"><h3>${escape(region)}</h3>
      ${groups.filter(g=>g.region===region).map(g=>{
        const bars=g.stats.map((s,i)=>{
          const n=rate(s)
          if (!n) return ''
          const label=`${modes[i]} · ${pct(n,2)}`
          return `<div title="${label}" style="width:${n}%;background:${colors[i]};opacity:${focus===-1||focus===i?1:0.19}">
            <span class="${n<5?'narrow':n<11?'medium':''}">${pct(n)}</span></div>`
        }).join('')
        const alt=g.stats.map((s,i)=>modes[i]+' '+pct(rate(s),2)).join(', ')
        return `<div class="bar-row"><span>${escape(g.day)}</span>
          <div class="bar" role="img" aria-label="${alt}">${bars||'<em>No estimate</em>'}</div>
          <span class="n">${focus<0?`n = ${fmt(g.n)}`:`<b>${pct(rate(g.stats[focus]),2)}</b>`}</span></div>`
      }).join('')}</div>`).join('')
    const i=focus<0?2:focus
    $('#comparison').innerHTML=`<h2>${modes[i]} <span class="sub">· Effect of weighting</span></h2>
      <p class="muted">Select a mode in the chart legend to compare estimates. The difference is in percentage points.</p>`+
      table(['Home region','Day','Trips','Sample','Weighted','Difference'],groups.map(g=>{
        const s=g.stats[i], change=s.weighted-s.sample
        return [escape(g.region)+small(g.n),escape(g.day),fmt(g.n),pct(s.sample,2),pct(s.weighted,2),
          s.weighted==null?'—':(change>0?'+':'')+change.toFixed(2)+' pp']
      }))
  }
  draw()
}


function complexity() {
  page.innerHTML=`<section class="panel"><h2>Which trips involve more than one segment?</h2>
    <div class="filters">
    ${drop('region','Home region','All regions',values('home_region'))}
    ${drop('day','Survey day','All days',values('day_type'))}
    ${drop('group','Group by',null,['Purpose and time','Trip purpose','Departure time'])}
    ${drop('min','Minimum sample',null,['100 trips','All sizes'])}
    </div><div id="results" aria-live="polite"></div>
    ${note('A stop record describes movement to a stop. It can include a walking leg. Multiple segments do not necessarily indicate a public transport transfer.')}
    </section><section class="panel"><h2>How the join preserves trips</h2>
    <p>SQL counts stop records for each trip before joining the counts back to trips. That keeps one row and one survey weight per trip. The warehouse checks trip counts, distinct IDs and total weights before publishing the results.</p>
    <a class="inline" href="https://github.com/FRANCOIS128/vista-travel-mode-prediction/blob/main/docs/query-plan.md#why-the-stop-join-matters">See the reconciliation query ↗</a></section>`
  function update() {
    const set=data.complexity.filter(r=>r.home_region===($('#region').value||null) &&
      r.day_type===($('#day').value||null))
    const total=set.find(r=>!r.trip_purpose&&!r.time_period)
    const group=$('#group').selectedIndex
    const rows=set.filter(r=>!!r.trip_purpose===(group!==2) && !!r.time_period===(group!==1)
      && ($('#min').selectedIndex===1 || r.trip_count>=100))
      .sort((a,b)=>b.multi_stop_pct-a.multi_stop_pct)
    const summary=total?tiles([['Single segment',fmt(total.single_stop_trips)],['Multiple segments',fmt(total.multi_stop_trips)],
      ['Multi-segment share',pct(total.multi_stop_pct,2)]]):''
    const breakdown=table(['Trip group','Trips','Multi-segment','Share'],rows.map(r=>[
      [escape(r.trip_purpose||''),period[r.time_period]].filter(Boolean).join(' · ')+small(r.trip_count),
      fmt(r.trip_count),fmt(r.multi_stop_trips),
      `<span class="rate"><i style="--pc:${r.multi_stop_pct}%"></i>${pct(r.multi_stop_pct,2)}</span>`]))
    $('#results').innerHTML=summary+`<p class="muted">These are unweighted sample counts. The minimum sample applies only to the table.</p>`+
      (rows.length?breakdown:'<p>No groups meet this threshold. Choose All sizes to see smaller samples.</p>')
  }
  page.querySelectorAll('select').forEach(s=>s.onchange=update)
  update()
}

function quality() {
  const names={household:'dim_household',person:'dim_person',trips:'fct_trip',stops:'fct_stop',
    journey_to_work:'fct_journey_to_work',journey_to_education:'fct_journey_to_education'}
  const time=new Date(data.published_at).toLocaleString('en-AU',{dateStyle:'medium',timeStyle:'short',timeZone:'UTC'})
  const excluded=data.exclusions.reduce((a,r)=>a+r.trips,0)
  page.innerHTML=`<section class="panel"><h2>Snapshot reconciliation</h2>
    <p class="muted">Published ${time} UTC · Batch <code>${escape(data.batch_id.slice(0,12))}</code></p>
    ${table(['Source','Read','Loaded','Published','Check'],data.files.map(r=>{
      const total=count('Published rows',names[r.source_name])
      return [escape(r.source_name.replaceAll('_',' ')),fmt(r.rows_read),fmt(r.rows_written),fmt(total),
        r.rows_read===r.rows_written&&total===r.rows_written?'<strong class="ok">✓ Match</strong>':'Review']
    }),'sources')}
    ${note('Each source keeps its original grain. A journey can cover several trips. Work and education journeys remain separate from trip totals.')}
    </section>
    <section class="panel"><h2>Missing values and diary hours</h2>
    ${tiles([['Trips missing distance',fmt(count('Missing','cumdist'))],
       ['Households missing income',fmt(count('Missing','hhinc_group'))],
       ['After-midnight trips',fmt(count('After midnight'))]])}
    <p>Survey hours 24–27 map to 00:00–03:59 on the next calendar day. The original survey day stays intact. Missing distances remain null and distance is excluded from the prediction model.</p></section>
    <section class="panel"><h2>What falls under Other?</h2>
    <p>All ${fmt(excluded)} trips below count towards mode shares. The four-class model excludes them, leaving ${fmt(count('ML retained'))} eligible trips.</p>
    ${table(['Recorded mode','Reason','Trips'],data.exclusions.map(r=>
      [escape(r.linkmode),escape(r.exclusion_reason),fmt(r.trips)]))}</section>`
}

function evaluation() {
  const m=data.metrics, split=m.split, labels=m.labels
  const best=Object.entries(m.cv).sort((a,b)=>b[1].mean-a[1].mean)
  const index=labels.indexOf('Cycling')
  page.innerHTML=`<section class="panel">
    <div class="panel-head"><h2>${escape(m.model)} on unseen households</h2>
    <a href="#predict" class="inline">Try a prediction →</a></div>
    ${tiles([['Macro-F1',m.macro_f1.toFixed(4)],['Balanced accuracy',pct(100*m.balanced_accuracy,2)],
      ['Shared households',fmt(split.overlap)]])}
    <p>Training used ${fmt(split.train_trips)} trips from ${fmt(split.train_households)} households. The final test used ${fmt(split.test_trips)} trips from ${fmt(split.test_households)} different households. The model uses pre-trip inputs and excludes IDs, recorded distance, duration, stop details and trip order.</p>
    ${table(['Observed mode','Test trips','Precision','Recall','F1'],labels.map(label=>{
      const c=m.per_class[label]
      return [escape(label),fmt(c.support),pct(c.precision*100),pct(c.recall*100),c.f1.toFixed(3)]
    }))}
    </section><section class="panel"><h2>Confusion matrix</h2>
    <p class="muted">Rows show observed modes. Columns show predicted modes. Shading reflects the proportion within each row.</p>
    ${table(['Observed ↓  Predicted →',...labels.map(escape)],m.confusion_matrix.map((row,i)=>
      [escape(labels[i]),...row.map(n=>`<span style="background:rgba(40,100,220,${.03+.42*n/m.per_class[labels[i]].support})">${fmt(n)}</span>`)]),'matrix')}
    ${note(`The model correctly identified ${m.confusion_matrix[index][index]} of ${m.per_class.Cycling.support} cycling trips. Read this estimate with caution given the small sample.`)}
    </section><section class="panel"><h2>Model selection</h2>
    <p>Models were ranked by mean training Macro-F1 across ${m.folds.length} stratified folds grouped by household (seed ${m.seed}). Only the winner was evaluated on the final holdout. Training class weights are separate from survey weights.</p>
    ${table(['Candidate','Mean Macro-F1','Fold SD'],best.map(([name,s])=>[escape(name),s.mean.toFixed(4),s.std.toFixed(4)]))}
    <h3>Historical baseline</h3><p>V1 scored ${data.legacy.macro_f1.toFixed(4)} Macro-F1 and ${pct(100*data.legacy.balanced_accuracy,2)} balanced accuracy on a random trip split. Many test households also appeared in training. Both the inputs and split changed, so the scores answer different questions.</p>
    <a class="inline" href="https://github.com/FRANCOIS128/vista-travel-mode-prediction/blob/main/docs/model.md">Read the model report ↗</a></section>`
}

async function render() {
  const hash=location.hash.slice(1)
  if(hash==='main' && page.children.length && !page.querySelector('noscript')) return
  const id=Object.hasOwn(pages,hash)?hash:'overview'
  for(const link of document.querySelectorAll('nav a, .actions .btn')) {
    if (link.hash==='#'+id) link.setAttribute('aria-current','page')
    else link.removeAttribute('aria-current')
  }
  document.title=pages[id]+' · VISTA'
  $('h1').textContent=pages[id]
  $('#kicker').textContent='Victoria, Australia  /  '+data.release.replace(/^(\d{4})_\d{2}(\d{2})$/, '$1–$2')
  const stats=[['complexity',count('Published rows','fct_trip'),'trips'],
    ['home',count('Published rows','dim_household'),'households'],['pin',values('home_region').length,'home regions']]
  $('#stats').innerHTML=stats.map(([key,n,label])=>`<span>${icon(key)}<b>${fmt(n)}</b> ${label}</span>`).join('')
  window.scrollTo(0,0)
  if(id==='predict') {
    const container=document.createElement('div')
    container.textContent='Preparing the model…'
    page.replaceChildren(container)
    try { await (await import('./form.mjs')).mount(container) }
    catch { container.textContent='Could not load the model. Please reload this page.' }
  } else ({overview,complexity,quality,evaluation})[id]()
}

try {
  const response=await fetch('./survey.json')
  if (!response.ok) throw new Error('Survey unavailable')
  data=await response.json()
  await render()
  window.addEventListener('hashchange',render)
} catch (error) {
  console.error(error)
  $('#stats').textContent='Could not load survey results. Please refresh the page.'
}
