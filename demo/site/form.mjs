import { loadModel } from './predict.mjs'

const colors = {
  Car:'#2864dc', Walking:'#008a79', 'Public Transport':'#ee9416', Cycling:'#8354ce'
}

const school = {
  hhsize:3, totalvehs:2, hhinc_group:'$2,000-$2,499 ($104,000-$129,999)',
  dwelltype:'Separate House', owndwell:'Being Purchased', sex:'Female',
  agegroup:'35->39', relationship:'Self', carlicence:'Full Licence', anywork:'Yes',
  origpurp1:'At Home', destpurp1:'Pick-up or Drop-off Someone',
  time_period:'MorningPeak', day_type:'Weekday'
}
const commute = {
  ...school, hhsize:1, totalvehs:0, hhinc_group:'$1,250-$1,499 ($65,000-$77,999)',
  dwelltype:'Unit, Flat or Apartment', owndwell:'Being Rented', agegroup:'30->34',
  carlicence:'No Car Licence', destpurp1:'Work Related'
}
const examples = {
  'Morning drop-off':school,
  'Work commute':commute,
  'Weekend outing':{...commute, time_period:'OffPeak', day_type:'Weekend', destpurp1:'Recreational'}
}
const groups = [
  ['Trip', {day_type:'Travel day', time_period:'Departure period', origpurp1:'Origin purpose',
    destpurp1:'Destination purpose'}],
  ['Traveller', {agegroup:'Age group', sex:'Sex', carlicence:'Car licence', anywork:'Employed',
    relationship:'Relationship to household reference person'}],
  ['Household', {hhsize:'Household members', totalvehs:'Vehicles', dwelltype:'Dwelling type',
    owndwell:'Tenure', hhinc_group:'Household income in AUD · weekly (annual)'}]
]
const periods = {
  MorningPeak:'Morning peak · 06:00–09:59', EveningPeak:'Evening peak · 16:00–19:59',
  OffPeak:'Off-peak · all other hours'
}

const template = `
  <style>
    .trip-demo .examples { display:flex; flex-wrap:wrap; align-items:center; gap:10px; margin:0 0 20px }
    .trip-demo .examples strong { margin-right:4px }
    .trip-demo .examples .btn { min-height:40px; font-size:14px }
    .trip-demo .examples [aria-pressed=true] { color:var(--blue); border-color:var(--blue); background:#eef5ff }
    .trip-demo .examples .reset { margin-left:auto }
    .trip-demo .layout { display:grid; grid-template-columns:minmax(0,1.55fr) minmax(320px,1fr); gap:22px; align-items:start }
    .trip-demo .layout .panel { margin:0; min-width:0 }
    .trip-demo .settings { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:16px; margin-top:16px }
    .trip-demo label { min-width:0 }
    .trip-demo .settings label:last-child:nth-child(odd) { grid-column:1/-1 }
    .trip-demo select { text-overflow:ellipsis; min-width:0; font-size:15px }
    .trip-demo form section + section { margin-top:24px; padding-top:24px; border-top:1px solid var(--line) }
    .trip-demo .prediction { position:sticky; top:96px }
    .trip-demo .prediction h2 { font-size:15px; color:var(--muted); font-weight:600; margin:0 }
    .trip-demo .winner { display:block; font-size:clamp(26px,3vw,36px); letter-spacing:-.04em; line-height:1.2; margin:8px 0 24px }
    .trip-demo .score { display:flex; justify-content:space-between; align-items:center; margin:18px 0 8px; font-variant-numeric:tabular-nums }
    .trip-demo .track { height:10px; border-radius:10px; background:#eef2f8; overflow:hidden }
    .trip-demo .track span { height:100%; display:block; border-radius:inherit }
    .trip-demo .prediction p { font-size:14px; line-height:1.55; margin:14px 0 0 }
    .trip-demo .prediction .scale { margin-top:24px; padding-top:18px; border-top:1px solid var(--line) }
    .trip-demo .prediction a { color:var(--blue); text-decoration:underline; text-underline-offset:3px }
    .trip-demo .mobile-result { display:none }
    @media (max-width:800px) {
      .trip-demo .layout { grid-template-columns:minmax(0,1fr) }
      .trip-demo .prediction { position:static; scroll-margin-top:96px }
      .trip-demo .mobile-result { display:flex; position:sticky; bottom:10px; width:100%; justify-content:space-between;
        background:var(--ink); color:white; padding:13px 15px; margin-top:12px; border-radius:12px; font-size:14px;
        border:none; cursor:pointer; box-shadow:0 4px 14px #17305922 }
      .trip-demo .examples .reset { margin-left:0 }
      .trip-demo .examples strong { flex-basis:100% }
      .trip-demo select { font-size:16px }
    }
    @media (max-width:560px) { .trip-demo .settings { grid-template-columns:minmax(0,1fr) } }
  </style>
  <div class="examples" role="group" aria-label="Example trips"><strong>Try an example</strong></div>
  <div class="layout">
    <form class="panel" aria-label="Trip settings" autocomplete="off"></form>
    <aside class="panel prediction" aria-label="Live prediction" tabindex="-1">
      <h2>Predicted mode</h2>
      <strong class="winner" role="status" aria-atomic="true"></strong>
      <div class="scores"></div>
      <p class="scale muted">These four scores come from XGBoost. They are uncalibrated and can overstate how likely a mode is. <a href="#evaluation">See model evaluation</a></p>
      <p class="muted">Change any field to update the prediction. Your inputs stay in this browser.</p>
    </aside>
  </div>
  <button class="mobile-result" type="button"><strong></strong><span>Scores ↓</span></button>`

function add(parent, tag, text, className) {
  const element = document.createElement(tag)
  if (text) element.textContent = text
  if (className) element.className = className
  parent.append(element)
  return element
}

function render(root, {schema, predict}) {
  root.innerHTML = template
  const form = root.querySelector('form')
  const examplesRow = root.querySelector('.examples')
  const winner = root.querySelector('.winner')
  const bars = root.querySelector('.scores')
  const mobile = root.querySelector('.mobile-result')
  const aside = root.querySelector('aside')
  mobile.onclick = () => { aside.focus(); aside.scrollIntoView({block:'start'}) }

  for (const [title, fields] of groups) {
    const section = add(form, 'section')
    add(section, 'h2', title)
    const grid = add(section, 'div', '', 'settings')
    for (const [name, label] of Object.entries(fields)) {
      const select = add(add(grid, 'label', label), 'select')
      select.name = name
      const range = schema.numeric[name]
      const options = range
        ? Array.from({length:range.max - range.min + 1}, (_,i) => String(range.min + i))
        : [...schema.categorical[name]]
      if (name === 'agegroup' || name === 'hhinc_group') {
        const lower = value => parseInt(value.replace(/[$,]/g, ''), 10)
        options.sort((a,b) => lower(a) - lower(b))
      }
      for (const value of options) {
        const text = name === 'time_period' ? periods[value] : value.replace('->','–')
        select.add(new Option(text || value, value))
      }
    }
  }

  function refresh() {
    const values = Object.fromEntries(new FormData(form))
    for (const [title, example] of Object.entries(examples)) {
      const active = Object.entries(example).every(([key,val]) => values[key] === String(val))
      buttons.get(title).setAttribute('aria-pressed', active)
    }
    const scores = Object.entries(predict(values)).sort((a,b) => b[1] - a[1])
    const percent = score => (100 * score).toFixed(1) + '%'
    winner.textContent = scores[0][0]
    mobile.firstElementChild.textContent = scores[0][0] + ' · ' + percent(scores[0][1])
    bars.replaceChildren()
    for (const [mode, score] of scores) {
      const row = add(bars, 'div', '', 'score')
      add(row, 'span', mode)
      add(row, 'strong', percent(score))
      const fill = add(add(bars, 'div', '', 'track'), 'span')
      fill.style.backgroundColor = colors[mode]
      fill.style.width = percent(score)
    }
  }

  function apply(example) {
    for (const [name,value] of Object.entries(example)) {
      const select = form.elements.namedItem(name)
      select.value = String(value)
      if (select.selectedIndex === -1) select.selectedIndex = 0
    }
    refresh()
  }

  const buttons = new Map()
  for (const [name, example] of Object.entries(examples)) {
    const button = add(examplesRow, 'button', name, 'btn')
    button.type = 'button'
    button.onclick = () => apply(example)
    buttons.set(name, button)
  }
  const reset = add(examplesRow, 'button', 'Reset', 'btn reset')
  reset.type = 'button'
  reset.onclick = () => apply(school)
  form.onchange = refresh
  form.onsubmit = event => event.preventDefault()
  apply(school)
}

export async function mount(container) {
  const root = document.createElement('div')
  root.className = 'trip-demo'
  container.replaceChildren(root)
  const loading = add(root, 'p', 'Loading the travel model…', 'muted')
  loading.setAttribute('role', 'status')
  try {
    render(root, await loadModel())
  } catch {
    root.replaceChildren()
    add(root, 'p', 'The travel model could not be loaded.').setAttribute('role', 'alert')
    add(root, 'button', 'Try again', 'btn').onclick = () => mount(container)
  }
}
