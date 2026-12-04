import { useState } from 'react'
import { ArrowRight, Layers2, ScanLine } from 'lucide-react'
import { percent, useApi, type Errors, type FailedPrediction } from './api'
import { materials } from './data'
import { Note, PageTitle, Problem, ResearchNav, Waiting } from './ui'

const filters = [
  ['all', 'Все ошибки'], ['paper', 'Бумага и картон'], ['glass', 'Стекло и пластик'],
] as const
type Filter = typeof filters[number][0]

function findPair(item: FailedPrediction, group: Filter) {
  if (group === 'all') return true
  const first = group
  const second = group === 'paper' ? 'cardboard' : 'plastic'
  return (item.actual === first && item.predicted === second) || (item.actual === second && item.predicted === first)
}

function Robustness({ data }: { data: Errors['robustness'] }) {
  const [kind, setKind] = useState<'background' | 'multiple'>('background')
  const [index, setIndex] = useState(0)
  const summary = data.summary
  const cases = data.examples.filter((item) => item.kind === kind)
  const example = cases[index]!

  return <section className="research-section robustness">
    <div className="section-heading"><h2>Устойчивость к условиям съёмки</h2></div>
    <p className="section-lede">Отдельный эксперимент на преобразованных копиях кадров из test.</p>
    <div className="robust-summary">
      <article><ScanLine size={22} /><h3>Замена фона</h3>
        <span>Верные прогнозы</span><strong>{summary.background_original_correct}/{summary.background_count} <ArrowRight size={22} /> {summary.background_changed_correct}/{summary.background_count}</strong>
        <p>Прогноз сменился в {summary.background_changed_predictions} из {summary.background_count} случаев.</p>
      </article>
      <article><Layers2 size={22} /><h3>Два материала в кадре</h3>
        <span>Совпадение с одним из классов</span><strong>{summary.multiple_hits}/{summary.multiple_count}</strong>
        <p>В каждом монтаже присутствуют два разных материала. Модель возвращает один класс.</p>
      </article>
    </div>
    <div className="robust-controls">
      <div className="segmented" aria-label="Вид преобразования">
        <button type="button" aria-pressed={kind === 'background'} onClick={() => { setKind('background'); setIndex(0) }}>Другой фон</button>
        <button type="button" aria-pressed={kind === 'multiple'} onClick={() => { setKind('multiple'); setIndex(0) }}>Два предмета</button>
      </div>
      <label className="field inline-field"><span>Пример</span><select aria-label="Пример" value={index} onChange={(event) => setIndex(Number(event.target.value))}>
        {cases.map((item, i) => <option value={i} key={item.image}>{i + 1} · {item.classes.map((key) => materials[key].short).join(' и ')}</option>)}
      </select></label>
    </div>
    <div className={`robust-pair ${kind === 'multiple' ? 'three-up' : ''}`}>
      {example.sources.map((source, i) => <figure key={source}>
        <img src={source} alt={`Исходный снимок · ${materials[example.classes[i]].name}`} loading="lazy" />
        <figcaption><span>{kind === 'multiple' ? `Исходный снимок ${i + 1}` : 'Исходный снимок'}</span>
          <strong>{materials[example.before[i]].name} · {percent(example.before_scores[i])}</strong>
          <small>{example.paths[i]}</small>
        </figcaption>
      </figure>)}
      <figure key={example.image}><img src={example.image} alt={kind === 'background' ? 'Фотография после замены части фона' : 'Монтаж двух реальных фотографий'} loading="lazy" />
        <figcaption><span>{kind === 'background' ? 'Изменённый фон' : 'Монтаж двух фотографий'}</span>
          <strong>{materials[example.prediction].name} · {percent(example.score)}</strong>
          <small>{example.mask_area !== null
            ? `Маска изменения · ${percent(example.mask_area)} кадра`
            : example.hit ? 'Ответ входит в список присутствующих классов' : 'Ответ вне списка присутствующих классов'}</small>
        </figcaption>
      </figure>
    </div>
    <p className="fine-print">Истинные классы в примере — {example.classes.map((key) => materials[key].name).join(', ')}. Под изображениями указаны прогнозы и оценки модели.</p>
    <Note><strong>Как изменялись снимки</strong><p>При замене фона заливка применяется к участкам около краёв, близким по цвету к фону. Маска приближённая. Для двух предметов реальные снимки помещаются рядом на общем полотне. Результаты вынесены отдельно от основных метрик и получены после фиксации модели.</p></Note>
  </section>
}

function ErrorContent({ data }: { data: Errors }) {
  const [filter, setFilter] = useState<Filter>('all')
  const items = data.errors.filter((item) => findPair(item, filter))
  return <>
    <section className="research-section error-section">
      <div className="section-heading"><h2>Ошибочные прогнозы</h2><span>{items.length} из {data.errors.length} примеров</span></div>
      <div className="segmented error-tabs" aria-label="Пары материалов">
        {filters.map(([key, label]) => <button key={key} type="button" aria-pressed={filter === key} onClick={() => setFilter(key)}>{label}</button>)}
      </div>
      <div className="error-gallery">{items.map((item) => <article key={item.path} className="error-card">
        <figure><img src={item.image} alt={`Реальный снимок · ${materials[item.actual].name}`} loading="lazy" /></figure>
        <div className="error-copy">
          <p className="error-meta"><span>{item.split === 'test' ? 'Test' : 'Validation'} · {item.path.split('/').at(-1)}</span><strong>{percent(item.score)}</strong></p>
          <h3><span>{materials[item.actual].name}</span><ArrowRight size={17} /><span>{materials[item.predicted].name}</span></h3>
          <p className="fine-print">Истинный класс → прогноз</p>
          <p>{item.reason}</p>
        </div>
      </article>)}</div>
      {items.length === 0 && <p className="empty-state">В галерее нет ошибок для этой пары.</p>}
    </section>
    <Robustness data={data.robustness} />
  </>
}

export default function ErrorsPage() {
  const data = useApi<Errors>('/api/errors')
  return <div className="wrap page research">
    <PageTitle title="Анализ ошибок" text="Реальные ошибки модели и отдельная проверка того, как прогноз меняется с фоном и композицией кадра." />
    <ResearchNav />
    {data.loading && <Waiting />}
    {data.error && <Problem message={data.error} retry={data.retry} />}
    {data.data && <ErrorContent data={data.data} />}
  </div>
}
