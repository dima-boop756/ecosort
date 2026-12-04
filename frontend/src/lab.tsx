import { useState } from 'react'
import { Check, SlidersHorizontal } from 'lucide-react'
import { Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { number, percent, useApi, type Experiment, type ExperimentData, type Metrics, type ModelId, type ModelStat } from './api'
import { materials, modelNames } from './data'
import { Note, PageTitle, Problem, ResearchNav, Waiting } from './ui'

const descriptions: Record<ModelId, string> = {
  dummy: 'Всегда выбирает самый частый класс в обучающих данных. Это исходный уровень для сравнения.',
  knn: 'Ищет ближайшие снимки по признакам и отдаёт голоса их классам.',
  svm: 'Строит границы между классами в пространстве признаков. Ядро RBF позволяет делать эти границы нелинейными.',
}
const stageNames: Record<Experiment['stage'], string> = {
  baseline: 'База', features: 'Признаки', parameters: 'Параметры', weights: 'Веса классов',
}
const featureNames: Record<string, string> = { color: 'HSV и статистики', texture: 'LBP', shape: 'HOG' }
const featureList = (values: string[]) => values.map((value) => featureNames[value]).join(' + ') || '—'
const params = (value: Experiment['params']) => Object.entries(value).map(([key, item]) => `${key}=${item ?? 'None'}`).join(', ')
const axisTick = { fill: '#4f6053', fontSize: 12 }

function MetricChart({ metrics }: { metrics: Metrics }) {
  const [split, setSplit] = useState<'validation' | 'test'>('test')
  return <section className="sheet chart-sheet">
    <div className="section-heading compact"><h2>Сравнение моделей</h2>
      <div className="segmented" aria-label="Выборка">
        <button type="button" aria-pressed={split === 'validation'} onClick={() => setSplit('validation')}>Validation</button>
        <button type="button" aria-pressed={split === 'test'} onClick={() => setSplit('test')}>Test</button>
      </div>
    </div>
    <p>{split === 'test' ? `Итоговый тест · ${metrics.test_size} снимков` : `Подбор моделей · ${metrics.validation_size} снимка`}</p>
    <div className="chart" role="img" aria-label="Сравнительный график Accuracy и Macro-F1">
      <ResponsiveContainer width="100%" height={310} initialDimension={{ width: 560, height: 310 }}>
        <BarChart data={metrics.models.map(item => ({ name: item.name, ...item[split] }))} margin={{ left: -9, right: 4, top: 13 }}>
          <CartesianGrid vertical={false} stroke="#dce0d3" strokeDasharray="5 5" />
          <XAxis dataKey="name" tickLine={false} axisLine={false} tick={axisTick} />
          <YAxis domain={[0, 1]} tickFormatter={(value: number) => percent(value, 0)} tickLine={false} axisLine={false} tick={axisTick} />
          <Tooltip formatter={(value) => value == null ? '—' : percent(Number(value), 2)} cursor={{ fill: '#edf0e3' }} />
          <Legend iconSize={9} />
          <Bar dataKey="accuracy" name="Accuracy" fill="#315642" maxBarSize={42} radius={[4, 4, 0, 0]} animationDuration={440} />
          <Bar dataKey="macro_f1" name="Macro-F1" fill="#a7bc68" maxBarSize={42} radius={[4, 4, 0, 0]} animationDuration={440} />
        </BarChart>
      </ResponsiveContainer>
    </div>
    <div className="metric-labels">{metrics.models.map((item) => <div key={item.id}>
      <span>{item.name}</span><strong>{percent(item[split].accuracy, 2)} / {percent(item[split].macro_f1, 2)}</strong>
    </div>)}</div>
  </section>
}

function Matrix({ metrics, model }: { metrics: Metrics; model: ModelStat }) {
  const [selected, setSelected] = useState<[number, number]>([0, 0])
  const [normalized, setNormalized] = useState(false)
  const largest = Math.max(1, ...model.matrix.flat())
  const rowTotals = model.matrix.map((items) => items.reduce((total, item) => total + item, 0))
  const [row, col] = selected
  const actual = materials[metrics.classes[row]].name
  const predicted = materials[metrics.classes[col]].name
  const selectedCount = model.matrix[row][col]
  return <section className="sheet matrix-sheet">
    <div className="section-heading compact"><h2>Матрица ошибок</h2>
      <div className="segmented" aria-label="Значения матрицы"><button type="button" aria-pressed={!normalized} onClick={() => setNormalized(false)}>Снимки</button>
        <button type="button" aria-pressed={normalized} onClick={() => setNormalized(true)}>Доля</button></div>
    </div>
    <p>Строки — истинные классы. Столбцы — прогноз.</p>
    <table className="matrix"><caption className="sr-only">Матрица ошибок · {model.name} · test</caption>
      <thead><tr><td />{metrics.classes.map((item) => <th scope="col" key={item} title={materials[item].name}>{materials[item].short}</th>)}</tr></thead>
      <tbody>{model.matrix.map((items, i) => <tr key={metrics.classes[i]}>
        <th scope="row">{materials[metrics.classes[i]].short}</th>
        {items.map((count, j) => {
          const fraction = rowTotals[i] ? count / rowTotals[i] : 0
          const intensity = normalized ? fraction : count / largest
          const text = normalized ? percent(fraction, 0) : count
          const label = `${materials[metrics.classes[i]].name} → ${materials[metrics.classes[j]].name}: ${count}`
          return <td key={metrics.classes[j]}><button type="button" aria-pressed={row === i && col === j}
            aria-label={label} title={label} style={{ background: `rgba(44, 103, 63, ${0.06 + intensity * 0.87})`, color: intensity > 0.63 ? '#fff' : '#203b29' }}
            onClick={() => setSelected([i, j])}>{text}</button></td>
        })}
      </tr>)}</tbody>
    </table>
    <div className="matrix-selection" aria-live="polite"><strong>{actual} → {predicted}</strong>
      <span>{selectedCount} из {rowTotals[row]} · {rowTotals[row] ? percent(selectedCount / rowTotals[row]) : '0%'}</span>
    </div>
  </section>
}

function ThresholdChart({ metrics }: { metrics: Metrics }) {
  const { threshold, threshold_curve } = metrics
  return <section className="research-section">
    <div className="section-heading"><h2>Порог ручной проверки</h2></div>
    <div className="analysis-row threshold-row">
      <div className="sheet chart-sheet"><h3>Доля автоматических ответов и их Accuracy</h3><p>Кривая по validation. Accuracy считается по принятым прогнозам.</p>
        <div className="chart" role="img" aria-label="Связь порога, покрытия и Accuracy принятых прогнозов">
          <ResponsiveContainer width="100%" height={271} initialDimension={{ width: 530, height: 271 }}>
            <LineChart data={threshold_curve} margin={{ left: -8, right: 10, top: 18 }}>
              <CartesianGrid vertical={false} stroke="#dce0d3" strokeDasharray="4 5" />
              <XAxis dataKey="threshold" type="number" domain={[0, 1]} tickFormatter={(value: number) => percent(value, 0)} tick={axisTick} axisLine={false} tickLine={false} />
              <YAxis domain={[0, 1]} tickFormatter={(value: number) => percent(value, 0)} tick={axisTick} axisLine={false} tickLine={false} />
              <Tooltip formatter={(value) => value == null ? '—' : percent(Number(value), 2)} labelFormatter={(value) => `Порог: ${percent(Number(value), 0)}`} />
              <Legend iconSize={9} />
              <ReferenceLine x={threshold.threshold} stroke="#806541" strokeDasharray="4 4" />
              <Line dataKey="coverage" name="Доля принятых" stroke="#6f8644" strokeWidth={2.5} dot={false} animationDuration={430} />
              <Line dataKey="accuracy" name="Accuracy принятых" stroke="#2a5843" strokeWidth={2.5} dot={false} animationDuration={430} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>
      <aside className="sheet selected-threshold"><SlidersHorizontal size={26} /><span>Выбранный порог</span><strong>{percent(threshold.threshold, 0)}</strong>
        <div><span>Доля принятых</span><b>{percent(threshold.coverage)}</b></div>
        <div><span>Accuracy принятых</span><b>{threshold.accuracy === null ? '—' : percent(threshold.accuracy)}</b></div>
        <p>Из порогов с покрытием от 50% выбран тот, где Accuracy принятых прогнозов максимальна. При равенстве предпочтение получило большее покрытие.</p>
      </aside>
    </div>
    <Note><p>Оценка SVM получается из расстояний и голосов между классами, приведённых к общей шкале. Оценки модели не калиброваны и не выражают вероятность правильного ответа.</p></Note>
  </section>
}

function ExperimentTable({ data, metrics }: { data: ExperimentData; metrics: Metrics }) {
  const [stage, setStage] = useState<Experiment['stage'] | 'all'>('all')
  const rows = data.runs.filter((item) => stage === 'all' || item.stage === stage)
  return <section className="research-section">
    <div className="section-heading"><h2>Журнал экспериментов</h2>
      <label className="field inline-field"><span>Группа</span>
        <select aria-label="Группа" value={stage} onChange={(event) => setStage(event.target.value as Experiment['stage'] | 'all')}>
          <option value="all">Все эксперименты</option>
          {Object.entries(stageNames).map(([id, name]) => <option key={id} value={id}>{name}</option>)}
        </select>
      </label>
    </div>
    <p className="section-lede">Оценки на validation · {data.runs.length} запуска. Комбинации включают цветовые гистограммы и статистики, текстуру LBP и контуры HOG.</p>
    <div className="weights-comparison">
      {metrics.weights_comparison.map((item) => <div key={item.id}>
        <span>SVM · class_weight={item.params.class_weight ?? 'None'}</span>
        <strong>{percent(item.macro_f1, 2)}</strong><small>Macro-F1 · параметры и признаки совпадают</small>
      </div>)}
    </div>
    <div className="table-shell experiments-table"><table><caption className="sr-only">Параметры и метрики экспериментов на validation</caption>
      <thead><tr><th>Опыт</th><th>Модель</th><th>Признаки</th><th>Параметры</th><th>Accuracy</th><th>Macro-F1</th></tr></thead>
      <tbody>{rows.map((item) => <tr key={item.id}>
        <th scope="row"><span>{item.id}</span><small>{stageNames[item.stage]}</small></th><td>{modelNames[item.model]}</td>
        <td>{featureList(item.features)}</td><td className="parameter-text">{params(item.params)}</td>
        <td>{percent(item.accuracy, 2)}</td><td><strong>{percent(item.macro_f1, 2)}</strong></td>
      </tr>)}</tbody>
    </table></div>
  </section>
}

function Results({ metrics, experiments }: { metrics: Metrics; experiments?: ExperimentData }) {
  const [current, setCurrent] = useState(metrics.selected)
  const selected = metrics.models.find((item) => item.id === metrics.selected)!
  const model = metrics.models.find((item) => item.id === current)!
  return <>
    <div className="model-strip">{metrics.models.map((item) => <article key={item.id} className={`model-summary ${item.id === metrics.selected ? 'chosen-model' : ''}`}>
      <div><h2>{item.name}</h2>{item.id === metrics.selected && <span><Check size={15} /> В приложении</span>}</div>
      <p>{descriptions[item.id]}</p><small>Macro-F1 на validation</small><strong>{percent(item.validation.macro_f1, 2)}</strong>
    </article>)}</div>
    <p className="selection-note"><strong>{selected.name} выбран по Macro-F1 на validation.</strong> {featureList(selected.features)} · {params(selected.params)}.</p>
    <div className="analysis-row lab-top"><MetricChart metrics={metrics} />
      <section className="sheet per-class"><h2>Метрики по классам</h2>
        <label className="field inline-field"><span>Модель на test</span><select aria-label="Модель на test" value={current} onChange={(event) => setCurrent(event.target.value as ModelId)}>
          {metrics.models.map((item) => <option value={item.id} key={item.id}>{item.name}</option>)}
        </select></label>
        <table><thead><tr><th>Класс</th><th>Precision</th><th>Recall</th></tr></thead>
          <tbody>{model.classes.map((item) => <tr key={item.class_id}><th scope="row">{materials[item.class_id].short}</th>
            <td>{percent(item.precision)}</td><td>{percent(item.recall)}</td></tr>)}</tbody>
        </table>
      </section>
    </div>
    <div className="analysis-row matrix-row"><Matrix key={model.id} model={model} metrics={metrics} />
      <aside className="sheet matrix-aside"><h3>Как читать результаты</h3>
        <p><strong>Accuracy</strong> — доля верных ответов среди всех снимков.</p>
        <p><strong>Precision</strong> — сколько ответов данного класса оказались верными.</p>
        <p><strong>Recall</strong> — какую долю снимков данного класса модель нашла.</p>
        <p><strong>Macro-F1</strong> усредняет F1 по классам с одинаковым весом. Ошибки редкого класса заметны рядом с массовыми категориями.</p>
        <p>На диагонали матрицы — верные ответы. Нажмите на любую ячейку, чтобы прочитать её пару и размер.</p>
      </aside>
    </div>
    <ThresholdChart metrics={metrics} />
    {experiments && <ExperimentTable data={experiments} metrics={metrics} />}
    <p className="fine-print">Версия модели {metrics.model_version} · seed {number.format(metrics.seed)}</p>
  </>
}

export default function LabPage() {
  const metrics = useApi<Metrics>('/api/metrics')
  const experiments = useApi<ExperimentData>('/api/experiments')
  return <div className="wrap page research">
    <PageTitle title="ML-лаборатория" text="Сравните модели, параметры и классы на одном разбиении TrashNet." />
    <ResearchNav />
    {metrics.loading && <Waiting />}
    {metrics.error && <Problem message={metrics.error} retry={metrics.retry} />}
    {experiments.error && <Problem message={experiments.error} retry={experiments.retry} />}
    {metrics.data && <Results metrics={metrics.data} experiments={experiments.data} />}
  </div>
}
