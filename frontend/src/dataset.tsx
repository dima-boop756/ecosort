import { useState } from 'react'
import { ArrowUpRight, Fingerprint, Layers3, ShieldCheck } from 'lucide-react'
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { classIds, number, percent, useApi, type ClassId, type Dataset, type Split } from './api'
import { materials } from './data'
import { Note, PageTitle, Problem, ResearchNav, Waiting } from './ui'

const splitNames: Record<Split, string> = { train: 'Обучение', validation: 'Валидация', test: 'Тест' }
const splits: Split[] = ['train', 'validation', 'test']

function DatasetContent({ data }: { data: Dataset }) {
  const [filter, setFilter] = useState<ClassId | 'all'>('all')
  const chart = data.classes.map((item) => ({ ...item, name: materials[item.id].short }))

  return <>
    <div className="research-intro">
      <dl className="inline-stats">
        <div><dt>Исходных снимков</dt><dd>{number.format(data.original)}</dd></div>
        <div><dt>После очистки</dt><dd>{number.format(data.retained)}</dd></div>
        <div><dt>Категорий</dt><dd>{data.classes.length}</dd></div>
      </dl>
      <a className="arrow-link" href={data.source} target="_blank" rel="noreferrer">Источник TrashNet · MIT <ArrowUpRight size={17} /></a>
    </div>

    <section className="analysis-row">
      <div className="sheet chart-sheet"><h2>Распределение классов</h2><p>Количество фотографий в исходном наборе</p>
        <div className="chart" role="img" aria-label="График количества фотографий по шести категориям">
          <ResponsiveContainer width="100%" height={312} initialDimension={{ width: 540, height: 312 }}>
            <BarChart data={chart} layout="vertical" margin={{ top: 4, right: 12, bottom: 4, left: 0 }}>
              <CartesianGrid horizontal={false} stroke="#dbe0d0" strokeDasharray="4 5" />
              <XAxis type="number" tickLine={false} axisLine={false} tick={{ fill: '#4f6053', fontSize: 12 }} />
              <YAxis type="category" width={72} dataKey="name" tickLine={false} axisLine={false} tick={{ fill: '#2a4135', fontSize: 12 }} />
              <Tooltip cursor={{ fill: '#edf0e3' }} formatter={(value) => [String(value), 'Снимков']} />
              <Bar dataKey="original" radius={[0, 5, 5, 0]} barSize={25} animationDuration={430}>
                {chart.map((item) => <Cell key={item.id} fill={materials[item.id].color} />)}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
      <aside className="sheet audit-panel"><h2>Проверка набора</h2>
        <dl className="audit-list">
          <div><dt>Дисбаланс между самым частым и редким классом</dt><dd>×{data.class_ratio.toLocaleString('ru-RU', { maximumFractionDigits: 2 })}</dd></div>
          <div><dt>Повреждённые файлы</dt><dd>{data.corrupt}</dd></div>
          <div><dt>Группы точных копий · SHA-256</dt><dd>{data.duplicates.exact_sets}</dd></div>
          <div><dt>Исключено снимков из-за конфликтующих меток</dt><dd>{data.duplicates.conflicting_removed}</dd></div>
          <div><dt>Пары похожих снимков · pHash ≤ {data.duplicates.phash_distance}</dt><dd>{data.duplicates.near_pairs}</dd></div>
          <div><dt>Пары с разными метками среди похожих</dt><dd>{data.duplicates.cross_label_pairs}</dd></div>
        </dl>
      </aside>
    </section>

    <section className="research-section">
      <div className="section-heading"><h2>Разбиение без пересечений</h2></div>
      <div className="split-display">
        {splits.map((split) => <div key={split}><span>{splitNames[split]} <small>{split}</small></span>
          <strong>{number.format(data.splits[split])}</strong><p>{percent(data.splits[split] / data.retained)} фото · {number.format(data.split_group_counts[split])} групп</p>
        </div>)}
      </div>
      <div className="table-shell split-table"><table><caption className="sr-only">Число снимков по классам и выборкам</caption>
        <thead><tr><th>Класс</th><th>Исходно</th><th>Train</th><th>Validation</th><th>Test</th></tr></thead>
        <tbody>{data.classes.map((item) => <tr key={item.id}><th scope="row">{materials[item.id].short}</th>
          <td>{item.original}</td><td>{item.train}</td><td>{item.validation}</td><td>{item.test}</td>
        </tr>)}</tbody>
      </table></div>
      <div className="audit-notes">
        <Note icon={<Fingerprint size={21} />}><strong>Как формируются группы</strong><p>SHA-256 находит побайтовые копии. pHash сравнивает низкочастотный рисунок снимков. Связанные кадры объединяются в группы. У TrashNet нет полной разметки физических объектов, поэтому часть повторных съёмок может остаться незамеченной.</p></Note>
        <Note icon={<ShieldCheck size={21} />}><strong>Что защищает итоговую оценку</strong><p>Пересечений групп: {data.group_overlap}. Масштабирование обучалось на train, параметры и порог выбирались на validation. Test использован после фиксации выбора. Seed — {data.seed}.</p></Note>
      </div>
    </section>

    <section className="research-section">
      <div className="section-heading"><h2>Галерея TrashNet</h2>
        <label className="field inline-field"><span>Категория</span>
          <select aria-label="Категория" value={filter} onChange={(event) => setFilter(event.target.value as ClassId | 'all')}>
            <option value="all">Все материалы</option>
            {classIds.map((key) => <option value={key} key={key}>{materials[key].name}</option>)}
          </select>
        </label>
      </div>
      <p className="section-lede"><Layers3 size={17} /> Примеры исходных снимков из обучающей выборки.</p>
      <div className="data-gallery">{data.gallery.filter((item) => filter === 'all' || item.class_id === filter).map((item) => (
        <figure key={item.path}><img src={item.image} alt={materials[item.class_id].name} loading="lazy" />
          <figcaption>{materials[item.class_id].name}<small>{item.path.split('/').at(-1)}</small></figcaption></figure>
      ))}</div>
    </section>
  </>
}

export default function DatasetPage() {
  const data = useApi<Dataset>('/api/dataset')
  return <div className="wrap page research">
    <PageTitle title="Исследование данных" text="Из чего состоит TrashNet, какие снимки исключены и как сформированы выборки." />
    <ResearchNav />
    {data.loading && <Waiting />}
    {data.error && <Problem message={data.error} retry={data.retry} />}
    {data.data && <DatasetContent data={data.data} />}
  </div>
}
