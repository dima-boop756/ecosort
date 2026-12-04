import { useDeferredValue, useState } from 'react'
import { ArrowDownToLine, ArrowRight, ChevronLeft, ChevronRight, History as HistoryIcon, Search, Trash2 } from 'lucide-react'
import { percent, readableError, request, useApi, type ClassId, type HistoryData, type RecordItem } from './api'
import { dateTime, materials } from './data'
import { LinkButton, MaterialSelect, Modal, PageTitle, Problem, ReviewControls, StatusBadge, Waiting } from './ui'

const LIMIT = 18

function Entry({ item, update, close, remove }: {
  item: RecordItem; update: (item: RecordItem) => void; close: () => void; remove: () => void
}) {
  const [confirmDelete, setConfirmDelete] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  async function deleteEntry() {
    setBusy(true)
    setError('')
    try {
      await request<undefined>(`/api/history/${item.id}`, { method: 'DELETE' })
      remove()
    } catch (problem) {
      setError(readableError(problem))
      setBusy(false)
    }
  }

  return <Modal title="Запись распознавания" close={close}>
    <img className="record-image" src={item.image} alt="Фотография из истории" />
    <div className="record-summary">
      <div><span>{dateTime.format(new Date(item.created_at))}</span><h3>{materials[item.predicted].name}</h3></div><StatusBadge item={item} />
    </div>
    <dl className="record-facts">
      <div><dt>Файл</dt><dd>{item.filename}</dd></div><div><dt>Оценка модели</dt><dd>{percent(item.score)}</dd></div>
      <div><dt>Время обработки</dt><dd>{item.processing_ms.toLocaleString('ru-RU')} мс</dd></div>
      <div><dt>Версия модели</dt><dd>{item.model_version}</dd></div>
      {item.corrected_class && <div><dt>Выбранная категория</dt><dd>{materials[item.corrected_class].name}</dd></div>}
    </dl>
    <ReviewControls item={item} onUpdate={update} />
    <div className="delete-controls">
      {confirmDelete ? <><p role="alert">Удалить запись и фотографию из журнала?</p><div className="button-row">
        <button type="button" className="button button-danger" disabled={busy} onClick={() => void deleteEntry()}>Да, удалить</button>
        <button type="button" className="button button-outline" disabled={busy} onClick={() => setConfirmDelete(false)}>Отмена</button>
      </div></> : <button type="button" className="text-button danger-text" onClick={() => setConfirmDelete(true)}><Trash2 size={17} />Удалить запись</button>}
      {error && <Problem message={error} />}
    </div>
  </Modal>
}

export default function HistoryPage() {
  const [query, setQuery] = useState('')
  const [category, setCategory] = useState<ClassId | ''>('')
  const [status, setStatus] = useState('')
  const [offset, setOffset] = useState(0)
  const [selected, setSelected] = useState<RecordItem>()
  const [deleted, setDeleted] = useState(false)
  const search = useDeferredValue(query.trim())
  const filters = new URLSearchParams({ q: search, category, status })
  const current = useApi<HistoryData>(`/api/history?${filters}&limit=${LIMIT}&offset=${offset}`)
  const items = current.data?.items
  const hasFilters = Boolean(query || category || status)

  function clear() {
    setQuery('')
    setCategory('')
    setStatus('')
    setOffset(0)
  }

  return <div className="wrap page">
    <div className="heading-with-action">
      <PageTitle title="История распознаваний" text="Просматривайте прогнозы, подтверждайте их и уточняйте материал." />
      <a href={`/api/history/export?${filters}`} className="button button-outline export"><ArrowDownToLine size={18} />Экспорт CSV</a>
    </div>
    <div className="history-filters">
      <label className="field"><span>Поиск</span><span className="search-field"><Search size={19} /><input
        value={query} maxLength={160} onChange={(event) => { setQuery(event.target.value); setOffset(0) }} placeholder="Имя файла или материал" type="search" /></span></label>
      <label className="field"><span>Категория</span><MaterialSelect label="Категория" value={category} onChange={(value) => { setCategory(value); setOffset(0) }} empty="Все категории" /></label>
      <label className="field"><span>Статус</span><select aria-label="Статус" value={status} onChange={(event) => { setStatus(event.target.value); setOffset(0) }}>
        <option value="">Все статусы</option><option value="needs_review">Нужна проверка</option><option value="pending">Ожидает проверки</option>
        <option value="confirmed">Подтверждено</option><option value="corrected">Исправлено</option>
      </select></label>
    </div>
    {deleted && <p className="feedback" role="status">Запись удалена.</p>}
    {current.loading && <Waiting text="Загружаем журнал…" />}
    {current.error && <Problem message={current.error} retry={current.retry} />}
    {items && (items.length > 0 ? <>
      <div className="table-shell history-table">
        <table aria-label="Журнал распознаваний">
          <thead><tr><th>Фотография</th><th>Материал</th><th className="hide-phone">Дата и время</th><th>Статус</th><th><span className="sr-only">Просмотр</span></th></tr></thead>
          <tbody>{items.map((item) => <tr key={item.id}>
            <td><button type="button" className="thumb-button" aria-label={`Открыть фото ${item.filename}`} onClick={() => setSelected(item)}>
              <img src={item.image} alt="" loading="lazy" /><span title={item.filename}>{item.filename}</span></button></td>
            <td><strong>{materials[item.corrected_class ?? item.predicted].name}</strong>
              <small>{item.corrected_class ? `Прогноз: ${materials[item.predicted].name}` : percent(item.score)}</small>
            </td>
            <td className="hide-phone">{dateTime.format(new Date(item.created_at))}</td><td><StatusBadge item={item} /></td>
            <td><button type="button" className="icon-button" aria-label={`Просмотреть запись ${item.filename}`} onClick={() => setSelected(item)}><ArrowRight size={18} /></button></td>
          </tr>)}</tbody>
        </table>
      </div>
      <div className="pagination"><span>{offset + 1}–{offset + items.length} из {current.data?.total}</span><div className="button-row">
        <button type="button" className="icon-button" aria-label="Предыдущая страница" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - LIMIT))}><ChevronLeft size={21} /></button>
        <button type="button" className="icon-button" aria-label="Следующая страница" disabled={offset + LIMIT >= (current.data?.total ?? 0)} onClick={() => setOffset(offset + LIMIT)}><ChevronRight size={21} /></button>
      </div></div>
    </> : <div className="empty-state"><HistoryIcon size={31} strokeWidth={1.4} />
      <h2>{hasFilters ? 'По этому запросу ничего не найдено' : 'Журнал пока пуст'}</h2>
      <p>{hasFilters ? 'Измените поиск или выберите другой фильтр.' : 'Первый прогноз появится здесь после анализа фотографии.'}</p>
      {hasFilters ? <button type="button" className="button button-outline" onClick={clear}>Сбросить фильтры</button> : <LinkButton to="/recognize">Распознать отходы</LinkButton>}
    </div>)}
    {selected && <Entry key={selected.id} item={selected} close={() => setSelected(undefined)}
      update={(item) => { setSelected(item); current.retry() }}
      remove={() => { setSelected(undefined); setDeleted(true); if (offset > 0 && items?.length === 1) setOffset(offset - LIMIT); else current.retry() }} />}
  </div>
}
