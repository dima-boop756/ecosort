import { useEffect, useRef, useState, type ReactNode } from 'react'
import { AlertCircle, ArrowUpRight, Check, CircleHelp, LoaderCircle, Pencil, RefreshCw, X } from 'lucide-react'
import { Link, NavLink } from 'react-router-dom'
import { classIds, readableError, review, type ClassId, type RecordItem } from './api'
import { materials, statusLabel } from './data'

export function Brand() {
  return <Link to="/" className="brand" aria-label="ЭкоСорт — главная">
    <svg width="35" height="35" viewBox="0 0 40 40" fill="none" aria-hidden="true">
      <path d="M33 17a13.5 13.5 0 0 0-24-6l-3 5m0 0 7-1.5M6 16V9m1 14a13.5 13.5 0 0 0 24 6l3-5m0 0-7 1.5m7-1.5v7" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" />
      <path d="M13 26c10 0 13-5 14-13-6 4-13 2-14 13Z" fill="currentColor" />
    </svg>
    <span>ЭкоСорт</span>
  </Link>
}

export function PageTitle({ title, text }: { title: string; text?: string }) {
  return <div className="page-heading"><h1>{title}</h1>{text && <p>{text}</p>}</div>
}

export function ResearchNav() {
  return <nav className="research-nav" aria-label="Разделы исследования">
    <NavLink to="/dataset">Данные</NavLink><NavLink to="/lab">Модели</NavLink><NavLink to="/errors">Ошибки</NavLink>
  </nav>
}

export function LinkButton({ to, children, className = 'button-primary' }: { to: string; children: ReactNode; className?: string }) {
  return <Link to={to} className={`button ${className}`}>{children}<ArrowUpRight size={18} aria-hidden="true" /></Link>
}

export function Waiting({ text = 'Загрузка…' }: { text?: string }) {
  return <div className="waiting" role="status"><LoaderCircle className="spin" size={19} />{text}</div>
}

export function Problem({ message, retry }: { message: string; retry?: () => void }) {
  return <div className="problem" role="alert"><AlertCircle size={20} /><div><p>{message}</p>
    {retry && <button type="button" className="text-button" onClick={retry}><RefreshCw size={15} />Повторить</button>}
  </div></div>
}

export function Note({ children, icon = <CircleHelp size={20} /> }: { children: ReactNode; icon?: ReactNode }) {
  return <div className="note">{icon}<div>{children}</div></div>
}

export function StatusBadge({ item }: { item: RecordItem }) {
  const tone = item.status === 'pending' && item.needs_review ? 'check' : item.status
  return <span className={`status status-${tone}`}><i />{statusLabel(item)}</span>
}

export function MaterialSelect({ value, onChange, empty, label }: {
  value: ClassId | ''; onChange: (value: ClassId | '') => void; empty: string; label: string
}) {
  return <select aria-label={label} value={value} onChange={(event) => onChange(event.target.value as ClassId | '')}>
    <option value="">{empty}</option>
    {classIds.map((item) => <option value={item} key={item}>{materials[item].name}</option>)}
  </select>
}

export function ReviewControls({ item, onUpdate }: { item: RecordItem; onUpdate: (value: RecordItem) => void }) {
  const [editing, setEditing] = useState(false)
  const [selection, setSelection] = useState<ClassId | ''>(item.corrected_class ?? '')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  async function save(status: 'confirmed' | 'corrected') {
    setBusy(true)
    setError('')
    try {
      const updated = await review(item.id, status, selection && status === 'corrected' ? selection : undefined)
      onUpdate(updated)
      setEditing(false)
    } catch (problem) {
      setError(readableError(problem))
    } finally {
      setBusy(false)
    }
  }

  return <div className="review">
    <div className="button-row">
      <button type="button" className="button button-primary" disabled={busy || item.status === 'confirmed'} onClick={() => save('confirmed')}><Check size={18} />Подтвердить</button>
      <button type="button" className="button button-outline" disabled={busy} onClick={() => { setEditing(!editing); setError('') }}><Pencil size={16} />Исправить</button>
    </div>
    {editing && <form className="correction" onSubmit={(event) => { event.preventDefault(); if (selection) void save('corrected') }}>
      <label className="field"><span>Правильная категория</span><MaterialSelect label="Правильная категория" value={selection} onChange={setSelection} empty="Выберите материал" /></label>
      <button className="button button-primary" disabled={busy || !selection}>Сохранить</button>
    </form>}
    {error && <Problem message={error} />}
    {item.corrected_class && <p className="feedback" role="status">Сохранено исправление: <strong>{materials[item.corrected_class].name}</strong></p>}
    {item.status === 'confirmed' && <p className="feedback" role="status">Вы подтвердили прогноз.</p>}
  </div>
}

export function Modal({ children, title, close }: { children: ReactNode; title: string; close: () => void }) {
  const ref = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const dialog = ref.current
    if (dialog && !dialog.open) dialog.showModal()
    return () => { if (dialog?.open) dialog.close() }
  }, [])
  return <dialog ref={ref} aria-labelledby="dialog-title" onCancel={(event) => { event.preventDefault(); close() }}
    onClick={(event) => { if (event.target === event.currentTarget) close() }}>
    <div className="modal-inner"><div className="modal-heading"><h2 id="dialog-title">{title}</h2>
      <button type="button" className="icon-button" aria-label="Закрыть" onClick={close}><X size={22} /></button>
    </div>{children}</div>
  </dialog>
}
