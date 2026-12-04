import { useEffect, useRef, useState, type DragEvent } from 'react'
import { Camera, CloudUpload, Focus, FolderOpen, ImagePlus, ScanLine, Timer, Trash2 } from 'lucide-react'
import { motion } from 'motion/react'
import { Link } from 'react-router-dom'
import { percent, readableError, request, useApi, type Dataset, type DatasetSample, type RecordItem } from './api'
import { materials } from './data'
import { Note, PageTitle, Problem, ReviewControls, StatusBadge, Waiting } from './ui'

const MAX_UPLOAD = 10 * 1024 * 1024

export default function RecognizePage() {
  const input = useRef<HTMLInputElement>(null)
  const camera = useRef<HTMLInputElement>(null)
  const dragDepth = useRef(0)
  const [dragging, setDragging] = useState(false)
  const [file, setFile] = useState<File>()
  const [preview, setPreview] = useState<{ file: File; source: string }>()
  const [previewError, setPreviewError] = useState(false)
  const [busy, setBusy] = useState(false)
  const [sampleBusy, setSampleBusy] = useState(false)
  const [result, setResult] = useState<RecordItem>()
  const [error, setError] = useState('')
  const data = useApi<Dataset>('/api/dataset')

  useEffect(() => {
    if (!file) return
    const reader = new FileReader()
    reader.onload = () => {
      if (typeof reader.result === 'string') setPreview({ file, source: reader.result })
    }
    reader.onerror = () => setPreviewError(true)
    reader.readAsDataURL(file)
    return () => {
      reader.onload = null
      reader.onerror = null
      if (reader.readyState === FileReader.LOADING) reader.abort()
    }
  }, [file])

  function choose(next?: File) {
    setError('')
    setResult(undefined)
    setPreview(undefined)
    setPreviewError(false)
    if (next && next.size > MAX_UPLOAD) {
      setError('Файл превышает 10 МБ. Выберите фотографию меньшего размера.')
      setFile(undefined)
    } else {
      setFile(next)
    }
  }

  function drop(event: DragEvent<HTMLElement>) {
    event.preventDefault()
    dragDepth.current = 0
    setDragging(false)
    if (!busy && !sampleBusy && event.dataTransfer.files.length) choose(event.dataTransfer.files[0])
  }

  async function useSample(sample: DatasetSample) {
    setSampleBusy(true)
    setError('')
    try {
      const response = await fetch(sample.image)
      if (!response.ok) throw new Error('Пример недоступен. Выберите свой файл или повторите попытку.')
      choose(new File([await response.blob()], sample.path.split('/').at(-1)!.replace('.jpg', '.webp'), { type: 'image/webp' }))
    } catch (problem) {
      setError(readableError(problem))
    } finally {
      setSampleBusy(false)
    }
  }

  async function analyze() {
    if (!file || busy) return
    setBusy(true)
    setError('')
    setResult(undefined)
    const form = new FormData()
    form.append('file', file)
    try {
      setResult(await request<RecordItem>('/api/predict', { method: 'POST', body: form, signal: AbortSignal.timeout(45_000) }))
    } catch (problem) {
      setError(problem instanceof DOMException && problem.name === 'TimeoutError' ? 'Сервер отвечает дольше обычного. Попробуйте ещё раз.' : readableError(problem))
    } finally {
      setBusy(false)
    }
  }

  const demos = data.data?.gallery.filter((sample) => sample.demo) ?? []
  const material = result ? materials[result.predicted] : null
  const locked = busy || sampleBusy

  return <div className="wrap page">
    <PageTitle title="Распознавание" text="Загрузите фотографию одного предмета, чтобы определить его материал." />
    <div className="recognition-grid">
      <section aria-label="Загрузка фотографии" className="recognition-input">
        <input ref={input} type="file" accept="image/jpeg,image/png,image/webp,.jpg,.jpeg,.png,.webp" hidden
          aria-label="Выбрать фотографию" onChange={(event) => { choose(event.currentTarget.files?.[0]); event.currentTarget.value = '' }} />
        <input ref={camera} type="file" accept="image/*" capture="environment" hidden aria-label="Камера"
          onChange={(event) => { choose(event.currentTarget.files?.[0]); event.currentTarget.value = '' }} />
        <div className={`dropzone ${dragging ? 'dragging' : ''} ${file ? 'with-image' : ''}`}
          data-testid="dropzone"
          onDragOver={(event) => { event.preventDefault(); event.dataTransfer.dropEffect = locked ? 'none' : 'copy' }}
          onDragEnter={(event) => { event.preventDefault(); if (!locked) { dragDepth.current++; setDragging(true) } }}
          onDragLeave={() => { dragDepth.current = Math.max(0, dragDepth.current - 1); if (!dragDepth.current) setDragging(false) }}
          onDrop={drop}>
          {file ? <>
            <div className="preview-frame">{previewError
              ? <div className="preview-unavailable"><ImagePlus size={28} />Предпросмотр недоступен</div>
              : preview?.file === file
                ? <img src={preview.source} alt="Предпросмотр фотографии" onError={() => setPreviewError(true)} />
                : <div className="preview-unavailable">Готовим предпросмотр…</div>}
              {busy && <motion.div className="scanline" initial={{ top: '8%' }} animate={{ top: ['8%', '92%', '8%'] }}
                transition={{ duration: 1.8, repeat: Infinity }} aria-hidden="true" />}
            </div>
            <div className="file-bar"><span title={file.name}>{file.name}</span>
              <button type="button" className="text-button" onClick={() => input.current?.click()} disabled={locked}>Заменить</button>
              <button type="button" className="icon-button" aria-label="Удалить фотографию" onClick={() => choose()} disabled={locked}><Trash2 size={18} /></button>
            </div>
          </> : <>
            <CloudUpload strokeWidth={1.3} size={49} />
            <h2>{dragging ? 'Отпустите фотографию' : 'Перетащите фото сюда'}</h2>
            <p>JPEG, PNG или WebP до 10 МБ</p>
            <div className="upload-actions">
              <button type="button" className="button button-primary" disabled={locked} onClick={() => input.current?.click()}><FolderOpen size={18} />Выбрать файл</button>
              <button type="button" className="button button-outline" disabled={locked} onClick={() => camera.current?.click()}><Camera size={19} />Камера</button>
            </div>
          </>}
        </div>
        {error && <Problem message={error} />}
        {file && <button type="button" className="button button-primary analyze-button" disabled={locked} onClick={() => void analyze()}>
          <ScanLine size={19} />{busy ? 'Анализируем фото…' : 'Запустить анализ'}
        </button>}
        {demos.length > 0 && <section className="demo-block" aria-label="Пример фотографий">
          <h3>Попробуйте на примерах</h3>
          <div className="demo-list">{demos.map((sample) => <button type="button" key={sample.path} className="demo-button"
            disabled={locked} title={materials[sample.class_id].name} aria-label={`Пример: ${materials[sample.class_id].name}`}
            onClick={() => void useSample(sample)}>
            <img src={sample.image} alt="" /><span>{materials[sample.class_id].short}</span>
          </button>)}</div>
        </section>}
      </section>
      <section className="result-panel" aria-labelledby="result-title" aria-busy={busy}>
        <h2 id="result-title">Результат анализа</h2>
        {busy ? <div className="result-empty"><Waiting text="Модель анализирует фотографию…" /></div>
          : result && material ? <motion.div className="result-body" key={result.id} initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }}>
            <div className="result-lead">
              <div><p>Предполагаемый материал</p><h3>{material.name}</h3></div>
              <StatusBadge item={result} />
            </div>
            <div className="result-meta"><span>Оценка модели <strong>{percent(result.score)}</strong></span>
              <span><Timer size={16} /> {result.processing_ms.toLocaleString('ru-RU')} мс</span>
            </div>
            <h4>Оценки по категориям</h4>
            <div className="score-list">
              {[{ class_id: result.predicted, score: result.score }, ...result.alternatives].map((candidate, index) => (
                <div className={`score-row ${index === 0 ? 'top-score' : ''}`} key={candidate.class_id}>
                  <span>{materials[candidate.class_id].name}</span>
                  <div className="score-track"><motion.div initial={{ width: 0 }} animate={{ width: `${candidate.score * 100}%` }} /></div>
                  <strong>{percent(candidate.score)}</strong>
                </div>
              ))}
            </div>
            <p className="fine-print">Оценки показывают, насколько модель склоняется к каждому классу. Модель может ошибаться. Порог проверки — {percent(result.threshold, 0)}.</p>
            <ReviewControls key={result.id} item={result} onUpdate={setResult} />
            <Link className="arrow-link result-history" to="/history">Открыть историю</Link>
          </motion.div> : <div className="result-empty"><Focus size={44} strokeWidth={1.2} /><p>После анализа здесь появятся материал, оценки по классам и время обработки.</p></div>}
      </section>
    </div>
    <Note><strong>Как сделать кадр понятнее</strong><p>Поместите один предмет в центр, снимите крупно и по возможности выберите спокойный фон. Покажите края и фактуру материала.</p></Note>
  </div>
}
