import { useEffect } from 'react'
import { ArrowRight, ArrowUpRight, Database, Focus, ScanLine, ShieldCheck } from 'lucide-react'
import { Link, useLocation } from 'react-router-dom'
import { classIds, number, useApi, type Dataset, type Metrics } from './api'
import { materials } from './data'
import { LinkButton, Note, PageTitle, Problem } from './ui'

const heroMaterials = ['glass', 'metal', 'cardboard', 'plastic'] as const

export function HomePage() {
  const dataset = useApi<Dataset>('/api/dataset')
  const metrics = useApi<Metrics>('/api/metrics')
  return <div className="wrap home">
    <section className="hero">
      <div className="hero-copy">
        <h1><span>У каждого</span>{' '}<span>материала есть</span>{' '}<span>второй шанс</span></h1>
        <p>Загрузите фотографию предмета, чтобы определить его материал.</p>
        <LinkButton to="/recognize" className="button-lime">Распознать отходы</LinkButton>
      </div>
      <div className="hero-media">
        {heroMaterials.map((item) => <div key={item} className={`hero-photo hero-${item}`}>
          <img src={`/media/covers/hero-${item}.webp`} alt={materials[item].name} fetchPriority={item === 'glass' ? 'high' : 'auto'} />
        </div>)}
      </div>
    </section>
    <section className="home-stats" aria-label="Данные проекта">
      <div><strong>{dataset.data ? number.format(dataset.data.original) : '—'}</strong><span>фотографий</span></div>
      <div><strong>{dataset.data ? number.format(dataset.data.classes.length) : '—'}</strong><span>категорий</span></div>
      <div><strong>{metrics.data ? number.format(metrics.data.models.length) : '—'}</strong><span>модели</span></div>
    </section>
    {(dataset.error || metrics.error) && <Problem message={dataset.error || metrics.error || ''} retry={() => { dataset.retry(); metrics.retry() }} />}
    <section className="home-materials">
      <div className="section-heading"><h2>Справочник материалов</h2><Link className="arrow-link" to="/materials">Все материалы <ArrowRight size={18} /></Link></div>
      <div className="material-strip">{classIds.map((key) => (
        <Link to={`/materials#${key}`} key={key} className="material-link">
          <div className="cover-frame"><img src={`/media/covers/${key}.webp`} alt="" loading="lazy" /></div>
          <div>{materials[key].name}<ArrowUpRight size={16} /></div>
        </Link>
      ))}</div>
    </section>
  </div>
}

export function MaterialsPage() {
  const { hash } = useLocation()
  useEffect(() => {
    if (!hash) return
    const frame = requestAnimationFrame(() => document.getElementById(hash.slice(1))?.scrollIntoView())
    return () => cancelAnimationFrame(frame)
  }, [hash])
  return <div className="wrap page">
    <PageTitle title="Справочник материалов" text="Шесть категорий, с которыми работает ЭкоСорт. Посмотрите на фактуру, кромку и прозрачность предмета." />
    <div className="catalog">
      {classIds.map((key) => {
        const material = materials[key]
        return <article id={key} className="catalog-item" key={key}>
          <div className="cover-frame"><img src={`/media/covers/${key}.webp`} alt={`Материал «${material.name}» на фото TrashNet`} loading="lazy" /></div>
          <h2><span className="material-dot" style={{ background: material.color }} />{material.name}</h2>
          <p>{material.description}</p>
          <dl><dt>Примеры</dt><dd>{material.examples}</dd></dl>
          <p className="decision-hint">{material.detail}</p>
        </article>
      })}
    </div>
    <Note><strong>Местные правила приёма материалов</strong><p>Возможность сдать предмет зависит от его состава, загрязнения и требований местного оператора. Сверяйте маркировку и правила пункта приёма.</p></Note>
  </div>
}

export function AboutPage() {
  return <div className="wrap page">
    <PageTitle title="О проекте" text="ЭкоСорт исследует, насколько надёжно можно распознать материал отходов по одному снимку." />
    <section className="about-feature">
      <div><h2>От фотографии<br />к материалу</h2><p>Проект создан в рамках учебного исследования ALT University.</p></div>
      <ol><li><Focus size={25} /><div><strong>Фото</strong><p>Сервер проверяет файл и рассчитывает признаки цвета, фактуры и контуров.</p></div></li>
        <li><ScanLine size={25} /><div><strong>Прогноз</strong><p>Модель сопоставляет признаки с шестью категориями и отмечает слабые оценки для ручной проверки.</p></div></li>
        <li><Database size={25} /><div><strong>Журнал</strong><p>Фото, версия модели, прогноз и ваши исправления сохраняются в SQLite.</p></div></li></ol>
    </section>
    <div className="about-grid">
      <section><h2>Откуда данные</h2><p>TrashNet собрали Гэри Танг и Минди Ян. Большинство предметов снимали на светлом планшете, поэтому освещение, фон и ракурс могут заметно влиять на прогноз.</p>
        <p>Размеры и распределение по классам доступны в исследовании данных. В каталоге и демонстрации использована часть снимков TrashNet по лицензии MIT.</p>
      </section>
      <section><h2>Как повторить</h2><p>Пайплайн проверяет целостность фотографий, группирует похожие кадры, фиксирует разбиение и обучает три модели на CPU. Настройки и порог проверки выбираются на validation.</p>
        <p>В проект входят Python-скрипты, Colab Notebook, манифест, параметры и CSV-файлы с измерениями.</p>
      </section>
    </div>
    <Note icon={<ShieldCheck size={22} />}><strong>Границы применения</strong><p>ЭкоСорт предложит один класс даже для незнакомого предмета или кадра с несколькими материалами. Решение о способе утилизации требует местных правил.</p></Note>
    <section className="source-list"><h2>Первоисточники</h2>
      <a href="https://github.com/garythung/trashnet" target="_blank" rel="noreferrer">TrashNet · репозиторий авторов <ArrowUpRight size={17} /></a>
      <a href="https://huggingface.co/datasets/garythung/trashnet" target="_blank" rel="noreferrer">TrashNet · данные и лицензия <ArrowUpRight size={17} /></a>
      <a href="https://scikit-learn.org/stable/common_pitfalls.html#data-leakage" target="_blank" rel="noreferrer">scikit-learn · утечка данных <ArrowUpRight size={17} /></a>
    </section>
  </div>
}
