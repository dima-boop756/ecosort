import { lazy, StrictMode, Suspense, useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { AnimatePresence, MotionConfig, motion } from 'motion/react'
import { ArrowUpRight, Menu, X } from 'lucide-react'
import { BrowserRouter, Link, NavLink, Route, Routes, useLocation } from 'react-router-dom'
import '@fontsource-variable/manrope'
import '@fontsource/lora/latin-600.css'
import '@fontsource/lora/cyrillic-600.css'
import { Brand, LinkButton, Waiting } from './ui'
import { AboutPage, HomePage, MaterialsPage } from './pages'
import './styles.css'

const RecognizePage = lazy(() => import('./recognize'))
const DatasetPage = lazy(() => import('./dataset'))
const LabPage = lazy(() => import('./lab'))
const ErrorsPage = lazy(() => import('./errors'))
const HistoryPage = lazy(() => import('./history'))
const LINKS = [
  ['/', 'Главная'], ['/recognize', 'Распознавание'], ['/dataset', 'Исследование'], ['/history', 'История'],
  ['/materials', 'Справочник'],
] as const
const TITLES: Record<string, string> = {
  '/recognize': 'Распознавание', '/dataset': 'Исследование данных', '/lab': 'ML-лаборатория',
  '/errors': 'Анализ ошибок', '/history': 'История распознаваний', '/materials': 'Справочник материалов', '/about': 'О проекте',
}

function App() {
  const location = useLocation()
  const [open, setOpen] = useState(false)
  const research = ['/dataset', '/lab', '/errors'].includes(location.pathname)

  useEffect(() => {
    window.scrollTo({ top: 0, behavior: 'instant' })
    document.title = TITLES[location.pathname] ? `${TITLES[location.pathname]} — ЭкоСорт` : 'ЭкоСорт'
  }, [location.pathname])

  const closeMenu = () => setOpen(false)

  return <>
    <a href="#main" className="skip-link">Перейти к содержанию</a>
    <header className="site-header"><div className="wrap header-inner">
      <Brand />
      <button type="button" className="icon-button menu-toggle" onClick={() => setOpen(!open)}
        aria-expanded={open} aria-controls="site-menu" aria-label={open ? 'Закрыть меню' : 'Открыть меню'}>
        {open ? <X size={23} /> : <Menu size={23} />}
      </button>
      <nav id="site-menu" className={`main-nav ${open ? 'menu-open' : ''}`} aria-label="Основное меню">
        {LINKS.map(([path, label]) => path === '/dataset'
          ? <Link to={path} className={research ? 'active' : ''} aria-current={research ? 'page' : undefined} key={path} onClick={closeMenu}>{label}</Link>
          : <NavLink to={path} end key={path} onClick={closeMenu}>{label}</NavLink>)}
        <NavLink to="/about" className="mobile-about" onClick={closeMenu}>О проекте</NavLink>
      </nav>
      <LinkButton to="/recognize" className="button-primary header-action">Распознать отходы</LinkButton>
    </div></header>
    <main id="main">
      <AnimatePresence mode="wait" initial={false}>
        <motion.div key={location.pathname} initial={{ opacity: 0, y: 7 }} animate={{ opacity: 1, y: 0 }}
          exit={{ opacity: 0 }} transition={{ duration: 0.16 }}>
          <Suspense fallback={<div className="wrap page"><Waiting /></div>}>
            <Routes location={location}>
              <Route path="/" element={<HomePage />} />
              <Route path="/recognize" element={<RecognizePage />} />
              <Route path="/dataset" element={<DatasetPage />} />
              <Route path="/lab" element={<LabPage />} />
              <Route path="/errors" element={<ErrorsPage />} />
              <Route path="/history" element={<HistoryPage />} />
              <Route path="/materials" element={<MaterialsPage />} />
              <Route path="/about" element={<AboutPage />} />
              <Route path="*" element={<div className="wrap page"><h1>Страница не найдена</h1><LinkButton to="/">На главную</LinkButton></div>} />
            </Routes>
          </Suspense>
        </motion.div>
      </AnimatePresence>
    </main>
    <footer className="site-footer"><div className="wrap footer-inner">
      <Brand />
      <nav aria-label="Нижнее меню"><Link to="/dataset">Данные</Link><Link to="/lab">ML-лаборатория</Link><Link to="/errors">Ошибки</Link><Link to="/materials">Справочник</Link><Link to="/about">О проекте <ArrowUpRight size={14} /></Link></nav>
    </div></footer>
  </>
}

createRoot(document.getElementById('root')!).render(
  <StrictMode><MotionConfig reducedMotion="user"><BrowserRouter><App /></BrowserRouter></MotionConfig></StrictMode>,
)
