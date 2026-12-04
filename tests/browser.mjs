import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { mkdtemp, mkdir, readFile, realpath, rm } from 'node:fs/promises'
import { createServer } from 'node:net'
import { tmpdir } from 'node:os'
import { basename, dirname, join } from 'node:path'
import { setTimeout } from 'node:timers/promises'
import { fileURLToPath } from 'node:url'
import { chromium } from '../frontend/node_modules/playwright/index.mjs'

const root = fileURLToPath(new URL('../', import.meta.url))
const python = process.env.ECOSORT_PYTHON || join(root, '.venv', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python')
const evidence = join(root, 'results')
const dataset = join(root, 'data/dataset-resized')
const screenshotDir = join(root, 'screenshots')
const temporary = await realpath(tmpdir())
const storage = await mkdtemp(join(temporary, 'ecosort-browser-'))
const routes = [
  ['01-home', '/', 'У каждого материала есть второй шанс', '.home-stats strong'],
  ['02-recognize', '/recognize', 'Распознавание', '.demo-button'],
  ['03-dataset', '/dataset', 'Исследование данных', '.data-gallery img'],
  ['04-lab', '/lab', 'ML-лаборатория', '.matrix button'],
  ['05-errors', '/errors', 'Анализ ошибок', '.robust-pair img'],
  ['06-history', '/history', 'История распознаваний', '.history-table tbody tr'],
  ['07-materials', '/materials', 'Справочник материалов', '.catalog img'],
  ['08-about', '/about', 'О проекте', '.source-list a'],
]
const classes = new Map(Object.entries({
  glass: 'Стекло', paper: 'Бумага', cardboard: 'Картон', plastic: 'Пластик', metal: 'Металл', trash: 'Прочие отходы',
}))
const metrics = JSON.parse(await readFile(join(evidence, 'metrics.json'), 'utf8'))
const predictions = (await readFile(join(evidence, 'predictions.csv'), 'utf8')).trim().split(/\r?\n/).slice(1)
  .map((line) => {
    const [path, , actual, predicted, score, , model] = line.split(',')
    return { path, actual, predicted, score: Number(score), model }
  }).filter((item) => item.model === metrics.selected)
const samples = [...classes.keys()].map((label) => predictions.find((item) => item.actual === label && item.predicted === label))
const low = predictions.find((item) => item.score < metrics.threshold.threshold)
assert(samples.every(Boolean) && low, 'Held-out examples for six classes and manual review are required.')

async function freePort() {
  const listener = createServer()
  await new Promise((resolve, reject) => {
    listener.once('error', reject)
    listener.listen(0, '127.0.0.1', resolve)
  })
  const { port } = listener.address()
  await new Promise((resolve) => listener.close(resolve))
  return port
}

const port = await freePort()
const base = 'http://127.0.0.1:' + port
let serverLog = ''
const child = spawn(python, ['-m', 'uvicorn', 'backend.main:app', '--host', '127.0.0.1', '--port', String(port)], {
  cwd: root, windowsHide: true,
  env: {
    ...process.env, ECOSORT_STORAGE: storage, ECOSORT_MODEL: join(root, 'models/ecosort.joblib'),
    ECOSORT_RESULTS: evidence, PYTHONUTF8: '1',
  },
})
child.on('error', (error) => { serverLog += String(error) })
for (const pipe of [child.stdout, child.stderr]) pipe.on('data', (chunk) => { serverLog = (serverLog + chunk).slice(-8000) })

async function waitForApi() {
  for (let attempt = 0; attempt < 85; attempt++) {
    if (child.exitCode !== null) break
    const response = await fetch(base + '/api/health', { signal: AbortSignal.timeout(600) }).catch(() => null)
    if (response?.ok) {
      assert((await response.json()).model_ready)
      return
    }
    await setTimeout(150)
  }
  throw new Error('FastAPI startup failed\n' + serverLog)
}

function watch(page) {
  const events = []
  page.on('pageerror', (error) => events.push(String(error)))
  page.on('console', (message) => {
    if (['error', 'warning'].includes(message.type())) events.push(message.text() + ' @ ' + message.location().url)
  })
  return events
}

async function go(page, row) {
  const [, path, title, ready] = row
  const response = await page.goto(base + path)
  assert.equal(response?.status(), 200)
  await page.getByRole('heading', { level: 1, name: title, exact: true }).waitFor()
  if (path === '/') await page.waitForFunction(() => document.querySelector('.home-stats strong')?.textContent.replace(/\s/g, '') === '2527')
  await page.locator(ready).first().waitFor()
  assert.equal(new URL(page.url()).pathname, path)
  assert.equal(await page.title(), path === '/' ? 'ЭкоСорт' : title + ' — ЭкоСорт')
  assert.equal(await page.locator('vite-error-overlay').count(), 0)
}

async function analyze(page, expected) {
  const button = page.getByRole('button', { name: 'Запустить анализ' })
  const pending = page.waitForResponse((response) => response.url().endsWith('/api/predict'))
  await button.click()
  const response = await pending
  assert.equal(response.status(), 201)
  const result = await response.json()
  if (expected) {
    assert.equal(result.predicted, expected.predicted)
    assert(Math.abs(result.score - expected.score) < 1e-7)
  }
  await page.locator('.result-panel').getByRole('heading', { name: classes.get(result.predicted), exact: true }).waitFor()
  assert.equal(await page.locator('.score-row').count(), 6)
  return result
}

async function drop(page, path) {
  const bytes = await readFile(path)
  const handle = await page.evaluateHandle((data) => {
    const transfer = new DataTransfer()
    transfer.items.add(new File([Uint8Array.from(data)], 'drag-and-drop.jpg', { type: 'image/jpeg' }))
    return transfer
  }, Array.from(bytes))
  await page.getByTestId('dropzone').dispatchEvent('drop', { dataTransfer: handle })
  await handle.dispose()
  await page.getByAltText('Предпросмотр фотографии').waitFor()
}

async function screenshots(browser) {
  await mkdir(screenshotDir, { recursive: true })
  for (const [width, height] of [[1440, 900], [1920, 1080], [390, 844]]) {
    const mobile = width < 600
    const context = await browser.newContext({ viewport: { width, height }, isMobile: mobile, hasTouch: mobile,
      locale: 'ru-RU', timezoneId: 'Asia/Qyzylorda', reducedMotion: 'reduce' })
    try {
      const page = await context.newPage()
      const events = watch(page)
      for (const row of routes) {
        await go(page, row)
        if (row[1] === '/recognize') {
          if (width === 1440) {
            await page.evaluate(() => document.fonts.ready)
            await page.screenshot({ path: join(screenshotDir, '10-recognize-upload-1440x900.png'), animations: 'disabled' })
          }
          await page.getByRole('button', { name: /Пример: Стекло/ }).click()
          await analyze(page)
        }
        if (row[1] === '/' && mobile) {
          await page.getByRole('button', { name: 'Открыть меню' }).click()
          await page.getByRole('navigation', { name: 'Основное меню' }).getByRole('link', { name: 'Исследование' }).waitFor()
          await page.getByRole('button', { name: 'Закрыть меню' }).click()
        }
        if (row[1] === '/' && !mobile) assert(!await page.locator('.menu-toggle').isVisible())
        await page.mouse.move(0, 0)
        await page.evaluate(async () => {
          await document.fonts.ready
          for (const image of document.images) image.loading = 'eager'
          await Promise.all([...document.images].map((image) => image.decode()))
          scrollTo(0, 0)
        })
        assert(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth + 1),
          row[1] + ' overflows ' + width)
        await page.screenshot({ path: join(screenshotDir, row[0] + '-' + width + 'x' + height + '.png'),
          fullPage: row[1] !== '/', animations: 'disabled' })
        if (row[1] === '/errors' && width === 1440) {
          await page.getByRole('button', { name: 'Два предмета', exact: true }).click()
          await page.locator('.robust-pair.three-up img').last().evaluate((image) => image.decode())
          await page.locator('.robustness').screenshot({ path: join(screenshotDir, '09-robustness-multiple-1440x900.png') })
        }
      }
      assert.deepEqual(events, [], 'Application console messages at ' + width)
      console.log('Rendered all eight routes at ' + width + '×' + height + '; images, layout, console and screenshots verified')
    } finally {
      await context.close()
    }
  }
}

let browser
try {
  await waitForApi()
  browser = await chromium.launch()
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, acceptDownloads: true })
  const events = watch(page)
  await go(page, routes[0])
  await page.getByRole('main').getByRole('link', { name: 'Распознать отходы', exact: true }).click()
  await page.getByRole('heading', { name: 'Распознавание', exact: true }).waitFor()

  const chooser = page.waitForEvent('filechooser')
  await page.getByRole('button', { name: 'Выбрать файл' }).click()
  await (await chooser).setFiles(join(dataset, samples[0].path))
  await page.getByAltText('Предпросмотр фотографии').waitFor()
  await page.getByRole('button', { name: 'Удалить фотографию' }).click()
  await page.getByAltText('Предпросмотр фотографии').waitFor({ state: 'detached' })
  await drop(page, join(dataset, samples[0].path))
  const validated = await analyze(page, samples[0])
  await page.getByRole('button', { name: 'Исправить', exact: true }).click()
  await page.getByLabel('Правильная категория').selectOption('plastic')
  await page.getByRole('button', { name: 'Сохранить', exact: true }).click()
  await page.getByText('Сохранено исправление:', { exact: false }).waitFor()

  const file = page.getByLabel('Выбрать фотографию', { exact: true })
  for (const sample of samples.slice(1)) {
    await file.setInputFiles(join(dataset, sample.path))
    await analyze(page, sample)
  }
  const camera = page.locator('input[capture="environment"]')
  assert.equal(await camera.getAttribute('capture'), 'environment')
  await camera.setInputFiles(join(dataset, low.path))
  const reviewed = await analyze(page, low)
  assert(reviewed.needs_review)
  await page.locator('.result-panel').getByText('Нужна проверка', { exact: true }).waitFor()
  await page.getByRole('button', { name: 'Подтвердить', exact: true }).click()
  await page.getByText('Вы подтвердили прогноз.').waitFor()

  await go(page, routes[5])
  await page.getByRole('searchbox', { name: 'Поиск' }).fill('drag-and-drop')
  await page.getByLabel('Категория', { exact: true }).selectOption('plastic')
  await page.getByLabel('Статус', { exact: true }).selectOption('corrected')
  await page.getByRole('button', { name: 'Просмотреть запись drag-and-drop.jpg' }).waitFor()
  assert.equal(await page.locator('tbody tr').count(), 1)
  await page.getByRole('button', { name: 'Просмотреть запись drag-and-drop.jpg' }).click()
  const dialog = page.getByRole('dialog')
  await dialog.getByRole('heading', { name: 'Запись распознавания' }).waitFor()
  await dialog.getByText('Выбранная категория').waitFor()
  await dialog.getByRole('button', { name: 'Закрыть' }).click()
  const download = page.waitForEvent('download')
  await page.getByRole('link', { name: 'Экспорт CSV' }).click()
  const exported = await download
  assert.equal(exported.suggestedFilename(), 'ecosort-history.csv')
  const csv = await readFile(await exported.path(), 'utf8')
  assert(csv.includes(validated.id) && csv.includes('Исправлено') && csv.includes('Пластик'))

  await go(page, routes[2])
  await page.getByLabel('Категория', { exact: true }).selectOption('metal')
  assert.equal(await page.locator('.data-gallery figure').count(), 3)
  await go(page, routes[3])
  await page.getByRole('button', { name: 'Validation', exact: true }).click()
  await page.getByText('Подбор моделей ·', { exact: false }).waitFor()
  await page.locator('.matrix tbody tr').nth(1).getByRole('button').nth(2).click()
  await page.getByText('Бумага → Картон', { exact: true }).waitFor()
  await page.getByRole('button', { name: 'Доля', exact: true }).click()
  assert((await page.locator('.matrix tbody button').first().innerText()).includes('%'))
  await page.getByLabel('Группа', { exact: true }).selectOption('weights')
  assert.equal(await page.locator('.experiments-table tbody tr').count(), 1)
  await go(page, routes[4])
  await page.getByRole('button', { name: 'Стекло и пластик', exact: true }).click()
  assert((await page.locator('.error-card').count()) > 0)
  await page.getByRole('button', { name: 'Два предмета', exact: true }).click()
  assert.equal(await page.locator('.robust-pair img').count(), 3)
  assert.deepEqual(events, [], 'Console messages in ordinary interactions')
  console.log('Upload, drag and drop, all six classes, low confidence, correction, confirmation, filters, CSV, model controls verified')

  await screenshots(browser)

  await go(page, routes[1])
  await file.setInputFiles({ name: 'broken.png', mimeType: 'image/png', buffer: Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]), Buffer.alloc(30),
  ]) })
  await page.getByRole('button', { name: 'Запустить анализ' }).click()
  await page.getByRole('alert').getByText('Фотография повреждена.', { exact: false }).waitFor()
  await file.setInputFiles({ name: 'large.jpg', mimeType: 'image/jpeg', buffer: Buffer.alloc(10 * 1024 * 1024 + 1) })
  await page.getByRole('alert').getByText('Файл превышает 10 МБ.', { exact: false }).waitFor()
  await file.setInputFiles(join(dataset, samples[0].path))
  await page.route('**/api/predict', (route) => route.abort())
  await page.getByRole('button', { name: 'Запустить анализ' }).click()
  await page.getByRole('alert').getByText('Не удалось связаться с сервером.', { exact: false }).waitFor()
  await page.unroute('**/api/predict')
  await go(page, routes[5])
  await page.getByRole('button', { name: 'Просмотреть запись drag-and-drop.jpg' }).click()
  await dialog.getByRole('button', { name: 'Удалить запись' }).click()
  await dialog.getByRole('button', { name: 'Да, удалить' }).click()
  await page.getByText('Запись удалена.').waitFor()
  assert.equal((await fetch(base + '/api/history/' + validated.id)).status, 404)
  console.log('Damaged and oversized uploads, network error, and deletion of the isolated test record verified')
} catch (error) {
  console.error(serverLog)
  throw error
} finally {
  await browser?.close()
  if (child.exitCode === null) {
    const stopped = new Promise((resolve) => child.once('close', resolve))
    if (process.platform === 'win32' && child.pid) {
      const stop = spawn('taskkill.exe', ['/PID', String(child.pid), '/T', '/F'], { windowsHide: true, stdio: 'ignore' })
      await new Promise((resolve) => { stop.once('close', resolve); stop.once('error', resolve) })
    } else {
      child.kill()
    }
    await Promise.race([stopped, setTimeout(1800)])
  }
  const cleanup = await realpath(storage)
  if (dirname(cleanup) === temporary && basename(cleanup).startsWith('ecosort-browser-')) {
    await rm(cleanup, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 })
  }
}
