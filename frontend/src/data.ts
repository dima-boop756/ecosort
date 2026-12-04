import type { ClassId, ModelId, RecordItem } from './api'

export const materials = {
  glass: { name: 'Стекло', short: 'Стекло', color: '#638767', description: 'Твёрдая гладкая поверхность, характерный блеск и прозрачность. Цвет может быть зелёным, коричневым или бесцветным.', examples: 'Бутылки, банки, стеклянные сосуды', detail: 'Прозрачное стекло напоминает жёсткий пластик. Сфотографируйте край или горлышко крупнее.' },
  paper: { name: 'Бумага', short: 'Бумага', color: '#a8b85d', description: 'Тонкий гибкий лист. На сгибах видны заломы, а на рваном крае — волокна.', examples: 'Газеты, листы, конверты, журналы', detail: 'Ламинированная и загрязнённая бумага может выглядеть иначе. По фотографии сложно оценить покрытие.' },
  cardboard: { name: 'Картон', short: 'Картон', color: '#bc9366', description: 'Плотный лист из волокон. У гофрокартона на срезе заметен волнистый слой.', examples: 'Коробки, вкладыши, картонные обложки', detail: 'На снимке плоской стороны картон легко спутать с плотной бумагой. Покажите торец, если он виден.' },
  plastic: { name: 'Пластик', short: 'Пластик', color: '#78a4a0', description: 'Ровная или рельефная поверхность, линии от пресс-формы, иногда прозрачные стенки.', examples: 'Флаконы, контейнеры, бутылки, крышки', detail: 'Прогноз относится к широкой категории. Марку полимера и состав многослойной упаковки стоит проверять по маркировке.' },
  metal: { name: 'Металл', short: 'Металл', color: '#7c919d', description: 'Сильные блики, гладкая кромка, жёсткие детали или тонкие складки фольги.', examples: 'Алюминиевые и стальные банки, фольга, крышки', detail: 'Блестящее покрытие само по себе не позволяет отличить металл от металлизированной плёнки.' },
  trash: { name: 'Прочие отходы', short: 'Прочие', color: '#8c7a6b', description: 'В TrashNet это разнородная группа бытовых предметов и смешанной упаковки.', examples: 'Обёртки и комбинированная упаковка', detail: 'Модель выбирает из шести изученных категорий. Незнакомый предмет может получить любой из них.' },
} satisfies Record<ClassId, { name: string; short: string; color: string; description: string; examples: string; detail: string }>

export const modelNames: Record<ModelId, string> = { dummy: 'DummyClassifier', knn: 'KNN', svm: 'SVM' }
export const statusLabel = (row: RecordItem) => {
  if (row.status === 'confirmed') return 'Подтверждено'
  if (row.status === 'corrected') return 'Исправлено'
  return row.needs_review ? 'Нужна проверка' : 'Ожидает проверки'
}
export const dateTime = new Intl.DateTimeFormat('ru-RU', { dateStyle: 'medium', timeStyle: 'short' })
