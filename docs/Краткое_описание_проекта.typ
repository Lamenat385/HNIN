// Данные участника и тема проекта — меняются в одном месте.
#let fio = "Верниковский Виталий Викторович"
#let group = "ТДИ-02-26"
#let course = "Прикладной анализ данных"
#let topic = "HNIN — гиперкубическая неориентированная целочисленная нейронная сеть"

#set page(
  paper: "a4",
  margin: 2cm,
  footer: context {
    let current = counter(page).get().first()
    if current > 1 {
      set text(size: 14pt, font: "Liberation Serif")
      align(center, str(current))
    }
  },
)

#set text(font: "Liberation Serif", size: 14pt, lang: "ru", hyphenate: false)
#set par(leading: 1.07em, spacing: 0pt, justify: false, first-line-indent: 0pt)

#let title-line(body) = block(above: 0pt, below: 21.12pt, width: 100%)[
  #set text(size: 16pt, weight: "bold")
  #set par(justify: false)
  #align(center, body)
]

#let centered-line(after: 0pt, before: 0pt, body) = block(above: before, below: after, width: 100%)[
  #set par(justify: false)
  #align(center, body)
]

#let section-heading(before: 4pt, after: 6pt, body) = block(above: before, below: after, width: 100%)[
  #set par(justify: false)
  #align(center)[#text(weight: "bold")[#body]]
]

#let field(label, value) = block(above: 0pt, below: 17.98pt, width: 100%)[
  #set par(justify: false, first-line-indent: 0pt)
  #align(left)[#text(weight: "bold")[#label]#value]
]

#title-line[КРАТКОЕ ОПИСАНИЕ ПРОЕКТА]

#centered-line(after: 22.98pt)[Всероссийский форум научной молодёжи «Шаг в будущее»]

#section-heading(before: 4pt, after: 20.98pt)[Сведения об участнике]

#field("Номер группы: ", group)
#field("Курс: ", course)
#field("ФИО ребёнка: ", fio)
#field("Тема проекта: ", topic)

#section-heading(before: 8pt, after: 20.98pt)[Краткое описание проекта]

#block(above: 0pt, below: 0pt, width: 100%)[
  #set par(justify: true, leading: 1.07em, spacing: 0pt)
  #par(first-line-indent: (amount: 1.25cm, all: true))[
    Проект представляет собой исследование и программную реализацию гиперкубической неориентированной целочисленной нейронной сети HNIN — универсальной архитектуры с эффективным инференсом на программируемых логических интегральных схемах (ПЛИС). Он предназначен для разработчиков и пользователей в промышленности и робототехнике, которым нужны нейросетевые модели для работы на периферийных устройствах, и позволяет разрабатывать и применять нейросети для широкого спектра задач с малоразрядными дискретными весами и точной целочисленной арифметикой. При выполнении использованы Python и NumPy, Rust с многопоточностью и Jupyter-ноутбуки. Актуальность проекта связана с потребностью в дешёвых энергоэффективных периферийных (edge) устройствах, где HNIN потенциально обеспечивает высокую скорость и эффективность инференса на ПЛИС, а его отличительная особенность — архитектура, которая на гиперкубической топологии с дискретными весами и целочисленными вычислениями решает как рекуррентные, так и обычные задачи прямого распространения.
  ]
]
