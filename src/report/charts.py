"""
Графики отчёта: SVG, нарисованный руками, без единой зависимости

Библиотеку графиков сюда не тянут по двум причинам. Первая: отчёт обязан
открываться там, где нет интернета и нет браузерного движка — файл уезжает
коллеге, и подгружать скрипт с чужого сервера он не должен. Вторая: тот же
самый SVG показывается в окне приложения через QTextBrowser, а он умеет
рисовать картинку, но не выполнять скрипты. Один рисователь на оба места —
значит, в окне и в браузере видно одно и то же.

Оси не универсальные, а под задачу. Длина контекста и длина промпта растут
удвоением, поэтому по X идёт логарифм: на линейной оси четыре нижние точки
лестницы слиплись бы у левого края и деградация читалась бы как отвесная
стена в конце. По Y отсчёт от нуля — падение скорости вдвое должно выглядеть
падением вдвое, а не обрывом из-за обрезанной снизу оси.
"""

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class Theme:
    """Цвета графика. Тёмная тема совпадает с окном приложения"""

    background: str
    panel: str
    grid: str
    axis: str
    text: str
    muted: str
    # Цвета серий по порядку; когда серий больше, палитра идёт по кругу
    palette: Tuple[str, ...]


# Палитра Dracula — та же, что в интерфейсе. Отчёт и окно не должны выглядеть
# как два разных приложения
THEME_DARK = Theme(
    background="#282a36",
    panel="#21222c",
    grid="#44475a",
    axis="#6272a4",
    text="#f8f8f2",
    muted="#9aa3c0",
    palette=("#50fa7b", "#8be9fd", "#ffb86c", "#ff79c6", "#bd93f9", "#f1fa8c",
             "#ff5555"),
)

# Светлая тема нужна печати: тёмный фон на бумаге съедает картридж и делает
# график нечитаемым
THEME_LIGHT = Theme(
    background="#ffffff",
    panel="#f5f5f7",
    grid="#d8d8e0",
    axis="#6b7280",
    text="#1f2430",
    muted="#4b5563",
    palette=("#0f9d58", "#1a73e8", "#e8710a", "#d81b60", "#7b1fa2", "#a68b00",
             "#c62828"),
)


# Линия серии рисуется сплошной, вспомогательная (например, прямая регрессии
# поверх точек лестницы) — пунктиром: их нельзя путать, одна измерена,
# вторая посчитана
STYLE_LINE = "line"
STYLE_DASHED = "dashed"


# Куда на графике «хорошо». Без этой пометки соседние графики читаются
# одинаково, хотя означают противоположное: на одном растущая кривая —
# это ускорение, на другом — растущее ожидание пользователя
BETTER_UP = "up"
BETTER_DOWN = "down"

BETTER_TITLES = {
    BETTER_UP: "↑ больше — лучше",
    BETTER_DOWN: "↓ меньше — лучше",
}


@dataclass
class Series:
    """Одна кривая: точки, подпись и как её рисовать"""

    title: str
    points: List[Tuple[float, float]] = field(default_factory=list)
    color: Optional[str] = None
    style: str = STYLE_LINE
    # Подписи к точкам: у лестницы контекста это вердикт по иголке, и без него
    # график показывал бы только скорость, умалчивая, помнит ли модель текст
    labels: Optional[List[str]] = None

    @property
    def usable(self) -> bool:
        """Серию есть чем рисовать"""
        return len(self.points) > 0


@dataclass
class Bar:
    """Столбик: значение и, если есть, разброс замеров усами"""

    title: str
    value: float
    low: Optional[float] = None
    high: Optional[float] = None
    color: Optional[str] = None
    note: str = ""


# Поля вокруг области рисования. Слева больше остальных: там подписи оси Y,
# а в них тысячи токенов в секунду
PAD_LEFT = 74
PAD_RIGHT = 24
PAD_TOP = 34
PAD_BOTTOM = 58

DEFAULT_WIDTH = 760
DEFAULT_HEIGHT = 330

# Шрифт задаётся прямо в SVG, а не наследуется от страницы. Без этого Qt
# рисует подписи шрифтом по умолчанию, а в нём может не быть кириллицы:
# в окне приложения вместо «длина контекста» получались пустые квадраты
FONT_FAMILY = "Segoe UI, Noto Sans, DejaVu Sans, sans-serif"

# Подписывать значения у точек стоит, только пока они не сливаются в кашу
MAX_LABELLED_POINTS = 9


def escape(text: object) -> str:
    """Экранирование для XML: в подписях бывают кавычки и амперсанды"""
    return (str(text)
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace('"', "&quot;"))


def format_number(value: Optional[float], digits: Optional[int] = None) -> str:
    """
    Число для подписи: точность выбирается по величине, а не одна на всех

    Две тысячи токенов в секунду с двумя знаками после запятой — это мусор
    на графике, а время до первого токена в 0.28 с, округлённое до целых,
    превращается в ноль.
    """
    if value is None:
        return "—"
    if digits is not None:
        return f"{value:.{digits}f}"
    magnitude = abs(value)
    if magnitude >= 100:
        return f"{value:.0f}"
    if magnitude >= 10:
        return f"{value:.1f}"
    if magnitude >= 1:
        return f"{value:.2f}"
    return f"{value:.3f}"


def format_tokens(value: float) -> str:
    """Длина в токенах компактно: 1k, 16k, 128k — иначе подписи оси не влезают"""
    number = int(round(value))
    if number >= 1024 and number % 1024 == 0:
        return f"{number // 1024}k"
    if number >= 10000:
        return f"{number / 1000:.0f}k"
    if number >= 1000:
        return f"{number / 1000:.1f}k"
    return str(number)


class _Scale:
    """Пересчёт значения в координату холста, линейный или логарифмический"""

    def __init__(self, low: float, high: float, start: float, end: float,
                 log: bool = False):
        self.log = log and low > 0 and high > 0
        self.low = math.log10(low) if self.log else low
        self.high = math.log10(high) if self.log else high
        if self.high <= self.low:
            # Единственная точка или все значения совпали: рисуем её посередине,
            # растягивать шкалу вокруг одного числа нечем
            self.low -= 0.5
            self.high += 0.5
        self.start = start
        self.end = end

    def __call__(self, value: float) -> float:
        position = math.log10(value) if self.log and value > 0 else value
        share = (position - self.low) / (self.high - self.low)
        return self.start + share * (self.end - self.start)


def _nice_ticks(low: float, high: float, count: int = 5) -> List[float]:
    """
    Круглые отметки оси Y

    Шаг подбирается из 1, 2, 2.5 и 5, умноженных на степень десятки: подписи
    вида «0, 500, 1000» читаются с одного взгляда, а «0, 437, 874» — нет.

    Диапазон отметок обязан накрыть данные целиком: по этим же отметкам
    строится шкала, и точка выше верхней отметки уехала бы за край холста.
    """
    if high <= low:
        return [low]
    rough = (high - low) / max(1, count)
    power = 10 ** math.floor(math.log10(rough))
    for factor in (1, 2, 2.5, 5, 10):
        step = factor * power
        if rough <= step:
            break
    start = math.floor(low / step) * step
    end = math.ceil(high / step) * step
    steps = int(round((end - start) / step))
    return [round(start + index * step, 10) for index in range(steps + 1)]


def _legend(series: Sequence[Series], theme: Theme, width: int) -> str:
    """
    Легенда одной строкой над графиком

    Подпись, которая не влезает в отведённое место, укорачивается, а не
    выезжает за край: справа сверху стоит пометка «куда лучше», и наехавший
    на неё хвост названия читается как одно слово с ней. Полное название
    кривой при этом всегда есть в примечании под графиком.
    """
    parts = []
    x = PAD_LEFT
    for index, item in enumerate(series):
        # Ширина подписи считается по числу символов: точных метрик шрифта
        # в SVG нет, а промах в пару пикселей легенде не вредит
        available = width - x - 28
        if available < 56:
            break
        title = item.title
        limit = int(available // 7)
        if len(title) > limit:
            title = title[:max(3, limit - 1)].rstrip() + "…"
        color = item.color or theme.palette[index % len(theme.palette)]
        dash = ' stroke-dasharray="6 4"' if item.style == STYLE_DASHED else ""
        parts.append(
            f'<line x1="{x}" y1="18" x2="{x + 22}" y2="18" stroke="{color}" '
            f'stroke-width="3"{dash}/>'
            f'<text x="{x + 28}" y="22" fill="{theme.muted}" font-size="12">'
            f'{escape(title)}</text>'
        )
        x += 28 + len(title) * 7 + 24
    return "".join(parts)


def _better_mark(better: str, theme: Theme, width: int) -> str:
    """
    Пометка направления в правом верхнем углу холста

    Соседние графики отчёта выглядят одинаково, а означают противоположное:
    растущая кривая скорости — это хорошо, растущая кривая ожидания — плохо.
    Без пометки читатель разбирается в этом по подписи оси, то есть не сразу.
    """
    title = BETTER_TITLES.get(better, "")
    if not title:
        return ""
    return (f'<text x="{width - PAD_RIGHT}" y="20" fill="{theme.axis}" '
            f'font-size="11" text-anchor="end">{escape(title)}</text>')


def line_chart(series: Sequence[Series], *,
               x_label: str = "", y_label: str = "",
               x_log: bool = False,
               x_format: str = "number",
               y_digits: Optional[int] = None,
               y_from_zero: bool = True,
               better: str = "",
               width: int = DEFAULT_WIDTH,
               height: int = DEFAULT_HEIGHT,
               theme: Theme = THEME_DARK) -> str:
    """
    Линейный график по точкам

    Args:
        series: кривые; пустые молча пропускаются — тест мог не дать данных
        x_log: логарифм по оси X. Лестницы длин растут удвоением, и без
            логарифма нижние точки слипаются
        x_format: «tokens» подписывает ось компактно (1k, 16k), «number» —
            как есть, «index» — целыми номерами шагов
        y_from_zero: ось Y от нуля. Обрезанная снизу ось превращает падение
            на 5% в обрыв — на графике деградации это прямая ложь
        better: куда на этом графике «хорошо»: `BETTER_UP` или `BETTER_DOWN`
    """
    usable = [item for item in series if item.usable]
    if not usable:
        return ""

    xs = [x for item in usable for x, _ in item.points]
    ys = [y for item in usable for _, y in item.points]
    y_low = 0.0 if y_from_zero and min(ys) >= 0 else min(ys)
    y_high = max(ys)
    if y_high <= y_low:
        y_high = y_low + 1.0

    plot_right = width - PAD_RIGHT
    plot_bottom = height - PAD_BOTTOM
    scale_x = _Scale(min(xs), max(xs), PAD_LEFT, plot_right, log=x_log)
    ticks = _nice_ticks(y_low, y_high)
    scale_y = _Scale(min(ticks), max(ticks), plot_bottom, PAD_TOP)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}" role="img" '
        f'font-family="{FONT_FAMILY}">',
        f'<rect width="{width}" height="{height}" rx="10" fill="{theme.panel}"/>',
        # Легенде оставляем меньше места, когда справа стоит пометка
        # направления: иначе подпись последней кривой заезжает под неё
        _legend(usable, theme, width - (140 if better else 0)),
        _better_mark(better, theme, width),
    ]

    # Сетка и подписи оси Y
    for tick in ticks:
        y = scale_y(tick)
        parts.append(f'<line x1="{PAD_LEFT}" y1="{y:.1f}" x2="{plot_right}" '
                     f'y2="{y:.1f}" stroke="{theme.grid}" stroke-width="1"/>')
        parts.append(f'<text x="{PAD_LEFT - 10}" y="{y + 4:.1f}" '
                     f'fill="{theme.muted}" font-size="12" text-anchor="end">'
                     f'{escape(format_number(tick, y_digits))}</text>')

    # Отметки оси X ставятся в самих точках замера, а не равномерно: замеряли
    # именно эти длины, и подпись обязана называть их, а не круглые доли шкалы
    for x in sorted(set(xs)):
        position = scale_x(x)
        if x_format == "tokens":
            label = format_tokens(x)
        elif x_format == "index":
            label = str(int(x))
        else:
            label = format_number(x)
        parts.append(f'<line x1="{position:.1f}" y1="{plot_bottom}" '
                     f'x2="{position:.1f}" y2="{plot_bottom + 5}" '
                     f'stroke="{theme.axis}" stroke-width="1"/>')
        parts.append(f'<text x="{position:.1f}" y="{plot_bottom + 20}" '
                     f'fill="{theme.muted}" font-size="12" text-anchor="middle">'
                     f'{escape(label)}</text>')

    parts.append(f'<line x1="{PAD_LEFT}" y1="{plot_bottom}" x2="{plot_right}" '
                 f'y2="{plot_bottom}" stroke="{theme.axis}" stroke-width="1.5"/>')

    labelled = sum(len(item.points) for item in usable) <= MAX_LABELLED_POINTS

    for index, item in enumerate(usable):
        color = item.color or theme.palette[index % len(theme.palette)]
        dash = ' stroke-dasharray="7 5"' if item.style == STYLE_DASHED else ""
        points = sorted(item.points)
        path = " ".join(f"{scale_x(x):.1f},{scale_y(y):.1f}" for x, y in points)
        parts.append(f'<polyline points="{path}" fill="none" stroke="{color}" '
                     f'stroke-width="2.5" stroke-linejoin="round" '
                     f'stroke-linecap="round"{dash}/>')

        if item.style == STYLE_DASHED:
            # Расчётная прямая точками не отмечается: у неё нет замеров,
            # и кружки на ней читались бы как настоящие точки лестницы
            continue

        for point_index, (x, y) in enumerate(points):
            cx, cy = scale_x(x), scale_y(y)
            parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4" '
                         f'fill="{theme.panel}" stroke="{color}" stroke-width="2.5"/>')
            if labelled:
                parts.append(f'<text x="{cx:.1f}" y="{cy - 11:.1f}" fill="{color}" '
                             f'font-size="11" text-anchor="middle">'
                             f'{escape(format_number(y, y_digits))}</text>')
            if item.labels and point_index < len(item.labels) and item.labels[point_index]:
                # Точка у самого низа графика: подпись под ней легла бы на
                # отметки оси X, и вердикт по иголке смешался бы с длиной
                below = cy + 18 < plot_bottom - 6
                label_y = cy + 18 if below else cy - (24 if labelled else 12)
                parts.append(f'<text x="{cx:.1f}" y="{label_y:.1f}" '
                             f'fill="{theme.muted}" font-size="10" '
                             f'text-anchor="middle">'
                             f'{escape(item.labels[point_index])}</text>')

    if x_label:
        parts.append(f'<text x="{(PAD_LEFT + plot_right) / 2:.0f}" y="{height - 12}" '
                     f'fill="{theme.muted}" font-size="12" text-anchor="middle">'
                     f'{escape(x_label)}</text>')
    if y_label:
        parts.append(f'<text x="16" y="{(PAD_TOP + plot_bottom) / 2:.0f}" '
                     f'fill="{theme.muted}" font-size="12" text-anchor="middle" '
                     f'transform="rotate(-90 16 {(PAD_TOP + plot_bottom) / 2:.0f})">'
                     f'{escape(y_label)}</text>')

    parts.append("</svg>")
    return "".join(parts)


def bar_chart(bars: Sequence[Bar], *,
              y_label: str = "",
              y_digits: Optional[int] = None,
              better: str = "",
              width: int = DEFAULT_WIDTH,
              height: int = DEFAULT_HEIGHT,
              theme: Theme = THEME_DARK) -> str:
    """
    Столбики: сравнение величин одной размерности

    Усы рисуются, когда у замера есть разброс: медиана без границ серии
    выглядит точным числом, хотя за ней стоят три прогона с разбегом в разы.

    Args:
        better: куда на этом графике «хорошо»: `BETTER_UP` или `BETTER_DOWN`
    """
    usable = [bar for bar in bars if bar.value is not None]
    if not usable:
        return ""

    highs = [bar.high if bar.high is not None else bar.value for bar in usable]
    ticks = _nice_ticks(0.0, max(highs))
    plot_right = width - PAD_RIGHT
    plot_bottom = height - PAD_BOTTOM
    scale_y = _Scale(min(ticks), max(ticks), plot_bottom, PAD_TOP)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}" role="img" '
        f'font-family="{FONT_FAMILY}">',
        f'<rect width="{width}" height="{height}" rx="10" fill="{theme.panel}"/>',
        _better_mark(better, theme, width),
    ]

    for tick in ticks:
        y = scale_y(tick)
        parts.append(f'<line x1="{PAD_LEFT}" y1="{y:.1f}" x2="{plot_right}" '
                     f'y2="{y:.1f}" stroke="{theme.grid}" stroke-width="1"/>')
        parts.append(f'<text x="{PAD_LEFT - 10}" y="{y + 4:.1f}" '
                     f'fill="{theme.muted}" font-size="12" text-anchor="end">'
                     f'{escape(format_number(tick, y_digits))}</text>')

    span = (plot_right - PAD_LEFT) / len(usable)
    bar_width = min(72.0, span * 0.55)

    for index, bar in enumerate(usable):
        color = bar.color or theme.palette[index % len(theme.palette)]
        center = PAD_LEFT + span * (index + 0.5)
        top = scale_y(bar.value)
        parts.append(f'<rect x="{center - bar_width / 2:.1f}" y="{top:.1f}" '
                     f'width="{bar_width:.1f}" height="{plot_bottom - top:.1f}" '
                     f'rx="4" fill="{color}" fill-opacity="0.75"/>')
        # Подпись поднимается над усами, а не над столбиком: иначе медиана
        # печатается прямо поверх верхней границы разброса
        cap = scale_y(bar.high) if bar.high is not None and bar.high > bar.value else top
        parts.append(f'<text x="{center:.1f}" y="{cap - 8:.1f}" fill="{color}" '
                     f'font-size="12" text-anchor="middle">'
                     f'{escape(format_number(bar.value, y_digits))}</text>')

        if bar.low is not None and bar.high is not None and bar.high > bar.low:
            low_y, high_y = scale_y(bar.low), scale_y(bar.high)
            whisker = min(18.0, bar_width / 2)
            parts.append(f'<line x1="{center:.1f}" y1="{low_y:.1f}" '
                         f'x2="{center:.1f}" y2="{high_y:.1f}" '
                         f'stroke="{theme.text}" stroke-width="1.5" opacity="0.8"/>')
            for edge in (low_y, high_y):
                parts.append(f'<line x1="{center - whisker:.1f}" y1="{edge:.1f}" '
                             f'x2="{center + whisker:.1f}" y2="{edge:.1f}" '
                             f'stroke="{theme.text}" stroke-width="1.5" opacity="0.8"/>')

        for line_index, line in enumerate(_wrap_label(bar.title)):
            parts.append(f'<text x="{center:.1f}" '
                         f'y="{plot_bottom + 18 + line_index * 13:.0f}" '
                         f'fill="{theme.muted}" font-size="11" text-anchor="middle">'
                         f'{escape(line)}</text>')
        if bar.note:
            parts.append(f'<text x="{center:.1f}" y="{plot_bottom + 18 + 13 * 2:.0f}" '
                         f'fill="{theme.axis}" font-size="10" text-anchor="middle">'
                         f'{escape(bar.note)}</text>')

    parts.append(f'<line x1="{PAD_LEFT}" y1="{plot_bottom}" x2="{plot_right}" '
                 f'y2="{plot_bottom}" stroke="{theme.axis}" stroke-width="1.5"/>')

    if y_label:
        parts.append(f'<text x="16" y="{(PAD_TOP + plot_bottom) / 2:.0f}" '
                     f'fill="{theme.muted}" font-size="12" text-anchor="middle" '
                     f'transform="rotate(-90 16 {(PAD_TOP + plot_bottom) / 2:.0f})">'
                     f'{escape(y_label)}</text>')

    parts.append("</svg>")
    return "".join(parts)


def _wrap_label(title: str, limit: int = 18) -> List[str]:
    """Подпись столбика в две строки: длинные названия иначе наезжают друг на друга"""
    words = title.split()
    lines: List[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if len(candidate) > limit and current:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines[:2]


def theme_by_name(name: str) -> Theme:
    """Тема по имени: отчёт печатают в светлой, смотрят в тёмной"""
    return THEME_LIGHT if str(name).lower() == "light" else THEME_DARK


THEMES: Dict[str, Theme] = {"dark": THEME_DARK, "light": THEME_LIGHT}
