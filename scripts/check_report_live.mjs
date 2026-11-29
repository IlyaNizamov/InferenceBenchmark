// Диалог с браузером по протоколу отладки: проверяет, что страница отчёта
// живая, а не набор картинок. Запускается из `check_report_live.py`, который
// поднимает браузер и отдаёт сюда порт и имя открытого файла.
//
// Клиент WebSocket здесь встроенный: в зависимостях приложения его нет,
// а тащить их ради проверки нельзя — сборка exe от этого не должна зависеть.

const PORT = process.argv[2];
const PAGE = process.argv[3] || "";
// Имя файла сводного отчёта: та же вкладка потом переезжает на него
const COMPARE = process.argv[4] || "";

let id = 0;
const pending = new Map();
const errors = [];
let checks = 0;

const ok = (text) => { checks += 1; console.log("  OK  " + text); };

function send(ws, method, params = {}) {
  const message = { id: ++id, method, params };
  ws.send(JSON.stringify(message));
  return new Promise((resolve, reject) => pending.set(message.id, { resolve, reject }));
}

async function evaluate(ws, expression) {
  const result = await send(ws, "Runtime.evaluate", {
    expression, returnByValue: true, awaitPromise: true,
  });
  if (result.exceptionDetails) {
    throw new Error("страница бросила исключение: " + result.exceptionDetails.text +
      " " + (result.exceptionDetails.exception?.description || ""));
  }
  return result.result.value;
}

// Обращение по localhost: на 127.0.0.1 тот же порт отвечает 404 — браузер
// сверяет заголовок Host
const list = await (await fetch(`http://localhost:${PORT}/json/list`)).json();
const target = list.find((item) => item.url.includes(PAGE)) ||
               list.find((item) => item.type === "page");
if (!target) throw new Error("страница отчёта в браузере не найдена");

const ws = new WebSocket(target.webSocketDebuggerUrl);
await new Promise((resolve) => ws.addEventListener("open", resolve));

ws.addEventListener("message", (event) => {
  const data = JSON.parse(event.data);
  if (data.id && pending.has(data.id)) {
    const { resolve, reject } = pending.get(data.id);
    pending.delete(data.id);
    if (data.error) reject(new Error(JSON.stringify(data.error)));
    else resolve(data.result);
    return;
  }
  if (data.method === "Runtime.exceptionThrown") {
    errors.push(data.params.exceptionDetails.text + " " +
      (data.params.exceptionDetails.exception?.description || ""));
  }
  if (data.method === "Runtime.consoleAPICalled" && data.params.type === "error") {
    errors.push(data.params.args.map((a) => a.value ?? a.description).join(" "));
  }
});

await send(ws, "Runtime.enable");
await send(ws, "Page.enable");
await send(ws, "Page.reload", { ignoreCache: true });
await new Promise((resolve) => setTimeout(resolve, 1500));

// У картинки из файла атрибут xmlns есть всегда, у нарисованной скриптом —
// нет: по нему и видно, что скрипт отработал, а не тихо упал
const drawn = await evaluate(ws, `
  (function () {
    var all = Array.from(document.querySelectorAll('figure[data-chart] svg'));
    return {total: all.length, live: all.filter(s => !s.getAttribute('xmlns')).length};
  })()
`);
if (!drawn.total || drawn.live !== drawn.total) {
  throw new Error(`живых графиков ${drawn.live} из ${drawn.total}`);
}
ok(`графиков нарисовано скриптом: ${drawn.live}`);

// Наведение на кривую: подсказка обязана назвать длину и значение
// График подводится к середине окна: событие мыши доходит только до того,
// что видно во вьюпорте, а отчёт длинный
const spot = await evaluate(ws, `
  (function () {
    var svg = document.querySelector('figure[data-chart] polyline').closest('svg');
    // Прокрутка мгновенная: у страницы включён scroll-behavior: smooth,
    // и обычный scrollIntoView вернул бы управление до того, как доедет
    svg.scrollIntoView({block: 'center', behavior: 'instant'});
    var rect = svg.getBoundingClientRect();
    return {x: rect.x + rect.width * 0.6, y: rect.y + rect.height * 0.5,
            visible: rect.top >= 0 && rect.bottom <= window.innerHeight};
  })()
`);
if (!spot.visible) throw new Error("график не попал во вьюпорт: " + JSON.stringify(spot));
await send(ws, "Input.dispatchMouseEvent",
           { type: "mouseMoved", x: spot.x, y: spot.y, buttons: 0 });
await new Promise((resolve) => setTimeout(resolve, 200));
const tip = await evaluate(ws, `
  ({opacity: document.querySelector('.tip').style.opacity,
    text: document.querySelector('.tip').textContent})
`);
if (tip.opacity !== "1" || !tip.text.trim()) {
  throw new Error("подсказка при наведении не появилась: " + JSON.stringify(tip));
}
ok("наведение на кривую: " + tip.text.replace(/\s+/g, " ").trim().slice(0, 70));

const capacityPoint = await evaluate(ws, `
  (function () {
    var svg = document.querySelector('#capacity figure[data-chart] svg');
    svg.scrollIntoView({block: 'center', behavior: 'instant'});
    var points = svg.querySelectorAll('circle');
    var rect = points[points.length - 1].getBoundingClientRect();
    return {x: rect.x + rect.width / 2, y: rect.y + rect.height / 2};
  })()
`);
await send(ws, "Input.dispatchMouseEvent", {type: "mouseMoved", ...capacityPoint});
const capacityTip = await evaluate(ws, `
  new Promise(resolve => requestAnimationFrame(() => {
    var tip = document.querySelector('.tip');
    resolve(tip.style.opacity === "1" ? tip.textContent : "");
  }))
`);
for (const expected of ["202", "батч 2", "20.00", "батч 4", "сверх слотов", "40.30"]) {
  if (!capacityTip.includes(expected)) {
    throw new Error("Подсказка полки нагрузки потеряла «" + expected + "»: " + capacityTip);
  }
}
ok("наведение на полку нагрузки: обе задержки и батч сверх слотов");

// Легенда гасит серию и возвращает её обратно
const legend = await evaluate(ws, `
  (function () {
    var button = document.querySelector('.legend button');
    if (!button) return null;
    var body = button.closest('.chart-body');
    var before = body.querySelectorAll('polyline').length;
    button.click();
    var after = body.querySelectorAll('polyline').length;
    button.click();
    return {before: before, after: after, back: body.querySelectorAll('polyline').length};
  })()
`);
if (!legend || legend.after !== legend.before - 1 || legend.back !== legend.before) {
  throw new Error("легенда не гасит серию: " + JSON.stringify(legend));
}
ok(`легенда гасит кривую и возвращает: ${legend.before} → ${legend.after} → ${legend.back}`);

// Ось длин переключается между логарифмом и линейкой
const axis = await evaluate(ws, `
  (function () {
    var button = Array.from(document.querySelectorAll('.chart-tools button'))
      .find(b => b.textContent.indexOf('ось X') === 0);
    if (!button) return null;
    var body = button.closest('.chart-body');
    var before = body.querySelector('polyline').getAttribute('points');
    button.click();
    return {changed: before !== body.querySelector('polyline').getAttribute('points'),
            label: button.textContent};
  })()
`);
if (!axis || !axis.changed) {
  throw new Error("ось X не переключилась: " + JSON.stringify(axis));
}
ok(`ось длин переключается, надпись стала «${axis.label}»`);

// Тема: графики обязаны перерисоваться вместе со страницей
const theme = await evaluate(ws, `
  (function () {
    var button = document.getElementById('theme-toggle');
    button.click();
    var light = {theme: document.documentElement.getAttribute('data-theme'),
                 background: getComputedStyle(document.body).backgroundColor,
                 stroke: document.querySelector('figure[data-chart] polyline')
                                 .getAttribute('stroke')};
    button.click();
    return {light: light,
            back: document.documentElement.getAttribute('data-theme'),
            stroke: document.querySelector('figure[data-chart] polyline')
                            .getAttribute('stroke')};
  })()
`);
if (theme.light.theme !== "light" || theme.back !== "dark" ||
    theme.light.stroke === theme.stroke) {
  throw new Error("тема не переключилась вместе с графиками: " + JSON.stringify(theme));
}
ok(`тема: тёмная → светлая (${theme.light.background}), цвет кривой ` +
   `${theme.stroke} → ${theme.light.stroke} и обратно`);

// Сортировка таблицы по числовой колонке
const sorted = await evaluate(ws, `
  (function () {
    var table = Array.from(document.querySelectorAll('table.sortable'))
      .find(t => t.tBodies[0] && t.tBodies[0].rows.length > 2 && t.querySelector('td.num'));
    if (!table) return null;
    var column = Array.from(table.tBodies[0].rows[0].cells)
      .findIndex(cell => cell.classList.contains('num'));
    var header = table.tHead.rows[0].cells[column];
    header.click();
    var up = Array.from(table.tBodies[0].rows).map(r => r.cells[column].textContent);
    header.click();
    var down = Array.from(table.tBodies[0].rows).map(r => r.cells[column].textContent);
    return {up: up, down: down};
  })()
`);
const numbers = sorted.up
  .map((text) => parseFloat(text.replace(/\s/g, "").replace(",", ".")))
  .filter((value) => !isNaN(value));
const rising = numbers.every((value, index) => index === 0 || value >= numbers[index - 1]);
if (!rising || sorted.down[0] !== sorted.up[sorted.up.length - 1]) {
  throw new Error("сортировка колонки не работает: " + JSON.stringify(sorted));
}
ok(`сортировка колонки: ${numbers.join(" ")} и обратно`);

// Печать: тёмный фон съедает картридж, поэтому страница светлеет сама
await send(ws, "Emulation.setEmulatedMedia", { media: "print" });
const printed = await evaluate(ws, `
  (function () {
    window.dispatchEvent(new Event('beforeprint'));
    var during = document.documentElement.getAttribute('data-theme');
    window.dispatchEvent(new Event('afterprint'));
    return {during: during, after: document.documentElement.getAttribute('data-theme')};
  })()
`);
if (printed.during !== "light" || printed.after !== "dark") {
  throw new Error("печать не перевела страницу в светлую тему: " + JSON.stringify(printed));
}
ok("печать: страница светлеет на время печати и возвращается обратно");

// Сводный отчёт: та же вкладка переезжает на вторую страницу. Разметку ей
// рисует тот же код, но спека графиков собирается своим — столбик здесь
// прогон, а не метрика, и на одном холсте лежит по кривой на прогон
if (COMPARE) {
  const target = await evaluate(ws,
    `location.href.replace(/[^/]+$/, ${JSON.stringify(COMPARE)})`);
  await send(ws, "Page.navigate", { url: target });
  await new Promise((resolve) => setTimeout(resolve, 1500));

  const live = await evaluate(ws, `
    (function () {
      var all = Array.from(document.querySelectorAll('figure[data-chart] svg'));
      return {
        total: all.length,
        live: all.filter(s => !s.getAttribute('xmlns')).length,
        bars: document.querySelectorAll('figure[data-chart] rect.bar, ' +
              'figure[data-chart] svg rect').length,
        curves: document.querySelectorAll('figure[data-chart] polyline').length,
        title: document.querySelector('h1').textContent
      };
    })()
  `);
  if (!live.total || live.live !== live.total) {
    throw new Error(`на сводном отчёте живых графиков ${live.live} из ${live.total}`);
  }
  if (!live.curves) throw new Error("на сводном отчёте не нарисовано ни одной кривой");
  ok(`сводный отчёт «${live.title}»: ${live.live} живых графиков, ` +
     `${live.curves} кривых и ${live.bars} столбиков`);

  // Легенда сводного графика гасит прогон целиком: на кривых по прогону
  // это единственный способ посмотреть на один из них отдельно
  const single = await evaluate(ws, `
    (function () {
      var button = document.querySelector('.legend button');
      if (!button) return null;
      var body = button.closest('.chart-body');
      var before = body.querySelectorAll('polyline').length;
      button.click();
      var after = body.querySelectorAll('polyline').length;
      button.click();
      return {label: button.textContent.trim(), before: before, after: after,
              back: body.querySelectorAll('polyline').length};
    })()
  `);
  if (!single || single.after !== single.before - 1 ||
      single.back !== single.before) {
    throw new Error("легенда сводного отчёта не гасит прогон: " +
      JSON.stringify(single));
  }
  ok(`легенда сводного отчёта гасит прогон «${single.label}» и возвращает его`);
}

if (errors.length) {
  console.error("\nОшибки на странице:\n" + errors.join("\n"));
  process.exit(1);
}

console.log(`\nВсе проверки пройдены: ${checks}`);
ws.close();
process.exit(0);
