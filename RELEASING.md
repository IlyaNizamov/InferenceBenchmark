# Как выпустить релиз

Релиз собирается автоматически: пуш тега `vX.Y.Z` запускает workflow
[`.github/workflows/release.yml`](.github/workflows/release.yml), который на
Windows-раннере собирает `.exe`, создаёт релиз и прикрепляет к нему файл.
Ничего ставить локально не нужно.

## Номер версии

Проект использует [семантическое версионирование](https://semver.org/lang/ru/):
`MAJOR.MINOR.PATCH`.

| Что изменилось | Что поднимать | Пример |
|----------------|---------------|--------|
| Новые метрики, вкладки, движки | MINOR | 0.4.0 → 0.5.0 |
| Исправления, правки текстов | PATCH | 0.4.0 → 0.4.1 |
| Формат CSV или API портала сломал совместимость | MAJOR | 0.4.0 → 1.0.0 |

Пока проект в ветке `0.x`, ломающие изменения допустимы в MINOR — на 1.0.0
имеет смысл перейти, когда формат CSV и набор метрик устоятся.

## Шаги

1. **Опишите изменения в `CHANGELOG.md`.** Заведите новый раздел над предыдущей
   версией — его текст дословно станет описанием релиза на GitHub:

   ```markdown
   ## [0.5.0] — 2026-08-15

   ### Добавлено
   - ...

   ### Исправлено
   - ...
   ```

   Внизу файла добавьте ссылку для сравнения версий и поправьте `[Unreleased]`:

   ```markdown
   [Unreleased]: https://github.com/IlyaNizamov/InferenceBenchmark/compare/v0.5.0...HEAD
   [0.5.0]: https://github.com/IlyaNizamov/InferenceBenchmark/compare/v0.4.0...v0.5.0
   ```

2. **Поднимите версию в двух местах** — они должны совпасть, иначе сборка
   остановится с ошибкой:

   - `src/version.py` → `__version__ = "0.5.0"`
   - `pyproject.toml` → `version = "0.5.0"`

3. **Закоммитьте и запушьте:**

   ```bash
   git add CHANGELOG.md src/version.py pyproject.toml
   git commit -m "Версия 0.5.0"
   git push
   ```

4. **Поставьте тег и запушьте его** — это и запускает релиз:

   ```bash
   git tag -a v0.5.0 -m "v0.5.0"
   git push origin v0.5.0
   ```

5. **Проверьте результат** на вкладке
   [Actions](https://github.com/IlyaNizamov/InferenceBenchmark/actions).
   Сборка занимает несколько минут, после чего релиз появится на странице
   [Releases](https://github.com/IlyaNizamov/InferenceBenchmark/releases)
   с файлом `InferenceBenchmark-v0.5.0-win64.exe`.

## Если что-то пошло не так

**Сборка упала, тег уже запушен.** Удалите тег локально и на сервере,
исправьте причину и поставьте тег заново:

```bash
git tag -d v0.5.0
git push origin :refs/tags/v0.5.0
```

**Релиз создался, но описание неверное.** Текст можно отредактировать прямо
на странице релиза — пересобирать ради этого не нужно. Только не забудьте
поправить и `CHANGELOG.md`, иначе расхождение уедет в следующий релиз.

**Нужно пересобрать exe для уже выпущенного тега.** Удалите релиз на GitHub
(тег можно оставить) и запустите workflow вручную: Actions → Release →
Run workflow → укажите тег.

## Локальная сборка

Проверить сборку до релиза можно тем же spec-файлом, что использует workflow:

```bash
pip install -r requirements.txt
pyinstaller benchmark_gui.spec --noconfirm --workpath build --distpath dist
```

Результат — `dist/benchmark_gui.exe`. В репозиторий он не попадает: каталог
`dist/` в `.gitignore`, готовые сборки живут только в релизах.
