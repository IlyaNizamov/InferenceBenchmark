"""
Чтение потолка контекста и настроек сэмплирования у движка инференса

Сколько токенов держит сборка — не измеряется, а читается. Величина задана
флагом запуска (`--ctx-size`, `--max-model-len`, `num_ctx`) и лежит в полях
самого движка. Искать её бинарным поиском не просто бессмысленно, а вредно:
запрос за границей контекста движок либо отвергает, либо переживает падением,
и остаток прогона уйдёт в мёртвый порт.

Источники перебираются по очереди, до первого сработавшего. Наличие полей
проверяется, а не предполагается: форматы расходятся не только между
движками, но и между их версиями. На проверенной сборке llama.cpp
(b10446) поле лежит в `default_generation_settings.n_ctx` ответа `/props`,
а верхнеуровневого `n_ctx` там нет вовсе — обращение вслепую уронило бы
чтение на пустом месте.

Ничего не нашли — потолок остаётся пустым, и это честный ответ. Гадать
нельзя: заниженная догадка обрежет лестницу длин, завышенная отправит
запрос за границу контекста.

Тем же обходом читаются значения сэмплирования, с которыми запущен движок:
`temperature`, `top_p`, `top_k`. Отдают их не все — vLLM не отдаёт вовсе
(проверено на 0.27.1: ни `/v1/models`, ни `/version` таких полей не содержат),
llama.cpp кладёт в `/props`, Ollama — в `/api/show`. Непрочитанные значения
не выдумываются: профиль остаётся пустым, и движок применит свои. Разница
между «прочитали 1.0» и «не прочитали» видна в отчёте, потому что сравнивать
прогоны с неизвестным сэмплированием между собой нельзя.
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import requests

from core.engine_metrics import (
    KvCacheFacts,
    SpecDecodeFacts,
    kv_cache_facts,
    ollama_kv_facts,
    read_metrics,
    spec_decode_facts,
)
from core.sampling import SamplingProfile, engine_defaults, from_engine

logger = logging.getLogger(__name__)


# Короткий таймаут намеренно: это справочный запрос перед замером, и движок,
# который на него не ответил за десять секунд, не ответит и позже
DEFAULT_TIMEOUT = 10.0


@dataclass
class EngineInfo:
    """Что удалось прочитать у движка до начала замеров"""

    # None — потолок неизвестен; ноль тут был бы неправдой
    context_limit: Optional[int] = None
    # Откуда прочитано — уходит в детали результата, чтобы число можно было
    # перепроверить руками тем же запросом
    source: str = ""
    # Слотов у llama.cpp: контекст в `default_generation_settings` уже поделён
    # между ними, и знать делитель полезно при разборе расхождений
    slots: Optional[int] = None
    # Что отвечали источники, которые не сработали: без этого «потолок
    # неизвестен» невозможно отличить от «движок лежит»
    tried: List[str] = field(default_factory=list)
    # Чем движок выбирает токен. Пустой профиль — не поломка, а обычный
    # случай: значения останутся за движком, и он подставит настройки модели
    sampling: SamplingProfile = field(default_factory=engine_defaults)
    # KV-кэш и спекулятивный декодинг из `/metrics` — пока только у vLLM:
    # по JSON он их не отдаёт ни по одному эндпоинту. None — движок не сказал,
    # а не «выключено»
    kv_cache: Optional[KvCacheFacts] = None
    spec_decode: Optional[SpecDecodeFacts] = None

    @property
    def known(self) -> bool:
        """Потолок прочитан и им можно обрезать лестницу"""
        return bool(self.context_limit and self.context_limit > 0)


def root_url(base_url: str) -> str:
    """
    Корень сервера: `/props` и `/get_server_info` живут рядом с `/v1`, а не внутри

    В настройках приложения адрес хранится по-разному — у Ollama это корень,
    у остальных движков путь с `/v1`, — поэтому суффикс срезается, а не
    предполагается отсутствующим.
    """
    url = base_url.rstrip("/")
    if url.endswith("/v1"):
        url = url[: -len("/v1")]
    return url


def _positive_int(value) -> Optional[int]:
    """Целое число больше нуля или None: строковые «262144» тоже принимаются"""
    if isinstance(value, bool):
        # bool — подкласс int, и True превратился бы в контекст на один токен
        return None
    if isinstance(value, (int, float)):
        return int(value) if value > 0 else None
    if isinstance(value, str):
        try:
            number = int(value.strip())
        except ValueError:
            return None
        return number if number > 0 else None
    return None


class EngineProbe:
    """Опрос движка справочными запросами; наружу исключения не выпускает"""

    def __init__(self, base_url: str, api_key: str = "local",
                 model: str = "", timeout: float = DEFAULT_TIMEOUT):
        self.root = root_url(base_url)
        self.model = model
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        })
        self.tried: List[str] = []
        self.slots: Optional[int] = None
        # Ответы справочных запросов. Потолок контекста и настройки
        # сэмплирования лежат в одних и тех же документах, и без кэша
        # `/props` дёргался бы дважды за один прогон
        self._cache: Dict[str, Optional[Dict]] = {}

    def _get(self, path: str) -> Optional[Dict]:
        """GET с разбором JSON; любая беда — None и запись в список попыток"""
        if path in self._cache:
            return self._cache[path]
        self._cache[path] = None
        url = f"{self.root}{path}"
        try:
            resp = self.session.get(url, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
        except (requests.RequestException, ValueError) as e:
            self.tried.append(f"{path}: {type(e).__name__}")
            return None
        if not isinstance(data, dict):
            self.tried.append(f"{path}: ответ не объект")
            return None
        self._cache[path] = data
        return data

    def _post(self, path: str, body: Dict) -> Optional[Dict]:
        """POST с разбором JSON — нужен только Ollama, у неё `/api/show` не GET"""
        if path in self._cache:
            return self._cache[path]
        self._cache[path] = None
        url = f"{self.root}{path}"
        try:
            resp = self.session.post(url, json=body, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
        except (requests.RequestException, ValueError) as e:
            self.tried.append(f"{path}: {type(e).__name__}")
            return None
        if not isinstance(data, dict):
            self.tried.append(f"{path}: ответ не объект")
            return None
        self._cache[path] = data
        return data

    # --- Источники по движкам -------------------------------------------------
    #
    # Каждый возвращает (потолок, откуда прочитано) либо (None, "").
    # Порядок вызова задан в `read`: сначала самые точные и дешёвые.

    def _from_props(self) -> tuple:
        """llama.cpp: `/props`, поле внутри настроек генерации по умолчанию"""
        data = self._get("/props")
        if data is None:
            return None, ""

        slots = _positive_int(data.get("total_slots"))
        if slots:
            self.slots = slots

        settings = data.get("default_generation_settings")
        if isinstance(settings, dict):
            limit = _positive_int(settings.get("n_ctx"))
            if limit:
                return limit, "/props → default_generation_settings.n_ctx"

        # Старые сборки клали то же число верхним уровнем
        limit = _positive_int(data.get("n_ctx"))
        if limit:
            return limit, "/props → n_ctx"

        self.tried.append("/props: поля n_ctx нет")
        return None, ""

    def _from_models(self) -> tuple:
        """vLLM: `max_model_len`; llama.cpp по тому же адресу отдаёт `meta.n_ctx`"""
        data = self._get("/v1/models")
        if data is None:
            return None, ""

        entries = data.get("data")
        if not isinstance(entries, list) or not entries:
            self.tried.append("/v1/models: список моделей пуст")
            return None, ""

        # Модель прогона может быть не первой в списке: сервер, обслуживающий
        # несколько весов, вернёт потолок соседней, а он другой
        chosen = None
        for entry in entries:
            if isinstance(entry, dict) and self.model and entry.get("id") == self.model:
                chosen = entry
                break
        if chosen is None:
            chosen = entries[0] if isinstance(entries[0], dict) else None
        if chosen is None:
            self.tried.append("/v1/models: запись модели не объект")
            return None, ""

        limit = _positive_int(chosen.get("max_model_len"))
        if limit:
            return limit, "/v1/models → data[].max_model_len"

        meta = chosen.get("meta")
        if isinstance(meta, dict):
            limit = _positive_int(meta.get("n_ctx"))
            if limit:
                return limit, "/v1/models → data[].meta.n_ctx"
            # `n_ctx_train` — потолок обучения, а не сборки: он годится только
            # как последняя подсказка, и об этом сказано в источнике
            limit = _positive_int(meta.get("n_ctx_train"))
            if limit:
                return limit, "/v1/models → data[].meta.n_ctx_train (потолок модели, не сборки)"

        self.tried.append("/v1/models: полей о длине контекста нет")
        return None, ""

    def _from_sglang(self) -> tuple:
        """SGLang: имена полей у него менялись, поэтому ищем по подстроке"""
        for path in ("/get_server_info", "/get_model_info"):
            data = self._get(path)
            if data is None:
                continue
            found = self._search_context(data)
            if found:
                key, limit = found
                return limit, f"{path} → {key}"
            self.tried.append(f"{path}: полей с context нет")
        return None, ""

    @staticmethod
    def _search_context(data: Dict) -> Optional[tuple]:
        """
        Первое поле, в имени которого есть `context`, а в значении — число

        Перебор по имени, а не по фиксированному ключу: у SGLang поле звалось
        `context_length`, `max_context_length` и лежало то в корне ответа,
        то во вложенном объекте настроек.
        """
        for key in sorted(data):
            value = data[key]
            if "context" in key.lower():
                limit = _positive_int(value)
                if limit:
                    return key, limit
        for key in sorted(data):
            value = data[key]
            if isinstance(value, dict):
                nested = EngineProbe._search_context(value)
                if nested:
                    return f"{key}.{nested[0]}", nested[1]
        return None

    def _from_ollama(self) -> tuple:
        """Ollama: `/api/show`, где потолок спрятан под именем архитектуры"""
        if not self.model:
            self.tried.append("/api/show: имя модели не задано")
            return None, ""

        data = self._post("/api/show", {"model": self.model})
        if data is None:
            return None, ""

        info = data.get("model_info")
        if isinstance(info, dict):
            # Ключ вида `qwen3.context_length`: архитектура заранее неизвестна,
            # поэтому берётся по суффиксу, а не по полному имени
            for key in sorted(info):
                if key.endswith(".context_length"):
                    limit = _positive_int(info[key])
                    if limit:
                        return limit, f"/api/show → model_info.{key}"

        # `num_ctx` в параметрах перекрывает потолок модели: это то, с чем
        # движок реально запущен, и оно важнее значения из весов
        parameters = data.get("parameters")
        if isinstance(parameters, str):
            for line in parameters.splitlines():
                parts = line.split()
                if len(parts) >= 2 and parts[0] == "num_ctx":
                    limit = _positive_int(parts[1])
                    if limit:
                        return limit, "/api/show → parameters.num_ctx"
        elif isinstance(parameters, dict):
            limit = _positive_int(parameters.get("num_ctx"))
            if limit:
                return limit, "/api/show → parameters.num_ctx"

        self.tried.append("/api/show: полей о длине контекста нет")
        return None, ""

    # --- Настройки сэмплирования ------------------------------------------------
    #
    # Значения ищутся в тех же документах, что и потолок контекста, поэтому
    # лишних запросов не будет: ответы лежат в кэше. Разбор мягкий — движок,
    # отдавший только температуру, всё равно полезен: остальное он добьёт сам.

    # Имена полей одни и те же у всех движков, меняется только место
    SAMPLING_KEYS = ("temperature", "top_p", "top_k")

    @staticmethod
    def _sampling_from_mapping(data: Dict) -> Dict:
        """Значения сэмплирования из словаря, без обхода вложенных"""
        found: Dict = {}
        for key in EngineProbe.SAMPLING_KEYS:
            value = data.get(key)
            if isinstance(value, bool) or value is None:
                continue
            if key == "top_k":
                number = _positive_int(value)
                if number:
                    found[key] = number
                continue
            if isinstance(value, (int, float)):
                # Отрицательная температура — это не значение, а мусор
                if value >= 0:
                    found[key] = float(value)
        return found

    @staticmethod
    def _sampling_from_lines(text: str) -> Dict:
        """
        Значения из построчного формата Ollama: «temperature 0.6» в строке

        `/api/show` отдаёт параметры Modelfile текстом, а не объектом, причём
        одно имя может встретиться дважды (у `stop` так всегда). Берётся
        последнее вхождение: именно оно перекрывает предыдущие.
        """
        found: Dict = {}
        for line in text.splitlines():
            parts = line.split()
            if len(parts) < 2 or parts[0] not in EngineProbe.SAMPLING_KEYS:
                continue
            key, raw = parts[0], parts[1]
            try:
                found[key] = _positive_int(raw) if key == "top_k" else float(raw)
            except ValueError:
                continue
            if found.get(key) is None:
                found.pop(key, None)
        return found

    def _sampling_from_props(self) -> Tuple[Dict, str]:
        """llama.cpp: настройки лежат внутри настроек генерации по умолчанию"""
        data = self._get("/props")
        if data is None:
            return {}, ""

        settings = data.get("default_generation_settings")
        if isinstance(settings, dict):
            # Новые сборки прячут значения ещё на уровень глубже, в `params`
            params = settings.get("params")
            if isinstance(params, dict):
                found = self._sampling_from_mapping(params)
                if found:
                    return found, "/props → default_generation_settings.params"
            found = self._sampling_from_mapping(settings)
            if found:
                return found, "/props → default_generation_settings"

        self.tried.append("/props: полей сэмплирования нет")
        return {}, ""

    def _sampling_from_ollama(self) -> Tuple[Dict, str]:
        """Ollama: параметры Modelfile строкой или объектом в `/api/show`"""
        if not self.model:
            return {}, ""
        data = self._post("/api/show", {"model": self.model})
        if data is None:
            return {}, ""

        parameters = data.get("parameters")
        if isinstance(parameters, str):
            found = self._sampling_from_lines(parameters)
            if found:
                return found, "/api/show → parameters"
        elif isinstance(parameters, dict):
            found = self._sampling_from_mapping(parameters)
            if found:
                return found, "/api/show → parameters"

        self.tried.append("/api/show: полей сэмплирования нет")
        return {}, ""

    def _sampling_from_sglang(self) -> Tuple[Dict, str]:
        """SGLang: имена вложенных объектов менялись, поэтому ищем по дереву"""
        for path in ("/get_server_info", "/get_model_info"):
            data = self._get(path)
            if data is None:
                continue
            found = self._sampling_from_mapping(data)
            if found:
                return found, f"{path} → корень ответа"
            for key in sorted(data):
                value = data[key]
                if isinstance(value, dict):
                    found = self._sampling_from_mapping(value)
                    if found:
                        return found, f"{path} → {key}"
        return {}, ""

    def read_sampling(self) -> SamplingProfile:
        """
        Настройки сэмплирования движка; ничего не нашли — пустой профиль

        Пустой профиль не означает сбоя: vLLM их не отдаёт вовсе, и это
        нормальный, самый частый случай. Тогда поля просто не уйдут в тело
        запроса, и движок применит `generation_config.json` модели — ровно
        то, чего мы и хотим.
        """
        for probe in (self._sampling_from_props, self._sampling_from_ollama,
                      self._sampling_from_sglang):
            found, source = probe()
            if found:
                logger.info("Настройки сэмплирования прочитаны у движка: %s (%s)",
                            found, source)
                return from_engine(found.get("temperature"), found.get("top_p"),
                                   found.get("top_k"), source)

        logger.info("Движок не сообщает настроек сэмплирования — они остаются "
                    "за ним: применятся значения из настроек модели")
        return engine_defaults()

    def read(self, kv_dtype: str = "") -> EngineInfo:
        """Перебирает источники и возвращает первый сработавший"""
        # Сэмплирование читается до потолка: перебор потолка останавливается
        # на первом сработавшем источнике, а настройки могут лежать в том,
        # до которого он не дошёл
        sampling = self.read_sampling()
        facts = self._from_metrics()
        limit, source = None, ""
        for probe in (self._from_props, self._from_models,
                      self._from_sglang, self._from_ollama):
            limit, source = probe()
            if limit:
                logger.info("Потолок контекста прочитан у движка: %d ток. (%s)",
                            limit, source)
                break
        else:
            logger.warning("Потолок контекста прочитать не удалось (%s). Лестница длин "
                           "пойдёт по бюджету времени, а метрика останется пустой",
                           "; ".join(self.tried) or "источники не отвечают")
        if not facts.get("kv_cache"):
            kv = ollama_kv_facts(self._cache.get("/api/show") or {}, kv_dtype)
            if kv:
                facts["kv_cache"] = kv
        return EngineInfo(context_limit=limit, source=source, slots=self.slots, sampling=sampling,
                          tried=list(self.tried), **facts)

    def _from_metrics(self) -> Dict[str, object]:
        """
        KV-кэш и спекуляция из `/metrics`; движок без метрик — пустой словарь

        Отсутствие метрик в список попыток не пишется: у llama.cpp `/metrics`
        по умолчанию выключен (501), и это норма, а не причина пустого потолка
        """
        samples = read_metrics(self.root, session=self.session, timeout=self.timeout)
        if not samples:
            return {}
        facts: Dict[str, object] = {
            "kv_cache": kv_cache_facts(samples),
            "spec_decode": spec_decode_facts(samples),
        }
        if facts["kv_cache"]:
            logger.info("KV-кэш движка: %s", facts["kv_cache"].to_dict())
        if facts["spec_decode"]:
            logger.info("Спекулятивный декодинг включён: %s",
                        facts["spec_decode"].to_dict())
        return facts

    def close(self):
        """Закрывает HTTP-сессию"""
        self.session.close()


def read_engine_info(base_url: str, api_key: str = "local", model: str = "",
                     timeout: float = DEFAULT_TIMEOUT, *, kv_dtype: str = "") -> EngineInfo:
    """
    Читает потолок контекста у движка; наружу не выпускает ни одного исключения

    Args:
        base_url: адрес API движка — с `/v1` или без, разберётся сам
        api_key: ключ API
        model: имя модели; нужно Ollama и серверу с несколькими весами
        timeout: таймаут одного справочного запроса
    """
    probe = EngineProbe(base_url, api_key, model, timeout)
    try:
        return probe.read(kv_dtype)
    finally:
        probe.close()
