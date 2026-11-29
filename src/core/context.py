"""
Конфигурация прогона и общий контекст, который получают тесты

Тест не создаёт клиентов сам: подключение к движку одно на весь прогон.
Это не экономия, а требование методики — `StreamClient` держит состояние
совместимости (движок отклонил `seed`), и новый клиент на каждый тест
означал бы, что часть замеров ушла с одними полями тела запроса, а часть
с другими.
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Dict, List, Optional

from core.engine_info import EngineInfo, read_engine_info
from core.launch_flags import parse_launch
from core.latency import LatencyTester
from core.sampling import SamplingProfile
from core.throughput import ThroughputTester

logger = logging.getLogger(__name__)


# Как замерялось: по сети из настольного приложения или на самом GPU-сервере.
# Разностная методика префилла делает эти два режима сопоставимыми, но знать,
# какой из них дал строку, всё равно надо — остальные метрики включают сеть
MODE_NETWORK = "network"
MODE_LOCAL = "local"


@dataclass
class RunConfig:
    """
    Что и на чём меряем

    Только то, что нужно самим замерам. Идентификаторы справочников портала
    сюда не попадают: ядро про портал не знает.
    """

    inference: str
    model: str
    base_url: str
    api_key: str = "local"
    launch: str = ""
    description: str = ""
    gpu_count: int = 0
    gpu_models: List[str] = field(default_factory=list)
    parallel: int = 10
    runs: int = 3
    long_tokens: int = 300
    inference_version: Optional[str] = None
    is_docker: bool = False
    # Квантование модели и версия сборки движка — то, что движок сообщает
    # о себе сам. Раньше их не было вовсе: квантование тонуло внутри имени
    # модели, а версию человек вбивал руками и ошибался
    quantization: str = ""
    engine_build: str = ""
    # Откуда взято каждое поле шапки: замер у движка или ручной ввод.
    # Поле → 'engine' | 'user'
    meta_sources: Dict[str, str] = field(default_factory=dict)
    # Какие тесты включены: идентификатор из реестра → да/нет
    tests: Dict[str, bool] = field(default_factory=dict)
    # Идентификатор прогона. Из него собираются анти-кэш-маркеры, поэтому
    # одинаковый идентификатор повторяет прогон байт в байт. По умолчанию —
    # момент запуска: соседние прогоны обязаны быть холодными друг для друга
    run_id: Optional[str] = None
    measure_mode: str = MODE_NETWORK
    # Бюджет времени на тест длины контекста. Двадцать минут — примерно
    # лестница до 131072 токенов на движке с префиллом 2000 ток/сек; точка,
    # которая в остаток не укладывается, не запускается вовсе
    context_budget_s: int = 20 * 60

    @classmethod
    def from_dict(cls, config: Dict) -> "RunConfig":
        """
        Собирает конфиг прогона из словаря настольного приложения

        Флаги тестов приходят ключами вида `run_<идентификатор>` — так они
        лежали в `QSettings` до расслоения, и менять их нельзя: пользователь
        потеряет выбранный набор тестов.
        """
        tests = {
            key[len("run_"):]: bool(value)
            for key, value in config.items()
            if key.startswith("run_")
        }
        return cls(
            inference=config['inference'],
            model=config['model'],
            base_url=config['base_url'],
            api_key=config.get('api_key', 'local'),
            launch=config.get('launch', ''),
            description=config.get('description', ''),
            gpu_count=config.get('gpu_count', 0),
            gpu_models=list(config.get('gpu_models') or []),
            parallel=config.get('parallel', 10),
            runs=config.get('runs', 3),
            long_tokens=config.get('long_tokens', 300),
            inference_version=config.get('inference_version'),
            is_docker=config.get('is_docker', False),
            quantization=config.get('quantization') or "",
            engine_build=config.get('engine_build') or "",
            meta_sources=dict(config.get('meta_sources') or {}),
            tests=tests,
            run_id=config.get('run_id'),
            measure_mode=config.get('measure_mode', MODE_NETWORK),
            context_budget_s=config.get('context_budget_s', 20 * 60),
        )


class RunContext:
    """Общее состояние прогона: конфиг, клиенты к движку и канал прогресса"""

    def __init__(self, config: RunConfig,
                 progress: Optional[Callable[[str], None]] = None):
        self.config = config
        self.progress = progress
        self.run_id = config.run_id or datetime.now().strftime("%Y%m%d-%H%M%S")
        self._throughput: Optional[ThroughputTester] = None
        self._latency: Optional[LatencyTester] = None
        self._engine_info: Optional[EngineInfo] = None
        # Накладные расходы запроса и префилл, найденные лестницей длин.
        # Тест деградации по контексту считает по ним скорость на своих точках:
        # строить вторую регрессию ему не на чем — все его запросы на точке
        # идут одной и той же длины
        self.prefill_overhead_s: Optional[float] = None
        self.prefill_tps: Optional[float] = None

    def report(self, message: str):
        """Сообщение о ходе прогона наружу; без подписчика просто теряется"""
        if self.progress:
            self.progress(message)

    def enabled(self, test_id: str) -> bool:
        """Включён ли тест в этом прогоне"""
        return bool(self.config.tests.get(test_id))

    @property
    def sampling(self) -> SamplingProfile:
        """
        Чем движок выбирает токен во всех тестах этого прогона

        Профиль один на прогон и берётся у самого движка: замеры, ушедшие
        с разными настройками выбора токена, сравнивать между собой нельзя,
        а задавать их за движок — значит навязывать модели чужой режим.
        До версии методики 3 здесь стоял жёсткий ноль температуры, и на
        моделях, которым жадное декодирование противопоказано, он уводил
        ответ под грамматикой в бесконечный повтор.
        """
        return self.engine_info.sampling

    @property
    def throughput(self) -> ThroughputTester:
        """Клиент langchain для последовательных и параллельных замеров"""
        if self._throughput is None:
            self._throughput = ThroughputTester(
                self.config.inference, self.config.model,
                self.config.base_url, self.config.api_key,
                sampling=self.sampling,
            )
        return self._throughput

    @property
    def latency(self) -> LatencyTester:
        """SSE-клиент для замеров TTFT, генерации и префилла"""
        if self._latency is None:
            self._latency = LatencyTester(
                self.config.base_url, self.config.model,
                self.config.api_key, run_id=self.run_id,
                sampling=self.sampling,
            )
        return self._latency

    @property
    def cached_engine_info(self):
        return self._engine_info

    @property
    def engine_info(self) -> EngineInfo:
        """
        Что движок рассказал о себе: пока это только потолок контекста

        Читается один раз на прогон и кэшируется: справочные запросы дешёвые,
        но ходить за одним и тем же числом из каждого теста незачем.
        """
        if self._engine_info is None:
            dtype = parse_launch(self.config.launch).kv_cache_dtype
            self._engine_info = read_engine_info(
                self.config.base_url, self.config.api_key, self.config.model,
                **({"kv_dtype": dtype} if dtype else {}),
            )
        return self._engine_info

    def warmup(self):
        """
        Прогревочный запрос перед первым замером

        Первый запрос процесса платит за CUDA-графы и подгрузку весов. Прогрев
        идёт всегда, даже если тесты пропускной способности не выбраны: иначе
        эту цену заплатил бы первый настоящий замер.
        """
        self.report("Запуск прогревочного запроса...")
        self.throughput.warmup()

    def close(self):
        """Закрывает соединения с движком по окончании прогона"""
        if self._latency is not None:
            self._latency.close()
