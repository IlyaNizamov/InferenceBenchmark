"""
Схема результата прогона — то, что отдаёт и локальный runner, и сервис на GPU

Один и тот же объект должен пережить сериализацию в JSON и уехать по сети,
поэтому в нём нет ни ссылок на клиенты, ни Qt-типов. Подробности тестов
(разброс замеров, точки лестницы) лежат обычными датаклассами и разворачиваются
в словари при вызове `to_dict`.

Плоский словарь метрик (`flat_metrics`) существует ради истории: CSV и портал
знают метрики по ключам, а не по тестам, и строка, поднятая из CSV, приходит
ровно в этом же виде.
"""

import dataclasses
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from core.registry import METHODOLOGY_VERSION, TestOutcome, empty_metrics


def jsonable(value):
    """Разворачивает датаклассы и вложенные структуры в JSON-совместимое"""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {name: jsonable(item) for name, item in dataclasses.asdict(value).items()}
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    # Всё остальное — в текст: результат обязан сериализоваться целиком,
    # молча терять поле нельзя
    return str(value)


@dataclass
class RunResult:
    """Итог прогона: чем мерили, при каких условиях и что получилось"""

    run_id: str
    started_at: str
    finished_at: str
    methodology_version: int = METHODOLOGY_VERSION
    # «network» — замер по сети из приложения, «local» — на самом сервере
    measure_mode: str = "network"
    # Что мерили: движок, модель, квантование, адрес, параметры запуска,
    # версия движка. Рядом лежит `sources` — по каждому полю сказано, снято
    # оно с движка (`engine`) или введено человеком (`user`). Различать
    # обязательно: в поле формы ошибаются, и ошибку нельзя выдавать за замер
    target: Dict[str, object] = field(default_factory=dict)
    # Окружение сервера: карты, драйвер, командная строка движка. Заполняется
    # только при замере на самом сервере, по сети остаётся пустым
    environment: Dict[str, object] = field(default_factory=dict)
    # Зерно генератора и признак того, что движок его принял. Прогон без seed
    # нельзя класть в одну таблицу с обычными — числа несопоставимы
    determinism: Dict[str, object] = field(default_factory=dict)
    tests: Dict[str, TestOutcome] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        """JSON-совместимое представление результата"""
        return {
            "run_id": self.run_id,
            "methodology_version": self.methodology_version,
            "measure_mode": self.measure_mode,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "target": jsonable(self.target),
            "environment": jsonable(self.environment),
            "determinism": jsonable(self.determinism),
            "tests": {
                test_id: {
                    "status": outcome.status,
                    "metrics": jsonable(outcome.metrics),
                    "details": jsonable(outcome.details),
                    "reason": outcome.reason,
                    "error": outcome.error,
                }
                for test_id, outcome in self.tests.items()
            },
            "errors": list(self.errors),
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "RunResult":
        """
        Собирает результат обратно из JSON — так его читает клиент сервиса

        Подробности тестов остаются словарями: датаклассы разбора замеров
        (разброс серии, точки лестницы) по сети приезжают развёрнутыми, и
        восстанавливать их типы незачем — показывает их интерфейс, а он
        одинаково читает и объект, и словарь.

        Прогоны, сохранённые до появления пометок об источнике, читаются
        без ошибки: в истории лежат готовые JSON, и отказаться их открыть
        значило бы потерять накопленное. Недостающие ключи проставляются
        пустыми — пустой `sources` честно означает «источник полей неизвестен».
        """
        tests = {}
        for test_id, outcome in (data.get("tests") or {}).items():
            outcome = outcome or {}
            tests[test_id] = TestOutcome(
                status=str(outcome.get("status") or ""),
                metrics=dict(outcome.get("metrics") or {}),
                details=dict(outcome.get("details") or {}),
                reason=str(outcome.get("reason") or ""),
                error=str(outcome.get("error") or ""),
            )

        target = dict(data.get("target") or {})
        target.setdefault("quantization", "")
        # Словарь, а не None: читателю удобнее спросить `sources.get(поле)`,
        # чем каждый раз проверять, было ли поле вообще
        sources = target.get("sources")
        target["sources"] = dict(sources) if isinstance(sources, dict) else {}

        return cls(
            run_id=str(data.get("run_id") or ""),
            started_at=str(data.get("started_at") or ""),
            finished_at=str(data.get("finished_at") or ""),
            # Версия методики берётся из присланного, а не из своей константы:
            # результат посчитан не здесь, и подменять его пометку нельзя
            methodology_version=int(data.get("methodology_version")
                                    or METHODOLOGY_VERSION),
            measure_mode=str(data.get("measure_mode") or "network"),
            target=target,
            environment=dict(data.get("environment") or {}),
            determinism=dict(data.get("determinism") or {}),
            tests=tests,
            errors=list(data.get("errors") or []),
        )

    def source_of(self, field_name: str) -> str:
        """
        Чем заполнено поле шапки: `engine`, `user` или пусто

        Пустая строка означает «неизвестно» — так читаются прогоны, сделанные
        до появления пометок, и поля, которых не было ни у движка, ни в форме.
        """
        sources = self.target.get("sources")
        if not isinstance(sources, dict):
            return ""
        return str(sources.get(field_name) or "")

    def status_of(self, test_id: str) -> Optional[str]:
        """Статус теста или None, если такого теста в прогоне не было"""
        outcome = self.tests.get(test_id)
        return outcome.status if outcome else None

    def flat_metrics(self) -> Dict:
        """
        Плоский словарь метрик — в таком виде их ждут CSV, портал и интерфейс

        Кроме самих метрик сюда попадает то, что метрикой не является, но нужно
        для показа: разброс замеров латентности, точки кэша префикса и причина,
        по которой префилл остался пустым. В CSV этого нет и быть не может —
        там только медианы.
        """
        results = empty_metrics()
        results.update({
            'methodology_version': self.methodology_version,
            # Чем снята строка: замер по сети или на самой машине с движком.
            # Разностная методика делает числа сопоставимыми, но остальные
            # метрики включают сеть, и знать режим обязательно
            'measure_mode': self.measure_mode,
            'prefill_reason': '',
            'latency_stats': None,
            'prefix_points': [],
        })

        for outcome in self.tests.values():
            results.update(outcome.metrics)

        prefill = self.tests.get('prefill')
        if prefill is not None:
            results['prefill_reason'] = prefill.reason

        latency = self.tests.get('latency')
        if latency is not None:
            results['latency_stats'] = latency.details.get('stats')

        prefix_cache = self.tests.get('prefix_cache')
        if prefix_cache is not None:
            results['prefix_points'] = prefix_cache.details.get('points') or []

        return results
