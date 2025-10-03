import abc
from abc import ABC, abstractmethod
from typing import Sequence

import torch
from mmengine.evaluator import BaseMetric

from mm.metrics.metrics_utils import parse_batch


class DistillerMetric(ABC, BaseMetric):
    def __init__(self, log_cohort='all', *args, **kwargs):
        super().__init__(*args, **kwargs)
        if isinstance(log_cohort, (tuple, list)):
            log_cohort = [cohort.upper() for cohort in log_cohort]
        else:
            log_cohort = [log_cohort.upper()]
        self.log_cohort = log_cohort

    @abstractmethod
    def log_value(self, outputs, attrs):
        """valid values to log"""

    def student_process(self, outputs, attrs):
        return self.log_value(outputs['student'], attrs)

    def teacher_process(self, outputs, attrs, log_generated_pred=True):
        t0, t1 = outputs['teacher']

        if log_generated_pred:
            return self.log_value(t1, attrs)
        else:
            if t0 is None:
                return None
            else:
                return self.log_value(t0, attrs)

    def process(self, data_batch, data_samples: Sequence['torch.Tensor']) -> None:
        outputs, attrs = parse_batch(data_batch, data_samples)
        if 'ALL' in self.log_cohort or attrs['cohort'].upper() in self.log_cohort:
            res = dict(
                student=self.student_process(outputs, attrs),
                teacher0=self.teacher_process(outputs, attrs, False),
                teacher1=self.teacher_process(outputs, attrs, True),
            )
            self.results.append(res)

    @abstractmethod
    def calculate_metrics(self, results, mode):
        """calculate the metrics for specific mode"""

    def _calculate_metrics(self, results, mode):
        _results = [result[mode] for result in results if result[mode] is not None]
        metrics = self.calculate_metrics(_results, mode)
        metrics = {f'{mode}_{k}': v for k, v in metrics.items()}
        return metrics

    def compute_metrics(self, results: list) -> dict:
        metrics = dict()
        for mode in ('teacher0', 'teacher1', 'student'):
            metrics.update(self._calculate_metrics(results, mode))
        return metrics
