from mm.globals import MetricsHub
from mm.utils import is_scalar
from mm.utils.type_utils import is_figure


def update_metrics(metrics, mode='train'):
    hub = MetricsHub.get_metrics_hub(mode)
    if metrics is not None:
        for key, value in metrics.items():
            if is_scalar(value):
                hub.update_scalar(key, value)
            elif is_figure(value):
                hub.update_figure(key, value)
            else:
                hub.register_call_back(key, value)