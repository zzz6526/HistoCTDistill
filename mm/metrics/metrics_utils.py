from mmengine import MessageHub


def parse_batch(data_batch, outputs):
    log_loss, (t0, t1, s, generated) = outputs
    inputs, attrs = data_batch

    label = inputs['label'].item()
    cohort = attrs[0]['cohort']
    modal = attrs[0]['modal']

    attrs = dict(
        label=label,
        cohort=cohort,
        modal=modal
    )

    outputs = dict(
        teacher=(t0, t1),
        student=s,
        generated=generated,
        log_loss=log_loss
    )

    return outputs, attrs


def cur_epoch():
    return MessageHub.get_current_instance().get_info('epoch')


def cur_stage():
    return MessageHub.get_current_instance().get_info('loop_stage')


def key_to_filename(key: str, extension='.jpg'):
    keys = key.split('/')
    return '_'.join(keys) + extension


def match_epoch(runner, log_epoch=None):
    if log_epoch is None:
        return runner.epoch == runner.max_epochs
    else:
        return runner.epoch == log_epoch
