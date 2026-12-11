"""Guide agent: every obstacle gets a cause and a next step, in the conversation."""
from sinus_vlm.assistant import guide


def state(**changes):
    base = dict(ct='/data/P004.nrrd', ct_name='P004.nrrd', ct_exists=True, consent=True, model_ready=True,
                running=False, task=None, has_result=False)
    return dict(base, **changes)


def codes(**changes):
    return [i['code'] for i in guide.diagnose(state(**changes))]


def test_everything_in_the_way_is_listed_in_order_with_a_step():
    assert codes() == []
    assert codes(ct='', consent=False) == ['no_ct', 'no_consent']
    assert codes(ct_exists=False) == ['ct_missing'] and codes(model_ready=False, model_message='x') == ['no_model']
    assert codes(running=True, stage='Segmenting', consent=False) == ['running']      # one thing at a time
    text = guide.template(guide.diagnose(state(ct='', consent=False)))
    assert 'No CT is selected' in text and 'Allow sending' in text and text.strip().endswith('type “start”.')


def test_failed_runs_are_explained_by_cause():
    def failure(**task):
        return guide.diagnose(state(task=dict(dict(status='failed', message='', http_status=None), **task)))[0]
    air = failure(message='ValueError: No air candidates found. The calibration agent tried offset +0 / threshold -300; '
                          'offset -1000 / threshold -300. Measured values: darkest 2.0, median 1040.0, air peak 3.0, '
                          'tissue peak None. Check that the file is a head CT and set the intensity offset')
    assert air['code'] == 'no_air' and 'offset -1000 / threshold -300' in air['problem'] and 'intensity offset' in ' '.join(air['steps'])
    assert not air['blocks_start']                                                   # the user may simply retry
    assert failure(http_status=401)['code'] == 'key_rejected' and failure(http_status=404)['code'] == 'model_not_found'
    assert failure(http_status=429)['code'] == 'quota' and failure(http_status=503)['code'] == 'service_error'
    assert failure(message='TimeoutError: timed out')['code'] == 'unreachable'
    assert failure(message='ValueError: Spatial units must explicitly be mm')['code'] == 'no_units'
    assert failure(status='abstained')['code'] == 'abstained'
    unknown = failure(message='RuntimeError: something odd', failed_phase='reviewing')
    assert unknown['code'] == 'failed' and 'something odd' in unknown['problem'] and 'reviewing' in unknown['problem']
    assert '中文' not in failure(message='ValueError: 中文错误')['problem']             # English interface


def test_model_words_the_answer_only_with_consent_and_only_from_facts():
    seen = []
    def ask(prompt):
        seen.append(prompt); return 'Tick the consent box, then type start.'
    blocked = state(consent=False)
    reply = guide.GuideAgent(ask).answer('why does it not start?', blocked)
    assert seen == [] and reply['source'] == 'rules' and 'Allow sending' in reply['text']      # no consent: no model call
    reply = guide.GuideAgent(ask).answer('how do I export the mask?', state(has_result=True))
    assert reply['source'] == 'model' and 'Export in the sidebar' in seen[0] and '/data/' not in seen[0]   # no path sent
    def broken(prompt):
        raise RuntimeError('offline')
    reply = guide.GuideAgent(broken).answer('what now?', state())
    assert reply['source'] == 'rules' and 'start' in reply['text']


def test_help_questions_are_recognised_but_start_commands_are_not():
    for text in ('why did it not start?', 'What should I do now', '为什么没有启动分割？', '无法启动', 'it failed'):
        assert guide.HELP_WORDS.search(text), text
    for text in ('start', 'Segment both maxillary sinuses carefully', '开始分割'):
        assert not guide.HELP_WORDS.search(text), text
