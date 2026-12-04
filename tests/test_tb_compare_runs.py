import pytest
from tools.serve_tensorboard import comparison_runs

def test_compare_paths_and_optional_renderer(tmp_path):
    a=tmp_path/'a'; b=tmp_path/'b'
    for p in (a,b):
        p.mkdir(); (p/'events.out.tfevents.1').touch()
    runs, roots=comparison_runs('v4',[('v2',a),('archive',b)],[('v2',tmp_path)])
    assert runs=={'v2':a,'archive':b}
    assert roots=={'v2':(tmp_path,a)}

@pytest.mark.parametrize('name',['v4','..','v/a',''])
def test_no_alias_collision_or_escape(tmp_path,name):
    with pytest.raises(ValueError):comparison_runs('v4',[(name,tmp_path)],[])

def test_wrong_renderer_or_absent_events(tmp_path):
    with pytest.raises(ValueError):comparison_runs('v4',[('v2',tmp_path)],[])
    with pytest.raises(ValueError):comparison_runs('v4',[],[('v2',tmp_path)])
