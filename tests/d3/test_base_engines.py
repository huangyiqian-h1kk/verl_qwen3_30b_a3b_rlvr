from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from d3_mopd import base_engines as b

def test_two_graph_engines():
    specs=list(b.launch_specs("/student"))
    assert len(specs)==2 and len(set(s[1] for s in specs))==2
    assert [s[2] for s in specs]==["0,1,2,3","4,5,6,7"]
    for _,url,devices,argv in specs:
        assert "--disable-cuda-graph" not in argv and url.startswith("http://127.0.0.1:")
        for opt,expected in {"--model-path":"/student","--tp-size":"4","--context-length":"65664",
                             "--max-running-requests":"16","--cuda-graph-max-bs":"16",
                             "--max-prefill-tokens":"8192","--mem-fraction-static":"0.5"}.items():
            assert argv[argv.index(opt)+1]==expected

def test_cleanup(monkeypatch,tmp_path):
    monkeypatch.setenv("D3_GPU_NODE","1")
    monkeypatch.setattr(b,"attempt",lambda:tmp_path)
    monkeypatch.setattr(b,"log",Mock())
    monkeypatch.setattr(b,"get",Mock())
    popen=Mock(side_effect=[SimpleNamespace(poll=lambda:None,returncode=None),SimpleNamespace(poll=lambda:None,returncode=None)])
    monkeypatch.setattr(b.subprocess,"Popen",popen)
    stop=Mock()
    monkeypatch.setattr(b,"stop_all",stop)
    with pytest.raises(RuntimeError,match="interrupted"):
        with b.student_servers("/model") as urls:
            assert set(urls)=={"student0","student1"}
            raise RuntimeError("interrupted")
    assert popen.call_count==2 and len(stop.call_args.args[0])==2
    assert all(call.kwargs["stdout"].closed for call in popen.call_args_list)
    assert b.ROOT != "base_validation"
