import hashlib
from pathlib import Path
from unittest.mock import Mock
import pytest
from d3_mopd import teachers as t, supervise as s

def test_change_is_network_only():
    new = Path(t.__file__).read_bytes()
    assert hashlib.sha256(new).hexdigest() == s.PRIVATE_PORTS_SHA
    old=new.replace(b'for base in range(16500,22500,1500):',b'for base in range(44000,59000,1500):')
    old=old.replace(b'bind(("0.0.0.0",base+100*i+off))',b'bind(("127.0.0.1",base+100*i+off))')
    assert hashlib.sha256(old).hexdigest() == s.ORIGINAL_PORTS_SHA

def test_cross_arm_only():
    prior = dict(files={s.TEACHER_FILE:s.ORIGINAL_PORTS_SHA}, seed=42)
    expect = dict(files={s.TEACHER_FILE:s.PRIVATE_PORTS_SHA}, seed=42)
    def test(task,parent,actual=prior):
        return s.prerequisite_matches(task,parent,actual,expect,s.digest(actual))
    assert test("14","11") and test("r4","11")
    assert not test("14","11",dict(prior,seed=43))
    assert not test("r4","14") and not test("r1","11")
    assert test("r4","14",expect)
    assert not s.prerequisite_matches("14","11",prior,expect,"bad")

def test_tcpstore_reservation(monkeypatch,tmp_path):
    bound=[]
    class Socket:
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def bind(self,pair):
            if pair[1]==17700:
                raise OSError("occupied on another interface")
            bound.append(pair)
    monkeypatch.setenv("D3_GPU_NODE","1")
    monkeypatch.setattr(t.socket,"socket",Socket)
    monkeypatch.setattr(t,"get",Mock())
    monkeypatch.setattr(t,"log",Mock())
    monkeypatch.setattr(t,"attempt",lambda:tmp_path)
    monkeypatch.setattr(t,"stop_all",Mock())
    calls=Mock()
    calls.return_value.poll.return_value=None
    monkeypatch.setattr(t.subprocess,"Popen",calls)
    with t.servers(dict.fromkeys(["m","i","c","l"],"/model"),2,"test") as urls:
        assert len(urls)==4
        ports=set()
        for call in calls.call_args_list:
            argv=call.args[0]
            assert argv[argv.index("--host")+1]=="127.0.0.1"
            ports.add(int(argv[argv.index("--dist-init-addr")+1].split(":")[1]))
            ports.add(int(argv[argv.index("--port")+1]))
        assert len(ports)==8
        assert all(18000<=p<24000 and ("0.0.0.0",p) in bound for p in ports)

