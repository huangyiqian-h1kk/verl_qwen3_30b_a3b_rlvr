from types import SimpleNamespace as NS
import pytest
from d3_mopd import activation as a

def test_bridge_apply_before_finalize_and_verify_constructed_model():
    config = NS(recompute_granularity=None,moe_router_fusion=True)
    a.configure(config,NS(**a.SETTINGS))
    a.verify(config)
    assert config.recompute_granularity=="full"
    assert config.recompute_method=="uniform" and config.recompute_num_layers==1
    assert not config.moe_router_fusion and not config.moe_enable_routing_replay
    config.recompute_granularity=None
    with pytest.raises(RuntimeError):
        a.verify(config)
    with pytest.raises(RuntimeError):
        a.configure(config,NS(**{**a.SETTINGS,"recompute_method":"block"}))

@pytest.mark.parametrize("r",[1,4])
def test_r2_pop_proof(r):
    layers=[NS(top_indices_list=[None]*63*r,forward_index=0,backward_index=0) for _ in range(24)]
    assert a.check_counts(layers,[63]*r,False)==63*r
    for e in layers:
        e.forward_index=e.backward_index=63*r
    assert a.check_counts(layers,[63]*r,True)==63*r
    with pytest.raises(RuntimeError):
        a.check_counts(layers[:23],[63]*r,True)
    layers[-1].backward_index=0
    with pytest.raises(RuntimeError):
        a.check_counts(layers,[63]*r,True)
