"""CPU mocks check that archival capture does not alter PC calls or RNG."""
import json
from pathlib import Path
import sys

import torch

from image.dlsm_rcpt import revision_pc as wrapper


def test_capture_preserves_geometry_coefficients_and_random_state(tmp_path, monkeypatch):
    output=tmp_path/'run'
    a=torch.arange(160,dtype=torch.float64).reshape(16,10)
    g=torch.arange(16,dtype=torch.float64)
    coef=torch.zeros(16,10,dtype=torch.float64)
    calls=[]

    def geometry(**kwargs):
        return g,a

    def generate(**kwargs):
        calls.append(kwargs)
        return 'unchanged-generation-result'

    def main():
        output.mkdir()
        result=wrapper.runner.scaled_geometry(target_class=0,time_value=.03125,probe_seed=7)
        assert result[0] is g and result[1] is a
        result=wrapper.runner.generate_pc(target_class=0,coefficients=coef,node_times=[.03125]*16)
        assert result=='unchanged-generation-result'

    monkeypatch.setattr(wrapper.runner,'scaled_geometry',geometry)
    monkeypatch.setattr(wrapper.runner,'generate_pc',generate)
    monkeypatch.setattr(wrapper.runner,'main',main)
    monkeypatch.setattr(wrapper.base,'controlled_score',wrapper.base.controlled_score)
    monkeypatch.setattr(sys,'argv',['revision_pc','--output',str(output),'--methods','anchor'])
    state=torch.get_rng_state().clone()
    wrapper.main()
    torch.testing.assert_close(torch.get_rng_state(),state,rtol=0,atol=0)
    assert calls[0]['coefficients'] is coef
    captured=torch.load(output/'cached_geometry/class_0/call_00.pt',weights_only=False)
    torch.testing.assert_close(captured['features'],a,rtol=0,atol=0)
    saved=torch.load(output/'schedules/class_0_anchor.pt',weights_only=False)
    torch.testing.assert_close(saved['coefficients'],coef,rtol=0,atol=0)
    metadata=json.loads((output/'revision_protocol.json').read_text())
    assert metadata['target_power']==1
    assert metadata['geometry_calls_per_class']=={'0':1}
