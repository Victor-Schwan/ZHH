"""Event weights of DataSource for samples with photons (EPA: W, beamstrahlung: B) besides polarized leptons"""

import numpy as np
import pytest

from hep_workflows.utils.beams import beam_weight
from hep_workflows.utils.preselection_analysis import set_polarization
from zhh.analysis.DataSource import DataSource
from zhh.processes import ProcessCategories, ProcessDefinition, parse_polarization_code
from zhh.processes.PolarizationCodes import BEAM_SUFFIXES, beam_suffix, polarization_code_of

# process IDs of the tests, registered by the fixture processes
LEPTONS, PHOTONS = 990001, 990002

LUMINOSITIES = { 'ee': 1.720, 'eg': .9043, 'ge': .9081, 'gg': .7460 }
LUMI_INV_AB = 2.

class Store(dict):
    def __init__(self, n_rows:int, **columns):
        super().__init__(**columns)
        self._n_rows = n_rows

    def __len__(self):
        return self._n_rows

def source(samples:list[tuple[int, str, float, int]], beam_luminosities:dict|None=LUMINOSITIES)->DataSource:
    """DataSource with the events of samples (process ID, beam suffix, cross-section in fb, number of events)"""
    columns = { key: np.concatenate([np.full(n, value) for value, n in zip(values, [s[3] for s in samples])])
                for key, values in (('process', [s[0] for s in samples]),
                                    ('pol_code', [polarization_code_of(s[1]) for s in samples]),
                                    ('cross_section', [s[2] for s in samples])) }

    ds = DataSource('unused.h5', 'test', beam_luminosities=beam_luminosities)
    ds._store = Store(sum(s[3] for s in samples), **columns)

    return ds

@pytest.fixture(autouse=True)
def processes():
    for name, id in (('test_leptons', LEPTONS), ('test_photons', PHOTONS)):
        if name not in ProcessCategories.items:
            ProcessCategories.add(ProcessDefinition(name, id))

@pytest.fixture(autouse=True)
def polarization():
    set_polarization((-.8, .3))
    yield
    set_polarization((-.8, .3))

def test_codes_of_leptons_unchanged():
    assert [polarization_code_of(s) for s in ('LL', 'LR', 'RL', 'RR', 'NN')] == [0, 1, 2, 3, 4]
    assert [parse_polarization_code(code) for code in range(5)] == [(-1, -1), (-1, 1), (1, -1), (1, 1), (0, 0)]
    assert all(beam_suffix(polarization_code_of(s)) == s for s in BEAM_SUFFIXES)
    assert parse_polarization_code(polarization_code_of('WR')) == (0, 1)
    assert parse_polarization_code(polarization_code_of('LB')) == (-1, 0)

def test_weights_by_beam_suffix():
    samples = [(LEPTONS, 'LR', 10., 100), (LEPTONS, 'RL', 5., 50), (PHOTONS, 'WL', 30., 200), (PHOTONS, 'BL', 20., 400),
               (PHOTONS, 'LB', 8., 40), (PHOTONS, 'BB', 4., 10)]
    weight_data, processes = source(samples).weight(lumi_inv_ab=LUMI_INV_AB)

    assert len(processes) == len(samples)

    for process, suffix, cross_section, n in samples:
        pair = ''.join('g' if side == 'B' else 'e' for side in suffix)
        lumi_ratio = LUMINOSITIES[pair] / LUMINOSITIES['ee']
        expected = cross_section * lumi_ratio * 1000 * LUMI_INV_AB * beam_weight(suffix, -.8, .3) / n

        mask = (weight_data['process'] == process) & (weight_data['polarization_code'] == polarization_code_of(suffix))
        assert np.sum(mask) == n
        assert weight_data['weight'][mask] == pytest.approx(expected, rel=1e-6), suffix

        entry = processes[processes['polarization_code'] == polarization_code_of(suffix)]
        assert entry['proc_pol'][0].endswith(f'_{suffix}')

def test_beamstrahlung_needs_luminosities():
    with pytest.raises(Exception, match='beam_luminosities'):
        source([(PHOTONS, 'BL', 20., 10)], beam_luminosities=None).weight(lumi_inv_ab=LUMI_INV_AB)

    # without real photons, no luminosities are needed
    source([(PHOTONS, 'WL', 20., 10)], beam_luminosities=None).weight(lumi_inv_ab=LUMI_INV_AB)
