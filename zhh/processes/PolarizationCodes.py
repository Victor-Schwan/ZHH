from hep_workflows.utils.beams import lepton_polarization

class POLARIZATION_CODES:
    EL_PL = 0
    EL_PR = 1
    ER_PL = 2
    ER_PR = 3
    NOPOL = 4

PolarizationCodes = POLARIZATION_CODES()

# beam suffix (see hep_workflows.utils.beams) per polarization code; the codes from 5 on are samples with photons, i.e. an
# EPA (W) or beamstrahlung (B) photon on at least one side
BEAM_SUFFIXES = ('LL', 'LR', 'RL', 'RR', 'NN',
                 'LW', 'LB', 'RW', 'RB', 'WL', 'WR', 'BL', 'BR', 'WW', 'WB', 'BW', 'BB')

def beam_suffix(polarization_code:int)->str:
    return BEAM_SUFFIXES[int(polarization_code)]

def polarization_code_of(suffix:str)->int:
    return BEAM_SUFFIXES.index(suffix)

def parse_polarization_code(polarization_code:int) -> tuple[int, int]:
    """Polarization of the lepton beams; 0 for unpolarized leptons and photons"""
    suffix = beam_suffix(polarization_code)

    return lepton_polarization(suffix[0]), lepton_polarization(suffix[1])
