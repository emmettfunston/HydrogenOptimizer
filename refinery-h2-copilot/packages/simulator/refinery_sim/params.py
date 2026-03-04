from dataclasses import asdict, dataclass


@dataclass
class SimParams:
    dt_min: float = 1.0

    H_init: float = 460.0
    H_min: float = 350.0
    H_max: float = 650.0

    P0: float = 9.8
    P_max: float = 13.0

    l0: float = 0.08
    l1: float = 0.02

    k_cr: float = 0.045
    k_ht: float = 0.038
    alpha_cr: float = 0.6
    alpha_ht: float = 0.4

    F_cr_max: float = 110.0
    F_ht_max: float = 115.0

    a_min: float = 0.55
    a_cr_init: float = 0.98
    a_ht_init: float = 0.99

    f_hx_init: float = 0.08

    d_cr: float = 0.00004
    d_ht: float = 0.00003
    d_hx: float = 0.00005

    noise_small_sigma: float = 0.0008
    eps_prod_sigma: float = 0.015
    xi_sigma: float = 0.03

    S_in_init: float = 23.0
    S_in_min: float = 12.0
    S_in_max: float = 38.0
    S_in_rw_sigma: float = 0.08

    beta: float = 3.8
    S_spec: float = 10.0

    T_lab_min: int = 240
    D_lab_min: int = 90
    sigma_lab: float = 0.6

    m_cr: float = 52.0
    m_ht: float = 34.0
    gamma_cr: float = 0.18

    c_fuel: float = 1.0
    e0: float = 16.0
    e1: float = 2.0
    e2: float = 8.0

    c_H2: float = 0.8
    lambda_H2: float = 1.8
    lambda_spec: float = 3.8
    lambda_give: float = 0.12

    ramp_s: float = 0.02
    ramp_f: float = 1.6

    psa_recovery_init: float = 0.9
    psa_recovery_min: float = 0.72
    d_psa: float = 0.00002

    purity_base: float = 0.92
    purity_fouling_k: float = 0.05
    purity_recovery_k: float = 0.04
    purity_sigma: float = 0.002

    pressure_base: float = 13.0
    pressure_k_inventory: float = 11.0
    pressure_k_demand: float = 0.22
    pressure_sigma: float = 0.08
    pressure_min: float = 8.0
    pressure_max: float = 24.0

    compressor_flow_capacity: float = 18.0

    def to_dict(self) -> dict:
        return asdict(self)
