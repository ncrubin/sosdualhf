"""
test integrals from spin-free SOS recover hamiltonian
"""

import numpy as np

import libsdp
from libsdp.sdp_helper import sdp_solver

from sosfermion.fermionic_sos_spin_free import FermionicSOS_SpinFree
from libsdp.sdpa_file_io import clean_sdpa_problem

import pyscf

from uhf import scf_iterations

def main():

    np.set_printoptions(linewidth=500)

    # build molecule
    mol = pyscf.M(
        atom=[
            ['H', (0, 0, 0)],
            ['H', (-1, 0, 1)],
            ['H', (0, 1, 2)],
            ['H', (0, 0, 3)],
              ],
        basis='sto-3g',
        spin=0,
        charge=0,
        symmetry=False)

    # run ROHF
    mf = mol.ROHF().run()

    # get mo coefficient matrix
    C = mf.mo_coeff

    # get two-electron integrals
    tei = mol.intor('int2e')

    # transform two-electron integrals to mo basis
    tei = np.einsum('uj,vi,wl,xk,uvwx', C, C, C, C, tei)

    # get core hamiltonian
    kinetic   = mol.intor('int1e_kin')
    potential = mol.intor('int1e_nuc')
    oei       = kinetic + potential

    # transform core hamiltonian to mo basis
    oei = np.einsum('uj,vi,uv',C,C,oei)

    # number of spatial orbitals
    nmo = int(mf.mo_coeff.shape[1])

    # build inputs for the fermionic SOS SDP
    my_sdp = FermionicSOS_SpinFree(
                          nmo, 
                          oei, 
                          tei, 
                          basis_has_one = False,
                          d1 = True,
                          q1 = True,
                          symmetrize_constraint_matrices = True)

    dimensions = my_sdp.block_dimensions

    # remove redundant / zero constraints
    b, F = clean_sdpa_problem(my_sdp.b, my_sdp.F)

    # set libsdp options
    ep = 1e-8
    options = libsdp.sdp_options()
    options.sdp_error_convergence = ep
    options.sdp_objective_convergence = ep 
    options.dynamic_cg_convergence = False
    options.cg_convergence = 1.0E-10
    options.sdp_algorithm = "bpsdp"
    options.guess_type = "zero"
    options.mu_update_frequency = 1000

    # solve sdp
    maxiter = 50_000
    sdp = sdp_solver(options, F, dimensions)
    x = sdp.solve(b, maxiter)

    c = sdp.get_c()
    primal_energy = np.dot(x, c)
    Ax = np.array(sdp.get_Au(x))
    primal_error = Ax - b

    print('    * |Ax - b|:           %20.12f' % (np.linalg.norm(primal_error)))
    print('')
    print('    * SoS electronic energy: %20.12f' % (-primal_energy))
    print('    * SoS total energy:      %20.12f' % (-primal_energy + mf.energy_nuc()))
    print('')

    # test lower bound
    assert np.isclose(-4.024213528532, -primal_energy)

    # check that sos recovers the hamiltonian 

    # Ax = ... [oei_a, oei_b, tei_aa, tei_ab, tei_ba, tei_bb] ... as chem hamiltonian

    # H = sos2(pr,sq) p^ r q^ s + sos1(p, q) p^q
    # 
    # sos2(pr, sq) p^ r q^ s = sos2(pr, sq) p^ (drq - q^ r)s 
    #                        = -sos2(pr, sq) p^ q^ r s + sos2(pr, sq) p^ s drq
    #                        = +sos2(pr, sq) p^ q^ s r + sos2(pr, qr) p^ q 
    # 
    # so 
    # 
    # H = sos2(pr, sq) p^ q^ s r + [sos2(pr, qr) + sos1(p, q)] p^q
    # 
    # and
    # 
    # H = 1/2 (pr|qs) p^ q^ s r + h1(p, q) p^q
    #
    # so 
    #
    # (pr|qs) = 2 sos2(pr, sq)
    #
    # and 
    #
    # h1(p, q) = sos2(pr, qr) + sos1(p, q)

    tei_sos = Ax[2*nmo*nmo:].reshape(nmo, nmo, nmo, nmo)

    oei_a = Ax[:nmo*nmo].reshape(nmo, nmo)
    oei_b = Ax[nmo*nmo:2*nmo*nmo].reshape(nmo, nmo)

    oei_a += np.einsum('ikjk->ij', tei_sos)
    oei_b += np.einsum('ikjk->ij', tei_sos)

    # tei should be scaled by factor of 2 and transposed
    tei_sos = 2 * tei_sos.transpose(0, 1, 3, 2)

    # compare to oei / tei
    print('    ||oei - oei_sos_a|| = %20.12f' % ( np.linalg.norm(oei - oei_a) ))
    print('    ||oei - oei_sos_b|| = %20.12f' % ( np.linalg.norm(oei - oei_b) ))
    print('    ||tei - tei_sos|| =   %20.12f' % ( np.linalg.norm(tei - tei_sos) ))
    print()

    #assert np.allclose(oei, oei_a)
    #assert np.allclose(oei, oei_b)
    #assert np.allclose(tei, tei_sos)

    # uhf with oei / tei from sos
    S = np.eye(oei.shape[0])
    noa = 2
    nob = 2
    uhf_options = {
        'e_convergence' : 1e-8,
        'd_convergence' : 1e-8,
        'maxiter' : 100,
        'guess' : 'core',
        'diis_max_vecs' : 8,
        'diis_start' : 1
    }
    energy, c_a, c_b = scf_iterations(oei_a, oei_b, tei_sos, tei_sos, tei_sos, S, mf.energy_nuc(), noa, nob, uhf_options)
    print(mf.e_tot)


if __name__ == "__main__":

    main()

