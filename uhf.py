import numpy as np
# import psi4

class diis_solver:

    def __init__(self, max_n_vec, start_iter = 2):
        """
        DIIS extrapolation class

        :param max_n_vec: the maximum number of vectors to store
        :param start_iter: when to start the extrapolation
        """
        
        self.max_n_vec = max_n_vec
        self.start_iter = start_iter
        self.iter = 0
        self.soln_vector = []
        self.error_vector = []

    def extrapolate(self, soln_vector, error_vector) :
        """
        perform DIIS extrapolation

        :param soln_vector: a flattened solution vector for the current DIIS iteration
        :param error_vector: a flattened error vector for the current DIIS iteration
        """

        # do not extrapolate until we reach start_iter
        if self.iter < self.start_iter :
            self.iter += 1
            return soln_vector
        self.iter += 1
            
        # add current solution / error vectors to lists of solution / error vectors
        self.soln_vector.append(soln_vector)
        self.error_vector.append(error_vector)

        # check if we need to remove old vectors
        if len(self.soln_vector) > self.max_n_vec:
            self.soln_vector.pop(0)
            self.error_vector.pop(0)

        # build B matrix
        dim = len(self.soln_vector) + 1
        B = np.zeros([dim, dim])
        for i in range (0, dim-1):
            for j in range (i, dim-1):
                dum = np.dot(self.error_vector[i], self.error_vector[j])
                B[i, j] = dum
                B[j, i] = dum
            B[i, dim-1] = -1
            B[dim-1, i] = -1

        # right-hand side of DIIS equation [0, 0, ..., -1]
        rhs = np.zeros([dim], dtype=np.float64)
        rhs[-1] = -1.0

        # solve the DIIS equation
        c = np.linalg.solve(B, rhs)

        # extrapolate solution
        new_soln_vector = np.zeros(len(self.soln_vector[0]), dtype = np.float64)
        for i in range (0, dim-1):
            new_soln_vector += c[i] * self.soln_vector[i]

        # return extrapolated solution
        return new_soln_vector

def scf_iterations(h_aa, h_bb, g_aaaa, g_aabb, g_bbbb, S, enuc, noa, nob, options, print_level = 1):

    """
    SCF iterations

    :param h_aa: alpha-spin core hamiltonian matrix
    :param h_bb: alpha-spin core hamiltonian matrix
    :param g_aaaa: aaaa block of the eris in chemists' notation
    :param g_aabb: aabb block of the eris in chemists' notation
    :param g_bbbb: bbbb block of the eris in chemists' notation
    :param S: overlap matrix in the spin-orbital basis
    :param enuc: the nuclear repulsion energy
    :param noa: number of alpha-spin occupied obritals
    :param nob: number of abeta-spin occupied obritals
    :param options: a dictionary of options
    :param print_level: the level of printing. print_level < 1 results in no printing

    :return energy: the Hartree-Fock energy
    :return c_a: the alpha-spin MO coefficient matrix
    :return c_b: the beta-spin MO coefficient matrix
    """

    if print_level > 0 :
        print('')
        print('    ==> Begin SCF Iterations <==')
        print('')
        print('     Iter               energy                   dE            ||[F,D]|| ')
        print('')

    # slices over occupied orbitals
    oa = slice(None, noa)
    ob = slice(None, nob)

    # Lowdin's symmetric orthogonalization:
    
    # diagonalize the overlap matrix
    s, U = np.linalg.eigh(S)
    
    # inverse square root of eigenvalues of S
    Shalf = np.diagflat(s**(-0.5))
    
    # back transform to original basis
    Shalf = U @ Shalf @ U.transpose()

    # core guess
    F_aa = h_aa
    F_bb = h_bb

    if options['guess'] == 'fock': 
        # transform Fock matrices to the orthogonal basis
        F_aa_prime = Shalf.transpose() @ F_aa @ Shalf
        F_bb_prime = Shalf.transpose() @ F_bb @ Shalf
    
        # diaogonalize the Fock matrices
        eps_a, c_a = np.linalg.eigh(F_aa_prime)
        eps_b, c_b = np.linalg.eigh(F_bb_prime)
    elif options['guess'] == 'core':
        # diaogonalize the Fock matrices
        eps_a, c_a = np.linalg.eigh(h_aa)
        eps_b, c_b = np.linalg.eigh(h_bb)
    else: 
        print('error: invalid guess: %s' % (options['guess']))
        exit()

    
    # back transform the MO coefficient matrices to the non-orthogonal basis
    c_a = Shalf @ c_a
    c_b = Shalf @ c_b
    
    # construct the density matrices
    D_aa = np.einsum('pi,qi->pq', c_a[:, oa], c_a[:, oa])
    D_bb = np.einsum('pi,qi->pq', c_b[:, ob], c_b[:, ob])
    
    old_energy = 0.5 * np.dot(D_aa.flatten(), (h_aa + F_aa).flatten())
    old_energy += 0.5 * np.dot(D_bb.flatten(), (h_bb + F_bb).flatten())
    
    # DIIS solver
    diis = diis_solver(max_n_vec=options['diis_max_vecs'], start_iter=options['diis_start'])
    
    for iter in range (0, options['maxiter']):
    
        # build Fock matrix using current densit matrix
    
        # Coulomb matrices ... D(rs) (pq|rs)
        J_aa = np.einsum('rs, pqrs -> pq', D_aa, g_aaaa)
        J_aa += np.einsum('rs, pqrs -> pq', D_bb, g_aabb)

        J_bb = np.einsum('rs, rspq -> pq', D_aa, g_aabb)
        J_bb += np.einsum('rs, pqrs -> pq', D_bb, g_bbbb)
    
        # exchange matrices ... D(rs) (ps|rq)
        K_aa = np.einsum('rs, psrq -> pq', D_aa, g_aaaa)
        K_bb = np.einsum('rs, psrq -> pq', D_bb, g_bbbb)
    
        # Fock matrices
        F_aa = h_aa + J_aa - K_aa
        F_bb = h_bb + J_bb - K_bb
    
        # transform Fock matrices to the orthogonal basis
        F_aa_prime = Shalf.transpose() @ F_aa @ Shalf
        F_bb_prime = Shalf.transpose() @ F_bb @ Shalf
    
        # DIIS extrapolation
    
        # orbital gradient (error)
        e_a = Shalf.transpose() @ ( F_aa @ D_aa @ S - S @ D_aa @ F_aa ) @ Shalf
        e_b = Shalf.transpose() @ ( F_bb @ D_bb @ S - S @ D_bb @ F_bb ) @ Shalf

        # flatten error and solution matrices
        error_vector = np.hstack((e_a.flatten(), e_b.flatten()))
        soln_vector = np.hstack((F_aa_prime.flatten(), F_bb_prime.flatten()))
    
        # orbital gradient norm (for convergence)
        g_norm = np.linalg.norm(error_vector)

        # diis extrapolation
        soln_vector = diis.extrapolate(soln_vector, error_vector)

        # reshape flattened extrapolated solution vector
        F_aa_prime = soln_vector[:int(len(F_aa)**2)].reshape(F_aa.shape)
        F_bb_prime = soln_vector[int(len(F_aa)**2):].reshape(F_bb.shape)
    
        # diaogonalize the Fock matrices
        eps_a, c_a = np.linalg.eigh(F_aa_prime)
        eps_b, c_b = np.linalg.eigh(F_bb_prime)
        
        # back transform the MO coefficient matrices to the non-orthogonal basis
        c_a = Shalf @ c_a
        c_b = Shalf @ c_b
        
        # construct the density matrices
        D_aa = np.einsum('pi,qi->pq', c_a[:, oa], c_a[:, oa])
        D_bb = np.einsum('pi,qi->pq', c_b[:, ob], c_b[:, ob])
        
        # current energy
        energy = 0.5 * np.dot(D_aa.flatten(), (h_aa + F_aa).flatten())
        energy += 0.5 * np.dot(D_bb.flatten(), (h_bb + F_bb).flatten())
        
        dE = np.abs(energy - old_energy)
        
        # when printing the energy, don't forget the nuclear repulsion contribution
        if print_level > 0 :
            print('    %5i %20.12f %20.12f %20.12f' % (iter, energy + enuc, dE, g_norm) )
    
        # save energy and density
        old_energy = energy
    
        if dE < options['e_convergence'] and g_norm < options['d_convergence']:
            break
    
        iter += 1

    if print_level > 0 :
        if iter < options['maxiter'] :
            print('')
            print('    SCF iterations converged!')
            print('')
        else :
            print('')
            print('    SCF iterations did not converge...')
            print('')
        print('    * SCF total energy: %20.12f' % (energy + enuc))
        print('')

    return energy + enuc, c_a, c_b

