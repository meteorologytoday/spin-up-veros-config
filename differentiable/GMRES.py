import numpy as np
from numpy.linalg import norm
from numpy import inner
from numpy.linalg import lstsq

# Code up:
#
# 1. Arnoldi Algorithm
# 2. Hessenberg Matrix
# 3. Solve minimization of residue using QR decomposition

def ArnoldiProcess(
    seed_v,
    krylov_action_function, # v |-> Jv
    number_of_basis: int,  # This is the n in 
):
    """
    Follows: https://en.wikipedia.org/wiki/Generalized_minimal_residual_method
    
    number_of_basis: This is same as the `n` variable in the wikipedia page. 
        The returned Hessenberg matrix `\tilde{H}` has a dimension of 
        `(n+1) x n`. 
    """

    A = krylov_action_function
    seed_v_norm = norm(seed_v)
    if not np.isfinite(seed_v_norm) or seed_v_norm == 0.0:
        raise ValueError("The seed vector v has a length of zero. This is not acceptable.")
    if number_of_basis < 1:
        raise ValueError(f"The number_of_basis must be a positive integer. Currently it is {number_of_basis:d}.")
    basis = [ seed_v / norm(seed_v) ]

    H_tilde = np.zeros((number_of_basis+1, number_of_basis))
    for i in range(number_of_basis):
        v = basis[-1]
        Jv = A(v)
        Jv_norm_before = norm(Jv)
        for j in range(len(basis)):
            prev_v = basis[j]
            removable_part_coefficient = inner(Jv, prev_v)
            Jv = Jv - removable_part_coefficient * prev_v
            H_tilde[j, i] = removable_part_coefficient
        
        Jv_norm = norm(Jv) 
        H_tilde[i+1, i] = Jv_norm
        
        if not np.isfinite(Jv_norm):
            raise Exception(f"At {i:d}-th iteration, the new basis vector has a non-finite length. This means Arnold Process failed.")
        if Jv_norm < 1e-10 * Jv_norm_before:
            print(f"Warning: At {i:d}-th iteration, the new basis vector is zero. This means we do not have unresolved space. Terminate early.")
            break
       
        basis.append(Jv / Jv_norm)  # This is the column vectors of Q
  
    for i in range(number_of_basis + 1 - len(basis)):
        basis.append(np.zeros_like(seed_v)) 
    Q_np1 = np.column_stack(basis)
    
    return Q_np1, H_tilde
    
@dataclass
class GMRES:
    F              # Target function
    JF_v           # Jacobian of target function multiplying the direction
    tolerance      # Tolerance of Newton-Krylov method
    
    def solve(
        self,
        x_0,
        n:int,
    ):
       
        # GMRES 
        # Step 1: First vector. Take the residual r₀ = −F(x) and normalize it: v₁ = r₀ / ‖r₀‖. That's the first v you multiply by J.
        M = len(x_0)
        r_0 = - self.F(x_0)
        Q_np1, H_tilde = ArnoldiProcess(seed_v = r_0, krylov_action_function=lambda v: self.JF_v(v), number_of_basis=n)

        # Step 5: Solve a small problem. Find the coefficients y that minimize ‖βe₁ − H·y‖, with β = ‖r₀‖. This is a (k+1)×k least-squares problem, so it's cheap.
        b = np.zeros((n+1,))
        b[0] = inner(Q_np1[:, 0], r_0)
        y, *_ = lstsq(H_tilde, b)
        
        # Step 6: Build the update. Set δ = V·y, then update x ← x + δ. Stop GMRES once the linear residual drops below η·‖F(x)‖, where η is the forcing term.

        updated_x = x_0 + Q_np1[:, :-1] @ y

       
        return updated_x 


