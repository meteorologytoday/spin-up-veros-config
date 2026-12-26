import numpy as np
import numpy.linalg.norm as norm
import numpy.inner as inner

# Code up:
#
# 1. Arnoldi Algorithm
# 2. Hessenberg Matrix
# 3. Solve minimization of residue using QR decomposition

def ArnoliProcess(
    seed_v,
    krylov_action_function, # v |-> Jv
    number_of_basis: int,
):
    A = krylov_action_function
    M = len(seed_v)
    seed_v_norm = norm(seed_v)
    if not np.isfinite(seed_v_norm) or seed_v_norm == 0.0:
        raise ValueError("The seed vector v has a length of zero. This is not acceptable.")
    if number_of_basis < 2:
        raise ValueError(f"The number_of_basis must be equal or greater than 2. Currently it is {number_of_basis:d}.")
    basis = [ seed_v / norm(seed_v) ]

    H = np.zeros((M, number_of_basis))
    for i in range(number_of_basis - 1):
        v = basis[-1]
        Jv = A(v)
        Jv_norm_before = norm(Jv)
        for j in range(len(basis)):
            prev_v = basis[j]
            removable_part_coefficient = inner(Jv, prev_v)
            Jv -= removable_part_coefficient * prev_v
            H[j, i] = removable_part_coefficient
        
        Jv_norm = norm(Jv) 
        H[i+1, i] = Jv_norm
        
        if not np.isfinite(Jv_norm):
            raise Exception(f"At {i:d}-th iteration, the new basis vector has a non-finite length. This means Arnold Process failed.")
        if Jv_norm < 1e-10 * Jv_norm_before:
            print(f"Warning: At {i:d}-th iteration, the new basis vector is zero. This means we do not have unresolved space. Terminate early.")
            break
        basis.append(Jv / Jv_norm)  # This is the column vectors of Q

    # Need to construct Hessenberg matrix H = Q^T_n  

    return basis 
    
    
    
    
    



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

        r_0 = - self.F(x_0)
        v_1 = r_0 / norm(r_0)
        
        # Step 2: Next vector. Compute w = J·v₁ with the finite difference, w ≈ [F(x + εv₁) − F(x)] / ε. This is where differentiability comes in.
        # Step 3: Orthogonalize. Use Gram–Schmidt (the Arnoldi process) to subtract from w its components along the earlier v's. Normalize what's left to get v₂, and store the projection coefficients in a small Hessenberg matrix H.
        # Step 4: Repeat. Feed v₂ back into step 2 to get v₃, and so on. After k iterations you have k orthonormal vectors V = [v₁ … vₖ], and each one cost one F evaluation.
        vector_v = []
        _v = v_1
        for i in range(n):
            w = JF_v(_v)
            for j in range(i):
                w -= w dot vector_v[j]
            vector_v.append(w / norm(w))

        # Create Hessenberg matrix H
        H = matrix(vector_v)

        # Step 5: Solve a small problem. Find the coefficients y that minimize ‖βe₁ − H·y‖, with β = ‖r₀‖. This is a (k+1)×k least-squares problem, so it's cheap.

        # Step 6: Build the update. Set δ = V·y, then update x ← x + δ. Stop GMRES once the linear residual drops below η·‖F(x)‖, where η is the forcing term.

        
    print(f"Model info: {model!r}")


