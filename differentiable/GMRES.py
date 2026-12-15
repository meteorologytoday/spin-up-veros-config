import jax
import jax.numpy as jnp



@dataclass
class GMRES:
    F              # Target function
    JF_v           # Jacobian of target function multiplying the direction
    tolerance      # Tolerance of Newton-Krylov method
    
    def solve(self, x_0):
       
        # GMRES 
        # Step 1: First vector. Take the residual r₀ = −F(x) and normalize it: v₁ = r₀ / ‖r₀‖. That's the first v you multiply by J.

        r_0 = - self.F(x_0)
        v_1 = r_0 / norm(r_0)
        
        # Step 2: Next vector. Compute w = J·v₁ with the finite difference, w ≈ [F(x + εv₁) − F(x)] / ε. This is where differentiability comes in.
        
        w = JF_v(v)
        
        # Step 3: Orthogonalize. Use Gram–Schmidt (the Arnoldi process) to subtract from w its components along the earlier v's. Normalize what's left to get v₂, and store the projection coefficients in a small Hessenberg matrix H.

        # Step 4: Repeat. Feed v₂ back into step 2 to get v₃, and so on. After k iterations you have k orthonormal vectors V = [v₁ … vₖ], and each one cost one F evaluation.

        # Step 5: Solve a small problem. Find the coefficients y that minimize ‖βe₁ − H·y‖, with β = ‖r₀‖. This is a (k+1)×k least-squares problem, so it's cheap.

        # Step 6: Build the update. Set δ = V·y, then update x ← x + δ. Stop GMRES once the linear residual drops below η·‖F(x)‖, where η is the forcing term.

        
    print(f"Model info: {model!r}")


